# SPDX-License-Identifier: Apache-2.0
"""Record Voxtral-TTS stage-0 frames for parity checks.

vLLM loads this general plugin in every process when this directory is on
PYTHONPATH. It does nothing unless VOXTRAL_TRACE_DIR is set. Then it:

- draws each request's flow-matching noise from a CPU generator seeded with
  ``tts_local_seed``, so CUDA and MPS start every frame from the same noise;
- appends one JSON line per tagged request per frame to
  ``$VOXTRAL_TRACE_DIR/trace-<pid>.jsonl``.

Requests are tagged by ``extra_params.parity_run`` and
``extra_params.parity_prompt_id``; untagged requests are not recorded.
"""

from __future__ import annotations

import importlib.abc
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

TRACE_DIR_ENV = "VOXTRAL_TRACE_DIR"
TOP_K = 8
GENERATION_MODULE = "vllm_omni.model_executor.models.voxtral_tts.voxtral_tts_audio_generation"
TTS_MODULE = "vllm_omni.model_executor.models.voxtral_tts.voxtral_tts"

logger = logging.getLogger("vllm.voxtral_trace_probe")

# Set by the acoustic transformer wrapper, read by the make_omni_output wrapper
# in the same step.
_last_frames: dict | None = None
_steps: defaultdict[str, int] = defaultdict(int)
_output = None


def register() -> None:
    """Install the probe in this process if VOXTRAL_TRACE_DIR is set.

    vLLM calls this plugin entry point in each process. It patches the target
    modules that are already imported and adds an import hook that patches the
    rest when they are first imported. Does nothing if the variable is unset.
    """
    if not os.environ.get(TRACE_DIR_ENV):
        return
    patches = {GENERATION_MODULE: _patch_generation, TTS_MODULE: _patch_tts}
    for name, patch in patches.items():
        if name in sys.modules:
            patch(sys.modules[name])
    sys.meta_path.insert(0, _PatchAfterImport(patches))


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    """Patch a target module right after it is first imported."""

    def __init__(self, patches):
        """Store the patches to apply.

        ``patches`` maps a module's full name to a function that patches that
        module in place.
        """
        self._patches = patches

    def find_spec(self, fullname, path, target=None):
        """Return a target module's spec, set up to patch the module once loaded.

        Asks the other finders on ``sys.meta_path`` for the spec, then wraps its
        loader's ``exec_module``. Returns None for modules that are not targets,
        and for targets no other finder can find, so Python's normal import
        handling applies to them.
        """
        patch = self._patches.get(fullname)
        if patch is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            """Run the module's code, then patch the module."""
            exec_module(module)
            patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


def _patch_generation(module) -> None:
    """Wrap ``FlowMatchingAudioTransformer.forward`` to capture each frame.

    After every call, the wrapper stores the frame's codes, end-of-audio flags
    and top ``TOP_K`` semantic logits in ``_last_frames``, where the
    ``make_omni_output`` wrapper picks them up. Patching a second time does
    nothing.
    """
    cls = module.FlowMatchingAudioTransformer
    if getattr(cls, "_trace_probe", False):
        return
    num_special = len(module.AudioSpecialTokens)
    forward = cls.forward

    def traced_forward(self, llm_hidden, cfg_alpha, noise=None):
        """Run ``forward()``, save its frame in ``_last_frames``, return its codes.

        Raises RuntimeError if the recomputed semantic argmax does not match the
        semantic code ``forward()`` chose.
        """
        global _last_frames
        codes = forward(self, llm_hidden, cfg_alpha, noise=noise)
        # Recompute the semantic scores with forward()'s masking. The argmax
        # check fails loudly if upstream changes that masking.
        logits = self.semantic_codebook_output(llm_hidden).float()
        logits[:, self._empty_audio_token_id] = -float("inf")
        logits[:, num_special + self.model_args.semantic_codebook_size :] = -float("inf")
        if not torch.equal(logits.argmax(dim=-1), codes[:, 0]):
            raise RuntimeError("voxtral_trace_probe: recomputed semantic argmax differs from forward()")
        top = logits.topk(TOP_K, dim=-1)
        _last_frames = {
            "codes": codes.tolist(),
            "end": (codes[:, 0] == self._end_audio_token_id).tolist(),
            "top_ids": top.indices.tolist(),
            "top_logits": top.values.tolist(),
        }
        return codes

    cls.forward = traced_forward
    cls._trace_probe = True
    logger.warning("voxtral_trace_probe: patched %s in pid %d", cls.__name__, os.getpid())


def _patch_tts(module) -> None:
    """Patch ``VoxtralTTSForConditionalGeneration`` for seeded noise and tracing.

    Replaces ``_get_tts_local_generators`` and ``_make_acoustic_noise`` so noise
    is drawn on CPU, and wraps ``make_omni_output`` to write one trace record per
    tagged request per frame. Patching a second time does nothing.
    """
    cls = module.VoxtralTTSForConditionalGeneration
    if getattr(cls, "_trace_probe", False):
        return
    get_generators = cls._get_tts_local_generators
    make_omni_output = cls.make_omni_output

    def cpu_generators(self, device, request_info):
        """Return the same request-keyed generators, but created on CPU.

        A CPU generator gives the same numbers for the same seed whatever device
        the model runs on, so CUDA and MPS draw the same noise. ``device`` is
        ignored.
        """
        return get_generators(self, torch.device("cpu"), request_info)

    def cpu_noise(self, input_hidden_states, generators):
        """Draw a batch's flow-matching noise on CPU, one row per request.

        Each row is drawn from that request's generator, and the stacked
        ``(rows, n_acoustic_codebook)`` tensor is moved to the device and dtype
        of ``input_hidden_states``. Returns None if there are no generators.
        Raises RuntimeError if any request in the batch has no generator, that
        is, no ``tts_local_seed``.
        """
        if not generators:
            return None
        rows = input_hidden_states.shape[0]
        if any(generators.get(row) is None for row in range(rows)):
            raise RuntimeError("voxtral_trace_probe: every request needs extra_params.tts_local_seed")
        width = self.model.acoustic_transformer.model_args.n_acoustic_codebook
        noise = torch.stack([torch.randn(width, generator=generators[row]) for row in range(rows)])
        return noise.to(device=input_hidden_states.device, dtype=input_hidden_states.dtype)

    def traced_make_omni_output(self, model_outputs, **kwargs):
        """Build the stage output, then write a trace record per tagged request.

        Writes nothing outside the ``audio_generation`` stage or when no request
        in the batch is tagged. Each record holds the request's tags, its step
        number, the frame's semantic and acoustic codes, its end flag and the top
        semantic logits. Returns the original output unchanged.

        Raises RuntimeError if tagged and untagged requests share a batch, if the
        acoustic transformer did not run in Python this step, or if the number of
        frames does not match the number of requests.
        """
        global _last_frames
        _last_frames = None
        output = make_omni_output(self, model_outputs, **kwargs)
        if self.model_stage != "audio_generation":
            return output
        tags = [_tag(info) for info in kwargs.get("model_intermediate_buffer") or []]
        if not any(tags):
            return output
        if None in tags:
            raise RuntimeError("voxtral_trace_probe: untagged request batched with traced requests")
        if _last_frames is None:
            raise RuntimeError(
                "voxtral_trace_probe: the acoustic transformer ran outside Python "
                "(CUDA graph?); set enforce_eager: true for stage 0"
            )
        frames = _last_frames
        if len(frames["codes"]) != len(tags):
            raise RuntimeError(
                f"voxtral_trace_probe: {len(frames['codes'])} frames for {len(tags)} requests"
            )
        for row, (run, prompt_id, req_id) in enumerate(tags):
            _write(
                {
                    "run": run,
                    "prompt_id": prompt_id,
                    "req_id": req_id,
                    "step": _steps[req_id],
                    "rows": len(tags),
                    "semantic": frames["codes"][row][0],
                    "acoustic": frames["codes"][row][1:],
                    "end": frames["end"][row],
                    "top_ids": frames["top_ids"][row],
                    "top_logits": frames["top_logits"][row],
                }
            )
            _steps[req_id] += 1
        return output

    cls._get_tts_local_generators = cpu_generators
    cls._make_acoustic_noise = cpu_noise
    cls.make_omni_output = traced_make_omni_output
    cls._trace_probe = True
    logger.warning("voxtral_trace_probe: patched %s in pid %d", cls.__name__, os.getpid())


def _tag(info) -> tuple[str, str, str] | None:
    """Return a request's ``(run, prompt_id, req_id)``, or None if it is untagged.

    ``info`` is one entry of ``model_intermediate_buffer``. The tags come from
    ``parity_run`` and ``parity_prompt_id`` in its sampling params' extra args.
    """
    extra_args = getattr(info.get("sampling_params"), "extra_args", None) or {}
    if "parity_run" not in extra_args:
        return None
    return extra_args["parity_run"], extra_args["parity_prompt_id"], info["req_id"]


def _write(record: dict) -> None:
    """Append ``record`` as one JSON line to this process's trace file.

    Opens ``$VOXTRAL_TRACE_DIR/trace-<pid>.jsonl`` on first use, and flushes
    after every record so no records are lost if the process is killed.
    """
    global _output
    if _output is None:
        path = Path(os.environ[TRACE_DIR_ENV]) / f"trace-{os.getpid()}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        _output = path.open("a")
        logger.warning("voxtral_trace_probe: writing traces to %s", path)
    _output.write(json.dumps(record) + "\n")
    _output.flush()
