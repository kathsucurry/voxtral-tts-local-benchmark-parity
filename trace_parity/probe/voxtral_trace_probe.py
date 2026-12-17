# SPDX-License-Identifier: Apache-2.0
"""Record Voxtral-TTS stage-0 frames for parity checks.

vLLM loads this general plugin in every process when this directory is on
PYTHONPATH. It does nothing unless VOXTRAL_TRACE_DIR is set. Then it:

- draws each request's flow-matching noise from a CPU generator seeded with
  ``tts_local_seed``, so CUDA and MPS start every frame from the same noise;
- appends one JSON line per tagged request per frame to
  ``$VOXTRAL_TRACE_DIR/trace-<pid>.jsonl``.

Requests are tagged by ``extra_params.parity_run`` and
``extra_params.parity_prompt_id``; untagged requests are not recorded. A
request that also sets ``extra_params.parity_record_inputs`` gets the acoustic
transformer's inputs (``llm_hidden`` and ``noise``) in each of its records, for
inject_parity. They are left out otherwise, as they make the traces far larger.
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
# Stage-0 output builders: Model Runner V2 (vllm-omni's default) calls the
# _mrv2 one, V1 the other. Both take the batch's requests as
# model_intermediate_buffer.
OUTPUT_METHODS = ("make_omni_output", "make_omni_output_mrv2")

logger = logging.getLogger("vllm.voxtral_trace_probe")

# Set by the acoustic transformer wrapper, read by the output builder wrapper
# in the same step.
_step_frames: dict | None = None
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

    After every call, the wrapper stores the frame's codes, end-of-audio flags,
    top ``TOP_K`` semantic logits and inputs (LLM hidden state and flow-matching
    noise) in ``_step_frames``, where the output builder wrapper picks them
    up. Patching a second time does nothing.
    """
    cls = module.FlowMatchingAudioTransformer
    if getattr(cls, "_trace_probe", False):
        return
    num_special = len(module.AudioSpecialTokens)
    forward = cls.forward

    def traced_forward(self, llm_hidden, cfg_alpha, noise=None):
        """Run ``forward()``, save its frame in ``_step_frames``, return its codes.

        Raises RuntimeError if the recomputed semantic argmax does not match the
        semantic code ``forward()`` chose.
        """
        global _step_frames

        inputs = {
            "llm_hidden": llm_hidden.detach().to(torch.float32, copy=True),
            "noise": None if noise is None else noise.detach().to(torch.float32, copy=True)
        }

        codes = forward(self, llm_hidden, cfg_alpha, noise=noise)
        # Recompute the semantic scores with forward()'s masking. The argmax
        # check fails loudly if upstream changes that masking.
        logits = self.semantic_codebook_output(llm_hidden).float()
        logits[:, self._empty_audio_token_id] = -float("inf")
        logits[:, num_special + self.model_args.semantic_codebook_size :] = -float("inf")
        if not torch.equal(logits.argmax(dim=-1), codes[:, 0]):
            raise RuntimeError("voxtral_trace_probe: recomputed semantic argmax differs from forward()")
        top = logits.topk(TOP_K, dim=-1)
        _step_frames = {
            "codes": codes.tolist(),
            "end": (codes[:, 0] == self._end_audio_token_id).tolist(),
            "top_ids": top.indices.tolist(),
            "top_logits": top.values.tolist(),
            **inputs,
        }
        return codes

    cls.forward = traced_forward
    cls._trace_probe = True
    logger.warning("voxtral_trace_probe: patched %s in pid %d", cls.__name__, os.getpid())


def _patch_tts(module) -> None:
    """Patch ``VoxtralTTSForConditionalGeneration`` for seeded noise and tracing.

    Replaces ``_get_tts_local_generators`` and ``_make_acoustic_noise`` so noise
    is drawn on CPU, and wraps each of ``OUTPUT_METHODS`` to write one trace
    record per tagged request per frame. Patching a second time does nothing.
    """
    cls = module.VoxtralTTSForConditionalGeneration
    if getattr(cls, "_trace_probe", False):
        return
    get_generators = cls._get_tts_local_generators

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
        batch_size = input_hidden_states.shape[0]
        row_generators = [generators.get(row_idx) for row_idx in range(batch_size)]
        if not any(generator is not None for generator in row_generators):
            raise RuntimeError("voxtral_trace_probe: every request needs extra_params.tts_local_seed")

        n_acoustic_codebook = self.model.acoustic_transformer.model_args.n_acoustic_codebook
        noise = torch.empty(
            (batch_size, n_acoustic_codebook),
            device="cpu",
            dtype=input_hidden_states.dtype,
        )
        for row_idx, generator in enumerate(row_generators):
            if generator is None:
                noise[row_idx].normal_()
                continue

            generator_device = torch.device(generator.device)
            output_device = noise.device
            same_device_index = (
                generator_device.index is None
                or output_device.index is None
                or generator_device.index == output_device.index
            )
            if generator_device.type != output_device.type or not same_device_index:
                raise RuntimeError(
                    "Request-local acoustic generator for row "
                    f"{row_idx} is on {generator_device}, but acoustic noise is on {output_device}."
                )
            noise[row_idx].normal_(generator=generator)

        return noise.to(device=input_hidden_states.device, dtype=input_hidden_states.dtype)

    def traced(make_output):
        """Return ``make_output`` wrapped to write the step's trace records."""

        def traced_make_output(self, model_outputs, **kwargs):
            """Build the stage output, then write a trace record per tagged request.

            Writes nothing outside the ``audio_generation`` stage or when no
            request in the batch is tagged. Each record holds the request's tags,
            its step number, the frame's semantic and acoustic codes, its end flag
            and the top semantic logits. For a request with
            ``parity_record_inputs``, it also holds the request's own row of the
            acoustic transformer's inputs (``llm_hidden`` and ``noise``). Returns
            the original output unchanged.

            Raises RuntimeError if tagged and untagged requests share a batch, if
            the acoustic transformer did not run in Python this step, or if the
            number of frames does not match the number of requests.
            """
            global _step_frames
            _step_frames = None
            output = make_output(self, model_outputs, **kwargs)
            if self.model_stage != "audio_generation":
                return output
            tags = [_tag(info) for info in kwargs.get("model_intermediate_buffer") or []]
            if not any(tags):
                return output
            if None in tags:
                raise RuntimeError("voxtral_trace_probe: untagged request batched with traced requests")
            if _step_frames is None:
                raise RuntimeError(
                    "voxtral_trace_probe: the acoustic transformer ran outside Python "
                    "(CUDA graph?); set enforce_eager: true for stage 0"
                )
            frames = _step_frames
            if len(frames["codes"]) != len(tags):
                raise RuntimeError(
                    f"voxtral_trace_probe: {len(frames['codes'])} frames for {len(tags)} requests"
                )

            if frames["noise"] is None:
                raise RuntimeError("voxtral_trace_probe: traced requests need extra_params.tts_local_seed")
            if any(record_inputs for *_, record_inputs in tags):
                hidden = frames["llm_hidden"].cpu().tolist()
                noise = frames["noise"].cpu().tolist()

            for row, (run, prompt_id, req_id, record_inputs) in enumerate(tags):
                record = {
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
                if record_inputs:
                    record["noise"] = noise[row]
                    record["llm_hidden"] = hidden[row]
                _write(record)
                _steps[req_id] += 1
            return output

        return traced_make_output

    cls._get_tts_local_generators = cpu_generators
    cls._make_acoustic_noise = cpu_noise
    for name in OUTPUT_METHODS:
        setattr(cls, name, traced(getattr(cls, name)))
    cls._trace_probe = True
    logger.warning("voxtral_trace_probe: patched %s in pid %d", cls.__name__, os.getpid())


def _tag(info) -> tuple[str, str, str, bool] | None:
    """Return a request's ``(run, prompt_id, req_id, record_inputs)``, or None if untagged.

    ``info`` is one entry of ``model_intermediate_buffer``. The tags come from
    ``parity_run``, ``parity_prompt_id`` and the optional
    ``parity_record_inputs`` in its sampling params' extra args.
    """
    extra_args = getattr(info.get("sampling_params"), "extra_args", None) or {}
    if "parity_run" not in extra_args:
        return None
    return (
        extra_args["parity_run"],
        extra_args["parity_prompt_id"],
        info["req_id"],
        bool(extra_args.get("parity_record_inputs", False)),
    )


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
