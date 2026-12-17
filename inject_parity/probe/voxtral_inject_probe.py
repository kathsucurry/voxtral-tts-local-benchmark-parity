# SPDX-License-Identifier: Apache-2.0
"""Replay recorded acoustic-transformer inputs in Voxtral-TTS stage 0.

vLLM loads this general plugin in every process when this directory is on
PYTHONPATH. It does nothing unless VOXTRAL_INJECT_TRACE_DIR is set. Then, for
each request tagged with ``extra_params.parity_inject_run``, it:

- replaces the LLM hidden state and the flow-matching noise passed to
  ``FlowMatchingAudioTransformer.forward`` at step N with the ones the
  trace_parity probe recorded at step N for the same prompt in that run;
- appends one JSON line per tagged request per frame to
  ``$VOXTRAL_INJECT_TRACE_DIR/inject-<pid>.jsonl``, in the trace_parity record
  format plus ``inject_run`` and how far this server's own LLM hidden state is
  from the injected one: ``hidden_max_abs_diff``, ``hidden_rel_l2`` and
  ``hidden_cosine``.

Recorded runs are read from the ``trace-*.jsonl`` files in the directories
listed in VOXTRAL_INJECT_SOURCES (separated by ``os.pathsep``). The records must
include ``llm_hidden`` and ``noise``: record the run with
``trace_parity/send_requests.py --record-inputs``.

When a request runs past the end of its recorded run, there is nothing left to
inject: the probe ends that request on that step and does not record the frame.

Do not put the trace_parity probe on PYTHONPATH at the same time.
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

TRACE_DIR_ENV = "VOXTRAL_INJECT_TRACE_DIR"
SOURCES_ENV = "VOXTRAL_INJECT_SOURCES"
TOP_K = 8
GENERATION_MODULE = "vllm_omni.model_executor.models.voxtral_tts.voxtral_tts_audio_generation"
TTS_MODULE = "vllm_omni.model_executor.models.voxtral_tts.voxtral_tts"
# Stage-0 output builders: Model Runner V2 (vllm-omni's default) calls the
# _mrv2 one, V1 the other. Both take the batch's requests as
# model_intermediate_buffer.
OUTPUT_METHODS = ("make_omni_output", "make_omni_output_mrv2")

logger = logging.getLogger("vllm.voxtral_inject_probe")

# Set by the output builder wrapper before the acoustic transformer runs:
# one entry per batch row, either the recorded (llm_hidden, noise) for that
# row's step, or None past the end of the recording.
_plan: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None
# Set by the acoustic transformer wrapper, read by the output builder wrapper
# in the same step.
_step_frames: dict | None = None
_steps: defaultdict[str, int] = defaultdict(int)
# Recorded inputs per run: prompt_id -> (llm_hidden [N, D], noise [N, C]), float32 on CPU.
_recordings: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
_warned_missing: set[tuple[str, str]] = set()
_output = None


def register() -> None:
    """Install the probe in this process if VOXTRAL_INJECT_TRACE_DIR is set.

    vLLM calls this plugin entry point in each process. It patches the target
    modules that are already imported and adds an import hook that patches the
    rest when they are first imported. Does nothing if the variable is unset.
    Raises RuntimeError if VOXTRAL_INJECT_SOURCES is not set as well.
    """
    if not os.environ.get(TRACE_DIR_ENV):
        return
    if not os.environ.get(SOURCES_ENV):
        raise RuntimeError(f"voxtral_inject_probe: {TRACE_DIR_ENV} is set but {SOURCES_ENV} is not")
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
    """Wrap ``FlowMatchingAudioTransformer.forward`` to inject recorded inputs.

    When ``_plan`` is set, the wrapper builds the batch's ``llm_hidden`` and
    ``noise`` from it, runs ``forward()`` on them, and stores the frame's codes,
    end flags, top ``TOP_K`` semantic logits and how far this server's own
    ``llm_hidden`` is from the injected one (largest absolute difference,
    relative L2 error and cosine similarity) in ``_step_frames``. When
    ``_plan`` is None, it runs ``forward()`` unchanged. Patching a second time
    does nothing.
    """
    cls = module.FlowMatchingAudioTransformer
    if getattr(cls, "_inject_probe", False):
        return
    num_special = len(module.AudioSpecialTokens)
    forward = cls.forward

    def injecting_forward(self, llm_hidden, cfg_alpha, noise=None):
        """Run ``forward()`` on the recorded inputs of each row, return its codes.

        Rows past the end of their recording keep their own ``llm_hidden``, get
        zero noise, and have their codes replaced by an end-of-audio frame.

        Raises RuntimeError if the plan does not have one entry per row, if a
        recorded tensor has the wrong width or is not exactly representable in
        this server's dtype, or if the recomputed semantic argmax does not match
        the semantic code ``forward()`` chose.
        """
        global _step_frames
        plan = _plan
        if plan is None:
            return forward(self, llm_hidden, cfg_alpha, noise=noise)
        rows, width = llm_hidden.shape
        if len(plan) != rows:
            raise RuntimeError(f"voxtral_inject_probe: {len(plan)} planned rows for {rows} hidden rows")
        n_acoustic = self.model_args.n_acoustic_codebook
        own_hidden = llm_hidden.detach().float().cpu()
        recorded_hidden = torch.stack([own_hidden[row] if entry is None else entry[0] for row, entry in enumerate(plan)])
        recorded_noise = torch.stack([torch.zeros(n_acoustic) if entry is None else entry[1] for entry in plan])
        if recorded_hidden.shape[1] != width or recorded_noise.shape[1] != n_acoustic:
            raise RuntimeError(
                f"voxtral_inject_probe: recorded inputs are {recorded_hidden.shape[1]} + {recorded_noise.shape[1]} "
                f"wide, but this model takes {width} + {n_acoustic}"
            )
        injected_hidden = _exact_cast(recorded_hidden, llm_hidden.dtype, "llm_hidden").to(llm_hidden.device)
        injected_noise = _exact_cast(recorded_noise, llm_hidden.dtype, "noise").to(llm_hidden.device)

        codes = forward(self, injected_hidden, cfg_alpha, noise=injected_noise)
        # Recompute the semantic scores with forward()'s masking. The argmax
        # check fails loudly if upstream changes that masking.
        logits = self.semantic_codebook_output(injected_hidden).float()
        logits[:, self._empty_audio_token_id] = -float("inf")
        logits[:, num_special + self.model_args.semantic_codebook_size :] = -float("inf")
        if not torch.equal(logits.argmax(dim=-1), codes[:, 0]):
            raise RuntimeError("voxtral_inject_probe: recomputed semantic argmax differs from forward()")
        top = logits.topk(TOP_K, dim=-1)
        for row, entry in enumerate(plan):
            if entry is None:
                # forward() writes this frame for an end-of-audio semantic code.
                codes[row, 0] = self._end_audio_token_id
                codes[row, 1:] = self._empty_audio_token_id + num_special
        # Whole-vector measures in float64, so a cosine near 1 keeps its digits.
        own, recorded = own_hidden.double(), recorded_hidden.double()
        _step_frames = {
            "codes": codes.tolist(),
            "end": (codes[:, 0] == self._end_audio_token_id).tolist(),
            "top_ids": top.indices.tolist(),
            "top_logits": top.values.tolist(),
            "hidden_max_abs_diff": (own_hidden - recorded_hidden).abs().amax(dim=-1).tolist(),
            "hidden_rel_l2": ((own - recorded).norm(dim=-1) / recorded.norm(dim=-1)).tolist(),
            "hidden_cosine": torch.nn.functional.cosine_similarity(own, recorded, dim=-1).tolist(),
        }
        return codes

    cls.forward = injecting_forward
    cls._inject_probe = True
    logger.warning("voxtral_inject_probe: patched %s in pid %d", cls.__name__, os.getpid())


def _patch_tts(module) -> None:
    """Wrap each of ``VoxtralTTSForConditionalGeneration``'s ``OUTPUT_METHODS`` for injection.

    The wrapper sets ``_plan`` for the batch before the acoustic transformer
    runs, then writes one record per tagged request per injected frame.
    Patching a second time does nothing.
    """
    cls = module.VoxtralTTSForConditionalGeneration
    if getattr(cls, "_inject_probe", False):
        return

    def injecting(make_output):
        """Return ``make_output`` wrapped to inject recorded inputs and write the frames."""

        def injecting_make_output(self, model_outputs, **kwargs):
            """Build the stage output from recorded inputs, then write the frames.

            Changes nothing outside the ``audio_generation`` stage or when no
            request in the batch is tagged. Each record holds the request's tags,
            the run it replays, its step number, the frame's semantic and acoustic
            codes, its end flag, the top semantic logits, and the largest absolute
            difference, relative L2 error and cosine similarity between this
            server's own LLM hidden state and the injected one. Frames past the
            end of the recording are not written.

            Raises RuntimeError if tagged and untagged requests share a batch, if
            the acoustic transformer runs as a CUDA graph or did not run in Python
            this step, or if the number of frames does not match the number of
            requests.
            """
            global _plan, _step_frames
            if self.model_stage != "audio_generation":
                return make_output(self, model_outputs, **kwargs)
            tags = [_tag(info) for info in kwargs.get("model_intermediate_buffer") or []]
            if not any(tags):
                return make_output(self, model_outputs, **kwargs)
            if None in tags:
                raise RuntimeError("voxtral_inject_probe: untagged request batched with injected requests")
            if getattr(self, "_cudagraph_acoustic_transformer", None) is not None:
                raise RuntimeError(
                    "voxtral_inject_probe: the acoustic transformer runs as a CUDA graph; "
                    "set enforce_eager: true for stage 0"
                )
            plan = [
                _recorded_inputs(inject_run, prompt_id, _steps[req_id]) for _, prompt_id, inject_run, req_id in tags
            ]
            _plan, _step_frames = plan, None
            try:
                output = make_output(self, model_outputs, **kwargs)
            finally:
                _plan = None
            if _step_frames is None:
                raise RuntimeError("voxtral_inject_probe: the acoustic transformer did not run in Python this step")
            frames = _step_frames
            if len(frames["codes"]) != len(tags):
                raise RuntimeError(f"voxtral_inject_probe: {len(frames['codes'])} frames for {len(tags)} requests")
            for row, (run, prompt_id, inject_run, req_id) in enumerate(tags):
                if plan[row] is not None:
                    _write(
                        {
                            "run": run,
                            "prompt_id": prompt_id,
                            "req_id": req_id,
                            "inject_run": inject_run,
                            "step": _steps[req_id],
                            "rows": len(tags),
                            "semantic": frames["codes"][row][0],
                            "acoustic": frames["codes"][row][1:],
                            "end": frames["end"][row],
                            "top_ids": frames["top_ids"][row],
                            "top_logits": frames["top_logits"][row],
                            "hidden_max_abs_diff": frames["hidden_max_abs_diff"][row],
                            "hidden_rel_l2": frames["hidden_rel_l2"][row],
                            "hidden_cosine": frames["hidden_cosine"][row],
                        }
                    )
                _steps[req_id] += 1
            return output

        return injecting_make_output

    for name in OUTPUT_METHODS:
        setattr(cls, name, injecting(getattr(cls, name)))
    cls._inject_probe = True
    logger.warning("voxtral_inject_probe: patched %s in pid %d", cls.__name__, os.getpid())


def _tag(info) -> tuple[str, str, str, str] | None:
    """Return a request's ``(run, prompt_id, inject_run, req_id)``, or None if untagged.

    ``info`` is one entry of ``model_intermediate_buffer``. The tags come from
    ``parity_run``, ``parity_prompt_id`` and ``parity_inject_run`` in its
    sampling params' extra args.
    """
    extra_args = getattr(info.get("sampling_params"), "extra_args", None) or {}
    if "parity_inject_run" not in extra_args:
        return None
    return extra_args["parity_run"], extra_args["parity_prompt_id"], extra_args["parity_inject_run"], info["req_id"]


def _recorded_inputs(run: str, prompt_id: str, step: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the ``(llm_hidden, noise)`` recorded for ``prompt_id`` at ``step`` in ``run``.

    Loads the run on first use. Returns None past the end of the recording, and
    for a prompt the run does not have, which is logged once.
    """
    if run not in _recordings:
        _recordings[run] = _load(run)
    recording = _recordings[run].get(prompt_id)
    if recording is None:
        if (run, prompt_id) not in _warned_missing:
            _warned_missing.add((run, prompt_id))
            logger.warning("voxtral_inject_probe: run %s has no frames for %s; ending it", run, prompt_id)
        return None
    hidden, noise = recording
    if step >= hidden.shape[0]:
        return None
    return hidden[step], noise[step]


def _load(run: str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Read ``run``'s recorded inputs from the trace files in VOXTRAL_INJECT_SOURCES.

    Returns ``{prompt_id: (llm_hidden [N, D], noise [N, C])}`` as float32 CPU
    tensors, row N being step N. Raises RuntimeError if no source file has the
    run, if a prompt was traced by more than one request or has missing or
    repeated steps, or if a record lacks ``llm_hidden`` or ``noise``.
    """
    records = defaultdict(list)
    for directory in os.environ[SOURCES_ENV].split(os.pathsep):
        for path in sorted(Path(directory).glob("trace-*.jsonl")):
            with path.open() as lines:
                for line in lines:
                    record = json.loads(line)
                    if record["run"] == run:
                        records[record["prompt_id"]].append(record)
    if not records:
        raise RuntimeError(f"voxtral_inject_probe: no trace records for run {run} in {SOURCES_ENV}")
    recordings = {}
    for prompt_id, frames in records.items():
        if len({frame["req_id"] for frame in frames}) != 1:
            raise RuntimeError(f"voxtral_inject_probe: {run} {prompt_id} was traced by more than one request")
        frames.sort(key=lambda frame: frame["step"])
        if [frame["step"] for frame in frames] != list(range(len(frames))):
            raise RuntimeError(f"voxtral_inject_probe: {run} {prompt_id} has missing or repeated steps")
        if any(frame.get("llm_hidden") is None or frame.get("noise") is None for frame in frames):
            raise RuntimeError(
                f"voxtral_inject_probe: {run} {prompt_id} has no llm_hidden or noise; "
                "record it with trace_parity/send_requests.py --record-inputs"
            )
        hidden = torch.tensor([frame["llm_hidden"] for frame in frames], dtype=torch.float32)
        noise = torch.tensor([frame["noise"] for frame in frames], dtype=torch.float32)
        recordings[prompt_id] = (hidden, noise)
    frames = sum(hidden.shape[0] for hidden, _ in recordings.values())
    logger.warning("voxtral_inject_probe: loaded run %s: %d prompts, %d frames", run, len(recordings), frames)
    return recordings


def _exact_cast(values: torch.Tensor, dtype: torch.dtype, name: str) -> torch.Tensor:
    """Return ``values`` cast to ``dtype``, checking that no value changes.

    Raises RuntimeError if any value is not exactly representable in ``dtype``,
    which means the recording came from a server running in another dtype.
    """
    cast = values.to(dtype)
    if not torch.equal(cast.float(), values):
        raise RuntimeError(
            f"voxtral_inject_probe: recorded {name} does not fit {dtype} exactly; "
            "the recording ran in a different dtype"
        )
    return cast


def _write(record: dict) -> None:
    """Append ``record`` as one JSON line to this process's trace file.

    Opens ``$VOXTRAL_INJECT_TRACE_DIR/inject-<pid>.jsonl`` on first use, and
    flushes after every record so no records are lost if the process is killed.
    """
    global _output
    if _output is None:
        path = Path(os.environ[TRACE_DIR_ENV]) / f"inject-{os.getpid()}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        _output = path.open("a")
        logger.warning("voxtral_inject_probe: writing traces to %s", path)
    _output.write(json.dumps(record) + "\n")
    _output.flush()
