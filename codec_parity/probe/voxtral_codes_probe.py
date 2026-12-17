# SPDX-License-Identifier: Apache-2.0
"""Make Voxtral-TTS stage 0 emit the codes of a recorded run.

vLLM loads this general plugin in every process when this directory is on
PYTHONPATH. It does nothing unless VOXTRAL_CODES_SOURCES is set. Then, for each
request tagged with ``extra_params.parity_codes_run``, it replaces the frame
``FlowMatchingAudioTransformer.forward`` returns at step N with the codes
recorded at step N for the same prompt (``extra_params.parity_prompt_id``) in
that run. Everything downstream, including the frame fed back to the LLM, the
end-of-audio decision and stage 1, the audio tokenizer, gets the recorded codes,
so two servers decode exactly the same codes into audio.

Recorded runs are read from the ``trace-*.jsonl`` (trace_parity) and
``inject-*.jsonl`` (inject_parity) files in the directories listed in
VOXTRAL_CODES_SOURCES (separated by ``os.pathsep``). Every trace record holds
its frame's codes; no extra recording is needed.

A request that runs past the end of its recording, or whose prompt the run does
not have, is ended on that step. Untagged requests are left alone.

With VOXTRAL_CODEC_DTYPE=float32, stage 1's audio tokenizer is moved to float32
before its weights load, and decodes in float32 while the rest of the server
keeps its dtype. A deploy-level ``dtype`` cannot do this: it applies to every
stage, and the vllm-metal MPS worker accepts only float16 and bfloat16 models.

Do not put another parity probe on PYTHONPATH at the same time.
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

SOURCES_ENV = "VOXTRAL_CODES_SOURCES"
CODEC_DTYPE_ENV = "VOXTRAL_CODEC_DTYPE"
GENERATION_MODULE = "vllm_omni.model_executor.models.voxtral_tts.voxtral_tts_audio_generation"
TTS_MODULE = "vllm_omni.model_executor.models.voxtral_tts.voxtral_tts"
# Stage-0 output builders: Model Runner V2 (vllm-omni's default) calls the
# _mrv2 one, V1 the other. Both take the batch's requests as
# model_intermediate_buffer.
OUTPUT_METHODS = ("make_omni_output", "make_omni_output_mrv2")

logger = logging.getLogger("vllm.voxtral_codes_probe")

# Plan entry meaning "end this request on this step".
_END = "end"
# Set by the output builder wrapper before the acoustic transformer runs: one
# entry per batch row, either None (untagged: leave the frame alone), _END, or
# the recorded codes for that row's step.
_plan: list[torch.Tensor | str | None] | None = None
# Set by the acoustic transformer wrapper once it has applied the plan.
_applied = False
_steps: defaultdict[str, int] = defaultdict(int)
# Recorded codes per run: prompt_id -> LongTensor [N, 1 + n_acoustic_codebook].
_recordings: dict[str, dict[str, torch.Tensor]] = {}
_warned_missing: set[tuple[str, str]] = set()


def register() -> None:
    """Install the probe in this process if VOXTRAL_CODES_SOURCES is set.

    vLLM calls this plugin entry point in each process. It patches the target
    modules that are already imported and adds an import hook that patches the
    rest when they are first imported. Does nothing if the variable is unset.
    Raises ValueError if VOXTRAL_CODEC_DTYPE is set to anything but float32,
    or without VOXTRAL_CODES_SOURCES.
    """
    codec_dtype = os.environ.get(CODEC_DTYPE_ENV)
    if codec_dtype not in (None, "float32"):
        raise ValueError(f"voxtral_codes_probe: {CODEC_DTYPE_ENV} must be float32 or unset, got {codec_dtype!r}")
    if not os.environ.get(SOURCES_ENV):
        if codec_dtype:
            raise ValueError(f"voxtral_codes_probe: {CODEC_DTYPE_ENV} needs {SOURCES_ENV}")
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
    """Wrap ``FlowMatchingAudioTransformer.forward`` to return recorded codes.

    When ``_plan`` is set, the wrapper runs ``forward()``, then overwrites each
    planned row of its codes and sets ``_applied``. When ``_plan`` is None, it
    returns ``forward()``'s codes unchanged. Patching a second time does nothing.
    """
    cls = module.FlowMatchingAudioTransformer
    if getattr(cls, "_codes_probe", False):
        return
    num_special = len(module.AudioSpecialTokens)
    forward = cls.forward

    def replaying_forward(self, llm_hidden, cfg_alpha, noise=None):
        """Run ``forward()``, then replace planned rows with recorded codes.

        A row planned as ``_END`` gets the frame ``forward()`` writes for an
        end-of-audio semantic code. Raises RuntimeError if the plan does not
        have one entry per row or a recorded frame has the wrong width.
        """
        global _applied
        codes = forward(self, llm_hidden, cfg_alpha, noise=noise)
        plan = _plan
        if plan is None:
            return codes
        if len(plan) != codes.shape[0]:
            raise RuntimeError(f"voxtral_codes_probe: {len(plan)} planned rows for {codes.shape[0]} frames")
        for row, entry in enumerate(plan):
            if entry is None:
                continue
            if isinstance(entry, str):
                codes[row, 0] = self._end_audio_token_id
                codes[row, 1:] = self._empty_audio_token_id + num_special
                continue
            if entry.numel() != codes.shape[1]:
                raise RuntimeError(
                    f"voxtral_codes_probe: recorded frames have {entry.numel()} codes, this model {codes.shape[1]}"
                )
            codes[row] = entry.to(device=codes.device, dtype=codes.dtype)
        _applied = True
        return codes

    cls.forward = replaying_forward
    cls._codes_probe = True
    logger.warning("voxtral_codes_probe: patched %s in pid %d", cls.__name__, os.getpid())


def _patch_tts(module) -> None:
    """Wrap each of ``VoxtralTTSForConditionalGeneration``'s ``OUTPUT_METHODS`` to plan each step.

    The wrapper sets ``_plan`` for the batch before the acoustic transformer
    runs and advances each tagged request's step afterwards. With
    VOXTRAL_CODEC_DTYPE=float32, also wraps ``load_weights`` so stage 1's audio
    tokenizer is moved to float32 first. Patching a second time does nothing.
    """
    cls = module.VoxtralTTSForConditionalGeneration
    if getattr(cls, "_codes_probe", False):
        return

    def replaying(make_output):
        """Return ``make_output`` wrapped to emit each tagged request's recorded codes."""

        def replaying_make_output(self, model_outputs, **kwargs):
            """Build the stage output with each tagged request's recorded codes.

            Changes nothing outside the ``audio_generation`` stage or when no
            request in the batch is tagged. Raises RuntimeError if the acoustic
            transformer runs as a CUDA graph or did not run in Python this step.
            """
            global _plan, _applied
            if self.model_stage != "audio_generation":
                return make_output(self, model_outputs, **kwargs)
            tags = [_tag(info) for info in kwargs.get("model_intermediate_buffer") or []]
            if not any(tags):
                return make_output(self, model_outputs, **kwargs)
            if getattr(self, "_cudagraph_acoustic_transformer", None) is not None:
                raise RuntimeError(
                    "voxtral_codes_probe: the acoustic transformer runs as a CUDA graph; "
                    "set enforce_eager: true for stage 0"
                )
            _plan = [None if tag is None else _recorded_codes(tag[0], tag[1], _steps[tag[2]]) for tag in tags]
            _applied = False
            try:
                output = make_output(self, model_outputs, **kwargs)
            finally:
                _plan = None
            if not _applied:
                raise RuntimeError("voxtral_codes_probe: the acoustic transformer did not run in Python this step")
            for tag in tags:
                if tag is not None:
                    _steps[tag[2]] += 1
            return output

        return replaying_make_output

    for name in OUTPUT_METHODS:
        setattr(cls, name, replaying(getattr(cls, name)))

    if os.environ.get(CODEC_DTYPE_ENV) == "float32":
        load_weights = cls.load_weights

        def float32_codec_load_weights(self, weights):
            """Move stage 1's audio tokenizer to float32, then load the weights into it."""
            if self.audio_tokenizer is not None:
                _use_float32(self.audio_tokenizer)
            return load_weights(self, weights)

        cls.load_weights = float32_codec_load_weights

    cls._codes_probe = True
    logger.warning("voxtral_codes_probe: patched %s in pid %d", cls.__name__, os.getpid())


def _use_float32(tokenizer: torch.nn.Module) -> None:
    """Make the audio tokenizer decode in full float32 precision.

    Called before the weights load, so they are copied in at the checkpoint's
    precision. ``decode_helper_batch_async`` decodes in its decoder's dtype, so
    decoding follows. flash_attn has no float32 kernels, so attention takes the
    tokenizer's own SDPA path, the one MPS always takes. On CUDA, TF32 is
    turned off in this stage-1 process so float32 convolutions and matmuls are
    not rounded to TF32.
    """
    sys.modules[type(tokenizer).__module__].HAS_FLASH_ATTN = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    tokenizer.float()
    logger.warning("voxtral_codes_probe: audio tokenizer decodes in float32 with SDPA in pid %d", os.getpid())


def _tag(info) -> tuple[str, str, str] | None:
    """Return a request's ``(codes_run, prompt_id, req_id)``, or None if untagged.

    ``info`` is one entry of ``model_intermediate_buffer``. The tags come from
    ``parity_codes_run`` and ``parity_prompt_id`` in its sampling params' extra
    args.
    """
    extra_args = getattr(info.get("sampling_params"), "extra_args", None) or {}
    if "parity_codes_run" not in extra_args:
        return None
    return extra_args["parity_codes_run"], extra_args["parity_prompt_id"], info["req_id"]


def _recorded_codes(run: str, prompt_id: str, step: int) -> torch.Tensor | str:
    """Return the codes recorded for ``prompt_id`` at ``step`` in ``run``, or ``_END``.

    Loads the run on first use. Returns ``_END`` past the end of the recording,
    and for a prompt the run does not have, which is logged once.
    """
    if run not in _recordings:
        _recordings[run] = _load(run)
    codes = _recordings[run].get(prompt_id)
    if codes is None:
        if (run, prompt_id) not in _warned_missing:
            _warned_missing.add((run, prompt_id))
            logger.warning("voxtral_codes_probe: run %s has no frames for %s; ending it", run, prompt_id)
        return _END
    if step >= codes.shape[0]:
        return _END
    return codes[step]


def _load(run: str) -> dict[str, torch.Tensor]:
    """Read ``run``'s recorded codes from the trace files in VOXTRAL_CODES_SOURCES.

    Returns ``{prompt_id: codes}``, ``codes`` being a LongTensor whose row N is
    step N's ``[semantic, *acoustic]``. Raises RuntimeError if no source file
    has the run, or if a prompt was traced by more than one request or has
    missing or repeated steps.
    """
    records = defaultdict(list)
    for directory in os.environ[SOURCES_ENV].split(os.pathsep):
        paths = sorted([*Path(directory).glob("trace-*.jsonl"), *Path(directory).glob("inject-*.jsonl")])
        for path in paths:
            with path.open() as lines:
                for line in lines:
                    record = json.loads(line)
                    if record["run"] == run:
                        records[record["prompt_id"]].append(record)
    if not records:
        raise RuntimeError(f"voxtral_codes_probe: no trace records for run {run} in {SOURCES_ENV}")
    recordings = {}
    for prompt_id, frames in records.items():
        if len({frame["req_id"] for frame in frames}) != 1:
            raise RuntimeError(f"voxtral_codes_probe: {run} {prompt_id} was traced by more than one request")
        frames.sort(key=lambda frame: frame["step"])
        if [frame["step"] for frame in frames] != list(range(len(frames))):
            raise RuntimeError(f"voxtral_codes_probe: {run} {prompt_id} has missing or repeated steps")
        recordings[prompt_id] = torch.tensor(
            [[frame["semantic"], *frame["acoustic"]] for frame in frames], dtype=torch.long
        )
    frames = sum(codes.shape[0] for codes in recordings.values())
    logger.warning("voxtral_codes_probe: loaded run %s: %d prompts, %d frames", run, len(recordings), frames)
    return recordings
