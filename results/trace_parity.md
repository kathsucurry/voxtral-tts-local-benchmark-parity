# Parity Test Results

Stage 0 (LLM and flow-matching decoder) was compared frame by frame between CUDA and PyTorch MPS, using 110 prompts in 9 languages and all 20 preset voices. Both sides used greedy decoding, bfloat16 and the same acoustic noise (`tts_local_seed: 42`, drawn on CPU).

**Result:** MPS differs from CUDA about as much as CUDA differs from itself when only the batch size changes. The FAILs trace back to floating-point rounding that grows over time, with no sign of an MPS-specific error.

**Semantic token parity (`--top-k 5`)**

| Target vs reference | EXACT | TOP_K_MATCH | FAIL | Acoustic codes equal* |
|---|---:|---:|---:|---:|
| MPS B=1 vs CUDA B=1 | 0 | 94 | 16 | 69.2% |
| MPS B=4 vs CUDA B=1 | 0 | 96 | 14 | 68.7% |
| MPS B=8 vs CUDA B=1 | 0 | 90 | 20 | 68.1% |
| CUDA B=4 vs CUDA B=1 | 0 | 92 | 18 | 68.4% |
| CUDA B=8 vs CUDA B=1 | 0 | 92 | 18 | 70.7% |
| MPS B=4 vs MPS B=1 | 0 | 93 | 17 | 70.9% |
| MPS B=8 vs MPS B=1 | 0 | 93 | 17 | 71.5% |

\* On frames before the first semantic difference.

Repeating B=1 on the same device gives 110/110 EXACT on both CUDA and MPS.

**Why there are FAILs**

Each frame's acoustic codes are rounded to discrete levels and fed back as input to the next frame. A tiny numerical difference can flip a code, which changes every later input until a semantic token differs. In all 16 B=1 FAILs, an acoustic code differs before the semantic token does.

**Same inputs on both devices**

For those 16 prompts, the LLM hidden states and noise recorded on CUDA were replayed into MPS on every frame (1,372 frames):

- Semantic tokens: 100% equal, with identical top-8 logit values.
- Acoustic codes: 98.41% equal, 1.58% off by one level, 0.02% off by more (max 3).
- Controls: replaying CUDA into CUDA and MPS into MPS is EXACT for all 16 prompts.

**Is the hidden-state difference rounding?**

float16 has 3 more mantissa bits than bfloat16, so rounding differences should shrink about 8x, while a logic error should not. Mean relative L2 difference of the LLM hidden states, on frames where both runs had the same token history (max in parentheses):

| Comparison (same 16 prompts) | bfloat16 | float16 | Mean ratio |
|---|---:|---:|---:|
| MPS vs CUDA, B=1 | 1.223% (1.547%) | 0.162% (0.282%) | 7.6x |
| CUDA B=4 vs B=1 | 1.152% (2.083%) | 0.144% (0.215%) | 8.0x |
| MPS B=4 vs B=1† | 1.012% (1.295%) | 0.130% (0.167%) | 7.8x |

† Excludes bit-identical frames: on MPS, batching does not change the hidden state of the first frame.

**Limits**

- The replay and float16 checks cover only the 16 prompts that FAIL at B=1.
- Both devices run the same vLLM-Omni model code, so an error shared by both would not show up.
- This compares stage 0 outputs, not the decoded audio.

<details>
<summary>Environment and reproduction</summary>

- Model: `mistralai/Voxtral-4B-TTS-2603`, revision `b81be46c3777f88621676791b512bb01dc1cb970`
- MPS: Apple M5 Max, 128 GB, macOS 26.7.3, torch 2.16.0.dev20261130, vLLM 0.35.0
- vllm-metal `98388a3`, vLLM-Omni `aaa6862`
- CUDA: RTX5070Ti, 16GB, 2.14.0+cu130, vLLM 0.35.0, vLLM-Omni `aaa6862`
- CUDA config: vLLM-Omni's Voxtral profile with `enforce_eager: true` and `tts_local_seed: 42` on stage 0

`H` is the harness directory. Start the MPS server with the trace probe:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 \
PYTHONPATH=$H/trace_parity/probe VOXTRAL_TRACE_DIR=$H/runs/traces-mps \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config vllm_metal/pytorch_backend/deploy/voxtral_tts_mps.yaml \
  --host 127.0.0.1 --port 8091
```

Send the prompts, then grade against the CUDA traces:

```bash
python $H/trace_parity/send_requests.py --run mps-b1 --batch-size 1
python $H/trace_parity/send_requests.py --run mps-b4 --batch-size 4
python $H/trace_parity/send_requests.py --run mps-b8 --batch-size 8
python $H/trace_parity/grade.py $H/runs/traces-cuda $H/runs/traces-mps \
  --reference cuda-b1 --targets mps-b1 mps-b4 mps-b8
```

For the replay, record CUDA with `--record-inputs`, then serve and grade with `inject_parity/`. For float16, add `dtype: float16` to stage 0 of both deploy configs.

</details>