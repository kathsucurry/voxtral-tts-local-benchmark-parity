# Voxtral-TTS trace parity: CUDA reference vs vllm-metal MPS

Local harness. Keep it out of the PR; report only the results.

| File | Purpose |
|---|---|
| `probe/` | vLLM general plugin. Found through `PYTHONPATH`; active only when `VOXTRAL_TRACE_DIR` is set. Seeds acoustic noise on CPU and writes one JSON line per request per frame. |
| `prompts.json` | 24 prompts: 8 preset voices × 3 texts (EN, FR, DE, ES, IT), each with its own `tts_local_seed` |
| `reference_deploy.yaml` | Upstream CUDA profile with stage-0 `enforce_eager: true` |
| `send_requests.py` | Sends tagged requests, N at a time |
| `grade.py` | Grades target traces against a reference run |

```
prompts.json ─► send_requests.py ─► server (stage-0 worker + probe) ─► traces-*/trace-<pid>.jsonl
                                                                              │
                                     grade.py (reference run vs target runs) ◄┘
```

Below, `H` is this directory. Each server must receive only harness requests:
the probe refuses to batch an untagged request with traced ones.

## 1. Reference on the NVIDIA machine

```bash
PYTHONPATH=$H/probe VOXTRAL_TRACE_DIR=$H/traces-cuda \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config $H/reference_deploy.yaml --host 127.0.0.1 --port 8091
```

The server log should show `voxtral_trace_probe: patched ...` for both
classes. Then, in another terminal:

```bash
python $H/send_requests.py --run cuda-b1 --batch-size 1
python $H/send_requests.py --run cuda-b1-repeat --batch-size 1
```

Copy `traces-cuda/` to `$H` on the Mac.

## 2. Target on the Mac

From the vllm-metal checkout:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 \
PYTHONPATH=$H/probe VOXTRAL_TRACE_DIR=$H/traces-mps \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config vllm_metal/pytorch_backend/deploy/voxtral_tts_mps.yaml \
  --host 127.0.0.1 --port 8091
```

```bash
python $H/send_requests.py --run mps-b1 --batch-size 1
python $H/send_requests.py --run mps-b1-repeat --batch-size 1
python $H/send_requests.py --run mps-b3 --batch-size 3
```

Use a new `--run` name for every run; the grader rejects a run name traced
twice. For a quick smoke test, add `--limit 3` to both the client and grader.
Add `--audio-dir DIR` to the client to listen to the outputs.

## 3. Grade

Check that each side repeats itself first. Expect all EXACT and 100% equal
acoustic codes; anything else means seeding or tracing is broken.

```bash
python $H/grade.py $H/traces-cuda --reference cuda-b1 --targets cuda-b1-repeat
python $H/grade.py $H/traces-mps --reference mps-b1 --targets mps-b1-repeat
```

Then the real comparison:

```bash
python $H/grade.py $H/traces-cuda $H/traces-mps --reference cuda-b1 --targets mps-b1 mps-b3
```

The output is Markdown and ends with a one-line summary; the exit status is 1 on
any FAIL or missing trace.

## Reading the results

- **Semantic grade** (the headline): EXACT, or TOP_K_MATCH when each side's
  token is in the other's top-5 at the first differing frame (the probe records
  top-8; `--top-k` can go up to 8). Everything after that frame is not compared.
- **Acoustic codes** are rounded from continuous values (21 levels). They are
  reported on frames before the first semantic difference. Off-by-1 flips are
  expected between CUDA and MPS in BF16; off by more than 1 deserves a look.
  "Frame 0 identical" compares the one frame whose inputs are certain to match.
- Each frame's codes are fed back as the next input, so an early acoustic flip
  can cause a later semantic difference. For a FAIL, compare "First acoustic
  difference" with the semantic frame and the logit gaps in the details.
- **Batch share** for `mps-b3` should show most frames decoded with 2 or 3
  requests; if it is mostly 1, the requests did not overlap.

PR line, filled in from the summary:

> Fresh CUDA/MPS semantic trace parity for 8 preset voices (24 prompts; EN, FR,
> DE, ES, IT) at B=1/3: X EXACT, Y TOP_K_MATCH, 0 FAIL. Acoustic codes on matched
> frames: A% equal, B% off by one level, none further.
