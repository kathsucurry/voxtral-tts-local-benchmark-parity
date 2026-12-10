# Voxtral-TTS on vllm-metal MPS: parity and benchmark harness

Local harness. Keep it out of the PR; report only the results.

```
trace_parity/         CUDA reference vs MPS, frame by frame (semantic tokens, acoustic codes)
inject_parity/        same, but every frame replays the reference's recorded LLM hidden state and noise
streaming_parity.py   streamed vs non-streamed audio, byte for byte
bench.py              streaming latency and real-time-factor benchmark
runs/                 run outputs, ignored by git: traces, WAVs, benchmark JSON
```

Below, `H` is this directory. Every server listens on `127.0.0.1:8091`.

## Trace parity: CUDA reference vs MPS

| File in `trace_parity/` | Purpose |
|---|---|
| `probe/` | vLLM general plugin. Found through `PYTHONPATH`; active only when `VOXTRAL_TRACE_DIR` is set. Seeds acoustic noise on CPU and writes one JSON line per request per frame. |
| `prompts.json` | 24 prompts: 8 preset voices × 3 texts (EN, FR, DE, ES, IT), each with its own `tts_local_seed` |
| `reference_deploy.yaml` | Upstream CUDA profile with stage-0 `enforce_eager: true` |
| `send_requests.py` | Sends tagged requests, N at a time |
| `grade.py` | Grades target traces against a reference run |

```
prompts.json ─► send_requests.py ─► server (stage-0 worker + probe) ─► runs/traces-*/trace-<pid>.jsonl
                                                                                   │
                                          grade.py (reference run vs target runs) ◄┘
```

Each server must receive only harness requests: the probe refuses to batch an
untagged request with traced ones.

### 1. Reference on the NVIDIA machine

```bash
PYTHONPATH=$H/trace_parity/probe VOXTRAL_TRACE_DIR=$H/runs/traces-cuda \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config $H/trace_parity/reference_deploy.yaml --host 127.0.0.1 --port 8091
```

The server log should show `voxtral_trace_probe: patched ...` for both
classes. Then, in another terminal:

```bash
python $H/trace_parity/send_requests.py --run cuda-b1 --batch-size 1
python $H/trace_parity/send_requests.py --run cuda-b1-repeat --batch-size 1
```

Copy `runs/traces-cuda/` to `$H/runs/` on the Mac.

### 2. Target on the Mac

From the vllm-metal checkout:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 \
PYTHONPATH=$H/trace_parity/probe VOXTRAL_TRACE_DIR=$H/runs/traces-mps \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config vllm_metal/pytorch_backend/deploy/voxtral_tts_mps.yaml \
  --host 127.0.0.1 --port 8091
```

```bash
python $H/trace_parity/send_requests.py --run mps-b1 --batch-size 1
python $H/trace_parity/send_requests.py --run mps-b1-repeat --batch-size 1
python $H/trace_parity/send_requests.py --run mps-b4 --batch-size 4
python $H/trace_parity/send_requests.py --run mps-b8 --batch-size 8
```

Use a new `--run` name for every run; the grader rejects a run name traced
twice. For a quick smoke test, add `--limit 3` to both the client and grader.
Add `--audio-dir $H/runs/audio-<run>` to the client to listen to the outputs.

### 3. Grade

Check that each side repeats itself first. Expect all EXACT and 100% equal
acoustic codes; anything else means seeding or tracing is broken.

```bash
python $H/trace_parity/grade.py $H/runs/traces-cuda --reference cuda-b1 --targets cuda-b1-repeat
python $H/trace_parity/grade.py $H/runs/traces-mps --reference mps-b1 --targets mps-b1-repeat
```

Then the real comparison:

```bash
python $H/trace_parity/grade.py $H/runs/traces-cuda $H/runs/traces-mps \
  --reference cuda-b1 --targets mps-b1 mps-b4 mps-b8
```

If B=4 or B=8 fails but B=1 passes, grade batching alone on one device:

```bash
python $H/trace_parity/grade.py $H/runs/traces-mps --reference mps-b1 --targets mps-b4 mps-b8
```

The output is Markdown and ends with a one-line summary; the exit status is 1 on
any FAIL or missing trace.

### Reading the results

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
- **Batch share** for `mps-b4` and `mps-b8` should show most frames decoded
  with several requests; if it is mostly 1, the requests did not overlap.

PR line, filled in from the summary:

> Fresh CUDA/MPS semantic trace parity for 8 preset voices (24 prompts; EN, FR,
> DE, ES, IT) at B=1/4/8: X EXACT, Y TOP_K_MATCH, 0 FAIL. Acoustic codes on matched
> frames: A% equal, B% off by one level, none further.

## Injected-input parity: same inputs on CUDA and MPS (inject_parity)

In trace_parity, each frame's codes feed the LLM's next step, so one early
difference changes every later input. inject_parity removes that: on every
frame, it hands the acoustic transformer (semantic head and flow-matching
decoder) the LLM hidden state and noise that the trace_parity probe recorded at
that frame in a reference run. Each frame is then an independent same-input
test, and all frames are compared. Matching codes everywhere mean CUDA and MPS
produce the same results from the same inputs.

| File in `inject_parity/` | Purpose |
|---|---|
| `probe/` | vLLM general plugin. Active only when `VOXTRAL_INJECT_TRACE_DIR` is set. Reads the recorded inputs from the `trace-*.jsonl` files in `VOXTRAL_INJECT_SOURCES` (`:`-separated directories) and writes `inject-<pid>.jsonl`. |
| `send_requests.py` | Sends `trace_parity/prompts.json`, tagged with `--inject-run`, the run to replay |
| `grade.py` | Grades each injected run against the run it replayed |

Put only one probe directory on `PYTHONPATH`. Like trace_parity, each server
must receive only harness requests.

### 1. Record a reference with inputs

The current trace_parity probe writes `llm_hidden` and `noise` into every
record. Older traces lack them, so record a new run on the NVIDIA machine
(step 1 of trace parity, new run name):

```bash
python $H/trace_parity/send_requests.py --run cuda-b1-inputs --batch-size 1
```

### 2. Replay it on both machines

Restart each server with the inject_parity probe. On the NVIDIA machine, as a
control:

```bash
PYTHONPATH=$H/inject_parity/probe \
VOXTRAL_INJECT_SOURCES=$H/runs/traces-cuda VOXTRAL_INJECT_TRACE_DIR=$H/runs/inject-cuda \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config $H/trace_parity/reference_deploy.yaml --host 127.0.0.1 --port 8091
```

```bash
python $H/inject_parity/send_requests.py --run cuda-inject-cuda-b1 --inject-run cuda-b1-inputs
```

On the Mac, after copying `runs/traces-cuda/`:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=$H/inject_parity/probe \
VOXTRAL_INJECT_SOURCES=$H/runs/traces-cuda VOXTRAL_INJECT_TRACE_DIR=$H/runs/inject-mps \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config vllm_metal/pytorch_backend/deploy/voxtral_tts_mps.yaml \
  --host 127.0.0.1 --port 8091
```

```bash
python $H/inject_parity/send_requests.py --run mps-inject-cuda-b1 --inject-run cuda-b1-inputs
python $H/inject_parity/send_requests.py --run mps-inject-cuda-b4 --inject-run cuda-b1-inputs --batch-size 4
```

The server log shows `voxtral_inject_probe: loaded run ...` at the first
request. The probe raises an error if the run is not in the sources, if a record
lacks `llm_hidden` or `noise`, or if a recorded value does not fit the server's
dtype exactly. A prompt the run does not have ends at once and grades as
missing.

### 3. Grade

```bash
python $H/inject_parity/grade.py $H/runs/traces-cuda $H/runs/inject-cuda $H/runs/inject-mps \
  --targets cuda-inject-cuda-b1 mps-inject-cuda-b1 mps-inject-cuda-b4
```

The output is Markdown. The exit status is 1 on any DIFF or missing trace.

### Reading the results

- **The CUDA control** should be all EXACT. Otherwise the replay, or CUDA's
  determinism, is broken, and the MPS rows mean nothing.
- **EXACT** for an MPS target: same frame count, and the same semantic token
  and acoustic codes on every frame. **Identical frames** is the share of
  frames with the same codes.
- **Top-8 logits bit-identical** and **Max |Δ logit|** show whether the
  semantic head's matmul matches bit for bit. A different semantic token means
  a near-tie flipped. The details list the logit gaps.
- **Acoustic codes**: differences here come from the flow-matching decoder
  alone, since its inputs were identical. Off by 1 means a value fell near a
  rounding boundary.
- **The target's own LLM hidden state** compares the target server's backbone
  output with the injected one. Only frames whose earlier frames all matched
  count, because there both LLMs saw the same token history. This is the
  backbone difference that trace_parity's divergences start from.
- **Unmatched frames**: the target ended early. Past the end of the recording,
  the probe ends the request and records nothing.

## Streaming parity and benchmark

Neither script needs the probe. Start the MPS server as in step 2 of trace
parity, but without `PYTHONPATH` and `VOXTRAL_TRACE_DIR`.

### Streaming parity: streamed vs non-streamed audio

`fetch` sends each of 11 sentences three ways with the same `seed`: a plain WAV
response (the reference), a raw PCM stream (`stream_format: audio`), and SSE
`speech.audio.delta` events. An explicit seed makes each request run alone and
byte-reproducible, so all three should be IDENTICAL. It saves every WAV and
exits 1 on any difference.

```bash
python $H/streaming_parity.py fetch --out-dir $H/runs/streaming-chunked
```

`compare` checks the `full_*.wav` files of two `fetch` runs against each other,
for example the normal chunked decoding profile against one that decodes the
whole utterance at once (restart the server between the two runs). It prints the
chunk boundary times to check differences against and always exits 0.

```bash
python $H/streaming_parity.py fetch --out-dir $H/runs/streaming-oneshot
python $H/streaming_parity.py compare $H/runs/streaming-chunked $H/runs/streaming-oneshot
```

Defaults: `--voice hi_female --seed 42`. Needs `httpx` and `numpy`.

### Benchmark

`bench.py` sends `rounds × voices` streaming requests the way
`vllm bench serve --omni --backend openai-audio-speech` does, and reports the
same metrics with the same formulas: TTFP, end-to-end latency, audio duration,
RTF (below 1 is faster than real time), the worst playback underrun, and the
share of requests whose underrun stays within `--underrun-threshold-s` (0.1 s).
Each voice reads the same sentence in its own language, so per-voice numbers
are comparable. Needs only `aiohttp` (installed with vllm).

```bash
python $H/bench.py --concurrency 4 --rounds 2 --result-json $H/runs/bench-c4.json
```

`--voices a,b` limits the voices (default: all from `/v1/audio/voices`);
`--save-dir DIR` keeps the WAVs.
