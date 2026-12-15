# Voxtral-TTS on vllm-metal MPS: parity and benchmark harness

This repo aims to run parity tests and performance evaluations specifically for running Voxtral TTS locally (NVIDIA-based GPUs and Apple Silicons).
The code is mostly prepared by Claude Code. While it works, it still benefits from further cleaning.

## Dataset

There are 110 prompts in total (located in `files/bench_input.txt`) which consists of the following languages:
English (n=30), French (n=10), Spanish (n=10), German (n=10), Italian (n=10), Portuguese (n=10), Dutch (n=10), Arabic (n=10), Hindi (n=10).

The English prompts were taken from [vllm-omni](https://github.com/vllm-project/vllm-omni/blob/main/benchmarks/build_dataset/seed_tts_smoke/en/meta.lst) and the rest were
randomly sampled from [TTS Multilingual Test Set by MiniMax](https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set).

---

```
trace_parity/         CUDA reference vs MPS, frame by frame (semantic tokens, acoustic codes)
inject_parity/        same, but every frame replays the reference's recorded LLM hidden state and noise
codec_parity/         CUDA vs MPS audio tokenizer: the same recorded codes decoded to WAVs, sample by sample
streaming_parity.py   streamed vs non-streamed audio, byte for byte
bench.py              streaming latency and real-time-factor benchmark
runs/                 run outputs, ignored by git: traces, WAVs, benchmark JSON
```

Below, `H` is this directory. Every server listens on `127.0.0.1:8091`.

## Trace parity: CUDA reference vs MPS

| File in `trace_parity/` | Purpose |
|---|---|
| `probe/` | vLLM general plugin. Found through `PYTHONPATH`; active only when `VOXTRAL_TRACE_DIR` is set. Seeds acoustic noise on CPU and writes one JSON line per request per frame. |
| `prompts.json` | The 110 prompts of `files/bench_input.txt` (EN, FR, ES, DE, IT, PT, NL, AR, HI), ids kept, each read by a preset voice of its language and with its own `tts_local_seed`. Every one of the 20 voices reads 5 prompts, the English ones 6; `ar_male`, Arabic's only voice, reads all 10 Arabic prompts. |
| `reference_deploy.yaml` | Upstream CUDA profile with stage-0 `enforce_eager: true` |
| `send_requests.py` | Sends tagged requests, N at a time. `--record-inputs` also records each frame's `llm_hidden` and `noise` for inject_parity; it is off by default because they make the traces far larger. |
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
- **Frames after end-of-audio** are not graded. The CUDA reference, which runs
  stage 0 with `async_scheduling: true`, records one more frame after the
  end-of-audio frame; MPS stops on it. inject_parity's grader drops them too.

PR line, filled in from the summary:

> Fresh CUDA/MPS semantic trace parity for 20 preset voices (110 prompts; EN, FR,
> ES, DE, IT, PT, NL, AR, HI) at B=1/4/8: X EXACT, Y TOP_K_MATCH, 0 FAIL.
> Acoustic codes on matched frames: A% equal, B% off by one level, none further.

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

Traces hold `llm_hidden` and `noise` only for runs sent with `--record-inputs`.
Record one on the NVIDIA machine (step 1 of trace parity, new run name):

```bash
python $H/trace_parity/send_requests.py --run cuda-b1-inputs --batch-size 1 --record-inputs
```

It also grades like any trace_parity run.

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
  backbone difference that trace_parity's divergences start from. Max |Δ| is
  the single worst element; relative L2 and cosine similarity cover the whole
  vector, so they tell one element off by a rounding step from a whole vector
  that is off. Records from before the probe wrote them show —.
- **Unmatched frames**: the target ended early. Past the end of the recording,
  the probe ends the request and records nothing.

## Codec parity: same codes decoded on CUDA and MPS (codec_parity)

Stage 1, the audio tokenizer, turns stage 0's codes into the waveform. The
codec probe makes stage 0 emit, frame by frame, the codes recorded for the same
prompt in an earlier run. Stage 1 then decodes identical codes on both machines,
through the same chunked streaming path as any request, and the WAVs are
compared sample by sample. Every trace record holds its frame's codes, so any
trace_parity or inject_parity run can be decoded; no extra recording is needed.

| File in `codec_parity/` | Purpose |
|---|---|
| `probe/` | vLLM general plugin. Active only when `VOXTRAL_CODES_SOURCES` (`:`-separated directories of trace files) is set. Replaces stage 0's output frames for tagged requests; untagged requests are left alone. With `VOXTRAL_CODEC_DTYPE=float32`, stage 1 decodes in float32 (see [Decoding in float32](#decoding-in-float32)). |
| `send_requests.py` | Sends `trace_parity/prompts.json`, tagged with `--codes-run`, the run to decode, and saves `<run>-<prompt id>.wav` to `--audio-dir` |
| `compare.py` | Compares each target run's WAVs with a reference run's. Needs `numpy`. |

Put only one probe directory on `PYTHONPATH`. Both deploy profiles decode in
the same chunks (`codec_chunk_frames: 25`, `codec_chunk_frames_at_begin: 5`,
`codec_left_context_frames: 25`); keep them equal, or chunking alone changes
the audio.

### 1. Decode on both machines

On the NVIDIA machine, decode a run's codes twice; the second run is the
determinism control:

```bash
PYTHONPATH=$H/codec_parity/probe VOXTRAL_CODES_SOURCES=$H/runs/traces-cuda \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config $H/trace_parity/reference_deploy.yaml --host 127.0.0.1 --port 8091
```

```bash
python $H/codec_parity/send_requests.py --run cuda-codes-cuda-b1 --codes-run cuda-b1-inputs \
  --audio-dir $H/runs/codec-cuda
python $H/codec_parity/send_requests.py --run cuda-codes-cuda-b1-repeat --codes-run cuda-b1-inputs \
  --audio-dir $H/runs/codec-cuda
```

On the Mac, with `runs/traces-cuda/` copied over:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=$H/codec_parity/probe \
VOXTRAL_CODES_SOURCES=$H/runs/traces-cuda \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config vllm_metal/pytorch_backend/deploy/voxtral_tts_mps.yaml \
  --host 127.0.0.1 --port 8091
```

```bash
python $H/codec_parity/send_requests.py --run mps-codes-cuda-b1 --codes-run cuda-b1-inputs \
  --audio-dir $H/runs/codec-mps
python $H/codec_parity/send_requests.py --run mps-codes-cuda-b4 --codes-run cuda-b1-inputs \
  --audio-dir $H/runs/codec-mps --batch-size 4
```

The server log shows `voxtral_codes_probe: loaded run ...` at the first request.
The probe raises an error if the run is not in the sources or was traced more
than once under that name. A request past the end of its recording, or for a
prompt the run does not have, is ended on that step.

### 2. Compare

```bash
python $H/codec_parity/compare.py $H/runs/codec-cuda \
  --reference cuda-codes-cuda-b1 --targets cuda-codes-cuda-b1-repeat
python $H/codec_parity/compare.py $H/runs/codec-cuda $H/runs/codec-mps \
  --reference cuda-codes-cuda-b1 --targets mps-codes-cuda-b1 mps-codes-cuda-b4
```

The output is Markdown. The exit status is 1 on any DIFF or missing WAV.

### Reading the results

- **The CUDA repeat** should be all IDENTICAL. Otherwise CUDA's decoding is
  not deterministic, and exact equality cannot be asked of MPS. If the recorded
  run's audio was saved with trace_parity's `--audio-dir`, use that run as the
  reference too. It was decoded from the same codes, so a CUDA replay that
  differs from it means the replay itself is wrong.
- **IDENTICAL**: same sample rate, same length, same 16-bit samples.
  Otherwise **Differing samples**, **Max |Δ|** (in 16-bit steps) and the
  lowest SNR say how far apart the two decodes are. WAVs are 16-bit, so float
  differences under half a step do not show.
- **Largest differences near** lists the 10 ms blocks with the largest
  differences. With 80 ms frames, chunk boundaries fall at 0.4, 0.8, 1.2, 1.6
  and 2.0 s, then every 2.0 s. Differences that cluster there point at how
  chunks and their left context are decoded.
- **Length mismatches** should not happen with identical codes; any is a bug.
- **B=4** lets stage 1 batch chunks from several requests; compare it with B=1
  to see whether batching changes the audio.

### Decoding in float32

Serving decodes in bfloat16. To decode the same codes in float32, add
`VOXTRAL_CODEC_DTYPE=float32` to the server's environment, next to
`VOXTRAL_CODES_SOURCES`. Only stage 1's audio tokenizer changes; stage 0 keeps
its dtype, and its codes are replaced by the recording anyway. A deploy-config
`dtype` cannot do this: it applies to every stage, and the vllm-metal MPS
worker rejects models that are not float16 or bfloat16.

The probe moves the tokenizer to float32 before its weights load, so they keep
the checkpoint's precision. It also:

- turns off flash_attn, which has no float32 kernels. Attention takes the
  tokenizer's SDPA path instead, the one MPS always takes, so both machines run
  the same attention code.
- on CUDA, turns off TF32, so cuDNN convolutions are not rounded to TF32.

The stage-1 worker logs `voxtral_codes_probe: audio tokenizer decodes in
float32 with SDPA` once at startup. Restart the server to switch between
bfloat16 and float32, and end float32 run names with `-fp32`.

On the NVIDIA machine:

```bash
VOXTRAL_CODEC_DTYPE=float32 PYTHONPATH=$H/codec_parity/probe VOXTRAL_CODES_SOURCES=$H/runs/traces-cuda \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config $H/trace_parity/reference_deploy.yaml --host 127.0.0.1 --port 8091
```

```bash
python $H/codec_parity/send_requests.py --run cuda-codes-cuda-b1-fp32 --codes-run cuda-b1-inputs \
  --audio-dir $H/runs/codec-cuda
python $H/codec_parity/send_requests.py --run cuda-codes-cuda-b1-fp32-repeat --codes-run cuda-b1-inputs \
  --audio-dir $H/runs/codec-cuda
```

On the Mac:

```bash
VOXTRAL_CODEC_DTYPE=float32 VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 \
PYTHONPATH=$H/codec_parity/probe VOXTRAL_CODES_SOURCES=$H/runs/traces-cuda \
vllm-omni serve mistralai/Voxtral-4B-TTS-2603 --omni \
  --deploy-config vllm_metal/pytorch_backend/deploy/voxtral_tts_mps.yaml \
  --host 127.0.0.1 --port 8091
```

```bash
python $H/codec_parity/send_requests.py --run mps-codes-cuda-b1-fp32 --codes-run cuda-b1-inputs \
  --audio-dir $H/runs/codec-mps
python $H/codec_parity/send_requests.py --run mps-codes-cuda-b4-fp32 --codes-run cuda-b1-inputs \
  --audio-dir $H/runs/codec-mps --batch-size 4
```

Compare. Check the CUDA repeat first, as for bfloat16:

```bash
python $H/codec_parity/compare.py $H/runs/codec-cuda \
  --reference cuda-codes-cuda-b1-fp32 --targets cuda-codes-cuda-b1-fp32-repeat
```

MPS against CUDA, both in float32:

```bash
python $H/codec_parity/compare.py $H/runs/codec-cuda $H/runs/codec-mps \
  --reference cuda-codes-cuda-b1-fp32 --targets mps-codes-cuda-b1-fp32 mps-codes-cuda-b4-fp32
```

How far each machine's bfloat16 serving is from that float32 reference. Every
row is DIFF and the exit status is 1; read the SNR:

```bash
python $H/codec_parity/compare.py $H/runs/codec-cuda $H/runs/codec-mps \
  --reference cuda-codes-cuda-b1-fp32 --targets cuda-codes-cuda-b1 mps-codes-cuda-b1
```

- **Float32 against float32**: float32 differences are far smaller than one
  16-bit step, so expect IDENTICAL, or a few samples off by 1 with a high SNR.
  More than that means the two machines compute something differently, such as
  the attention mask or a convolution.
- **Bfloat16 against the float32 reference**: if MPS's SNR is close to CUDA's,
  MPS bfloat16 decoding loses no more than CUDA's does. CUDA's bfloat16 row
  also includes the switch from flash_attn to SDPA.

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

`bench.py` sends `rounds × prompts` streaming requests the way
`vllm bench serve --omni --backend openai-audio-speech` does, and reports the
same metrics with the same formulas: TTFP, end-to-end latency, audio duration,
RTF (below 1 is faster than real time), the worst playback underrun, and the
share of requests whose underrun stays within `--underrun-threshold-s` (0.1 s).
Needs only `aiohttp` (installed with vllm).

The prompts are in `files/bench_input.txt`, one per line as
`<lang><id>|||<text>`: 30 English, plus 10 each in French, Spanish, German,
Italian, Portuguese, Dutch, Arabic and Hindi. Each prompt is read by a voice of
its language. The English voices are the ones without a language prefix
(`casual_female`, `neutral_male`, ...).

With all the server's voices, each language's prompts are split equally by
gender and, in English, by style, spread through the file. Arabic has only
`ar_male`, and cheerful has no male voice, so the 30 English prompts go 15
female / 15 male and 10 per style as follows:

| | casual | cheerful | neutral |
|---|---|---|---|
| female | 3 | 10 | 2 |
| male | 7 | | 8 |

The script prints this split per language when it starts.

The report gives the metrics over all requests, then the same table for each
language, then per-voice means. Throughput is reported only overall, because
all languages share the server and the wall clock.

When the server runs on the same Mac, the report also gives its memory: the
phys footprint (Activity Monitor's Memory column) of the process listening on
the port and of all its child processes, such as vllm-omni's stage workers.
The footprint counts Metal buffers, which RSS misses. The report gives the
footprint at four points:

| | When |
|---|---|
| Idle | after warmup: model loaded, KV cache reserved, nothing in flight |
| Peak | the kernel's own maximum during the timed requests, per process, summed; not a sample |
| After | right after the timed requests; above idle means memory kept, e.g. an allocator cache |
| Peak since start | since the server started, model loading included |

It also gives the system's swap in use before and after: if it grew, the
machine ran short of memory and the latencies may suffer. If the port lookup
finds the wrong process, `--server-pid` names the server's root process. The
JSON has these under `memory`, with each process's numbers.

```bash
python $H/bench.py --concurrency 4 --rounds 2 --result-json $H/runs/bench-c4.json --save-dir $H/runs/vllm-c4
```

`--engine` names the server you started: `vllm-metal` (default, port 8091),
`mlx-audio` (`python -m mlx_audio.server`, port 8000) or `sglang`
(`sgl-omni serve` or the native `voxtral_tts_server`, port 8000). The request is
the same for all three. Each engine runs with its own defaults: sampling, chunk
sizes. mlx-audio also needs `--model`, the checkpoint it loads. Only vllm-metal
lists Voxtral's voices, so for the others the script uses the 20 presets in the
same order, and every engine reads each prompt with the same voice. Compare
engines at `--concurrency 1`: mlx-audio and sglang's native server run one
request at a time.

```bash
# First run the servers:
# mlx-audio
mlx_audio.server --port 8000

# sglang-omni
~/omni-runtime/bin/voxtral_tts_server --model-path voxtral-4b-tts-mlx-4bit \
  --model-name mistralai/Voxtral-4B-TTS-2603 --port 8000

python $H/bench.py --engine mlx-audio --model mistralai/Voxtral-4B-TTS-2603 \
  --result-json $H/runs/bench-final-mlx-audio-c1.json --warmup 3 --save-dir runs/wav-final-mlx-audio
python $H/bench.py --engine sglang --result-json $H/runs/bench-final-sglang-c1.json --warmup 3 \
  --save-dir runs/wav-final-sglang
  
```

`--input FILE` reads other prompts. `--voices a,b` limits the voices (default:
all from vllm-metal's `/v1/audio/voices`, or Voxtral's 20 presets for the other
engines): the listed voices of a language then take its
prompts in turn, without balancing, and prompts in languages with no voice left
are skipped. `--save-dir DIR` keeps the WAVs, named `<n>_<prompt id>_<voice>.wav`.
The JSON has the same numbers under `metrics`, `per_language` and `per_voice`.
