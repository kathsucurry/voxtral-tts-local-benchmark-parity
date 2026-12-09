"""Check that Voxtral's streamed audio matches its non-streamed audio.

fetch: send each sentence three ways with the same seed, save WAVs, compare.
  full  stream=false, response_format=wav                      (reference)
  raw   stream=true, stream_format=audio, response_format=pcm  (raw byte stream)
  sse   stream=true, response_format=pcm                       (speech.audio.delta events)
  An explicit seed makes a request run alone and byte-reproducible, so all
  three should be IDENTICAL.

compare: compare full_*.wav between two fetch runs, e.g. the normal chunked
  profile against a profile that decodes the whole utterance at once.

  python streaming_parity.py fetch --url http://127.0.0.1:8091 --out-dir chunked
  python streaming_parity.py compare chunked oneshot

Example command:
    source .venv-vllm-metal/bin/activate
    python streaming_parity.py fetch --out-dir out_dir
"""

import argparse
import base64
import io
import json
import math
import wave
from pathlib import Path

import httpx
import numpy as np

TEXTS = [
    "Hello, have a wonderful day.",
    "The birch canoe slid on the smooth planks. Glue the sheet to the dark blue background.",
    "It's easy to tell the depth of a well. These days a chicken leg is a rare dish. "
    "Rice is often served in round bowls, and the juice of lemons makes fine punch.",
    "The total came to $1,402.50, which is roughly €1,310 or 15% more than the 2024 estimate of $1.2k.",
    "Please arrive on 04/05/2026 at 08:05 AM, or no later than 14:30 UTC.",
    "Mix 500ml of water at 212°F (100°C) with 2.5g of salt.",
    "Call 1-800-555-0199 ext. 402 and reference ticket #A9-004B.",
    "I will read the book you read yesterday, then wind the clock before the wind picks up.",
    "Wait... you actually bought it? No way! Why didn't you tell me earlier?",
    "Dr. St. Clair lives at 420 N.W. 5th Ave., Apt. 3B, St. Louis, MO.",
    "The sixth sick sheik's sixth sheep's sick, and three free throws thrilled the throngs.",
]


def load_wav(data):
    """Read a 16-bit WAV and return (sample_rate, int16 samples).

    `data` is a path or a file-like object, such as an HTTP body in BytesIO.
    """
    with wave.open(data) as reader:
        if reader.getsampwidth() != 2 or reader.getnchannels() != 1:
            raise ValueError(
                f"expected mono 16-bit WAV, got {reader.getnchannels()} channel(s), "
                f"{8 * reader.getsampwidth()}-bit"
            )
        rate = reader.getframerate()
        samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")
    return rate, samples


def save_wav(path, rate, samples):
    """Write int16 samples to `path` as a mono 16-bit WAV so it can be played."""
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(samples.tobytes())


def fetch_full(client, url, body):
    """Request the whole utterance as one non-streamed WAV response.

    This is the reference that the streamed variants are compared against.
    Returns (sample_rate, int16 samples).
    """
    response = client.post(f"{url}/v1/audio/speech", json=body | {"response_format": "wav"})
    response.raise_for_status()
    return load_wav(io.BytesIO(response.content))


def fetch_raw(client, url, body):
    """Request raw PCM streaming (stream_format="audio") and join the bytes.

    Raw PCM has no header, so the sample rate comes from the
    X-Audio-Sample-Rate response header. Bytes are joined before decoding
    because a network read can split a 2-byte sample.
    Returns (sample_rate, int16 samples).
    """
    request = body | {"stream": True, "stream_format": "audio", "response_format": "pcm"}
    with client.stream("POST", f"{url}/v1/audio/speech", json=request) as response:
        response.raise_for_status()
        rate = int(response.headers.get("x-audio-sample-rate", 24000))
        data = b"".join(response.iter_bytes())
    return rate, np.frombuffer(data, dtype="<i2")


def fetch_sse(client, url, body):
    """Request SSE streaming and rebuild the audio from speech.audio.delta events.

    Raises if any other event type arrives (for example an error event) or if
    the stream ends without speech.audio.done.
    Returns (sample_rate, int16 samples).
    """
    request = body | {"stream": True, "response_format": "pcm"}
    audio, rate, done = bytearray(), 24000, False
    with client.stream("POST", f"{url}/v1/audio/speech", json=request) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "speech.audio.delta":
                audio += base64.b64decode(event["audio"])
                rate = event.get("sample_rate", rate)
            elif event["type"] == "speech.audio.done":
                done = True
            else:
                raise RuntimeError(f"unexpected event: {event}")
    if not done:
        raise RuntimeError("stream ended without speech.audio.done")
    return rate, np.frombuffer(bytes(audio), dtype="<i2")


def describe(ref, test, rate):
    """Summarize how `test` differs from `ref` (int16 samples at `rate` Hz).

    Returns "IDENTICAL" for byte-equal audio. Otherwise returns
    "DIFFERENT: ..." with the length difference, the largest sample
    difference, the SNR, and the times of the five largest 10 ms differences,
    which show whether differences cluster at chunk boundaries.
    """
    if len(ref) == len(test) and np.array_equal(ref, test):
        return "IDENTICAL"
    n = min(len(ref), len(test))
    a, b = ref[:n].astype(np.float64), test[:n].astype(np.float64)
    diff = np.abs(a - b)
    parts = []
    if len(ref) != len(test):
        parts.append(f"length differs by {(len(test) - len(ref)) / rate * 1000:+.0f} ms")
    if diff.any():
        snr = 10 * math.log10(max(np.sum(a**2), 1.0) / np.sum(diff**2))
        block = rate // 100  # 10 ms
        block_max = diff[: n // block * block].reshape(-1, block).max(axis=1)
        worst = sorted(int(i) for i in np.argsort(block_max)[-5:] if block_max[i] > 0)
        parts.append(
            f"max |diff| {int(diff.max())}/32767, SNR {snr:.1f} dB, "
            f"first diff at {np.argmax(diff > 0) / rate:.2f} s, "
            f"largest diffs near {', '.join(f'{i / 100:.2f}' for i in worst)} s"
        )
    return "DIFFERENT: " + "; ".join(parts)


def fetch(args):
    """Run the `fetch` subcommand: compare raw and SSE streams with the full response.

    Sends each entry in TEXTS three ways with the same seed and saves
    full_<i>.wav, raw_<i>.wav and sse_<i>.wav to args.out_dir. Prints one
    verdict per stream and exits with status 1 if any stream differs.
    """
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    with httpx.Client(timeout=600, trust_env=False) as client:
        for index, text in enumerate(TEXTS):
            body = {"input": text, "voice": args.voice, "language": "English", "seed": args.seed}
            rate, full = fetch_full(client, args.url, body)
            save_wav(args.out_dir / f"full_{index}.wav", rate, full)
            print(f"[{index}] full: {len(full) / rate:.2f} s of audio")
            for name, fetch_one in (("raw", fetch_raw), ("sse", fetch_sse)):
                stream_rate, audio = fetch_one(client, args.url, body)
                save_wav(args.out_dir / f"{name}_{index}.wav", stream_rate, audio)
                if stream_rate != rate:
                    verdict = f"DIFFERENT: sample rate {stream_rate} vs {rate}"
                else:
                    verdict = describe(full, audio, rate)
                failed |= verdict != "IDENTICAL"
                print(f"[{index}] {name} vs full: {verdict}")
    print(f"\nWAV files: {args.out_dir.resolve()}")
    raise SystemExit(1 if failed else 0)


def compare(args):
    """Run the `compare` subcommand: compare full_*.wav across two `fetch` folders.

    Used for chunked vs. one-shot codec decoding. Prints one verdict per file
    and the chunk boundary times to check differences against. Unlike `fetch`,
    it does not set a failing exit status.
    """
    for ref_path in sorted(args.reference.glob("full_*.wav")):
        rate, ref = load_wav(str(ref_path))
        test_rate, test = load_wav(str(args.test / ref_path.name))
        if test_rate != rate:
            print(f"{ref_path.name}: DIFFERENT: sample rate {test_rate} vs {rate}")
            continue
        print(f"{ref_path.name}: {describe(ref, test, rate)}")
    print(
        "\nWith the codec's default 80 ms frames, the MPS profile's chunk boundaries "
        "fall at 0.4, 0.8, 1.2, 1.6, 2.0 s, then every 2.0 s."
    )


def main():
    """Parse the `fetch` or `compare` subcommand and its options, then run it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    fetch_parser = commands.add_parser("fetch")
    fetch_parser.add_argument("--url", default="http://127.0.0.1:8091")
    fetch_parser.add_argument("--voice", default="hi_female")
    fetch_parser.add_argument("--seed", type=int, default=42)
    fetch_parser.add_argument("--out-dir", type=Path, required=True)
    fetch_parser.set_defaults(run=fetch)
    
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("reference", type=Path)
    compare_parser.add_argument("test", type=Path)
    compare_parser.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
