#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Send the parity prompts to a Voxtral-TTS server running the codec probe, and save the WAVs.

Each request asks the probe to make stage 0 emit the codes recorded for the same
prompt in --codes-run, so stage 1 decodes exactly those codes. Each WAV is saved
as <audio-dir>/<run>-<prompt id>.wav, the naming trace_parity's --audio-dir uses.
With --batch-size N, each group of N prompts is sent concurrently and the next
group starts after all N finish.
"""

import argparse
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_PROMPTS = Path(__file__).resolve().parent.parent / "trace_parity" / "prompts.json"


def speak(base_url: str, prompt: dict, codes_run: str, max_new_tokens: int, timeout: float) -> bytes:
    """Send one tagged speech request and return the WAV bytes."""
    body = {
        "input": prompt["text"],
        "voice": prompt["voice"],
        "response_format": "wav",
        "max_new_tokens": max_new_tokens,
        "extra_params": {
            "parity_prompt_id": prompt["id"],
            "parity_codes_run": codes_run,
        },
    }
    request = urllib.request.Request(
        f"{base_url}/v1/audio/speech",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise SystemExit(f"{prompt['id']}: HTTP {error.code}: {error.read().decode()}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Run name for the WAV files, e.g. mps-codes-cuda-b1")
    parser.add_argument("--codes-run", required=True, help="Recorded run whose codes to decode, e.g. cuda-b1")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Where to save the WAVs")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--base-url", default="http://127.0.0.1:8091")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--limit", type=int, help="Send only the first N prompts (smoke tests)")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    prompts = json.loads(args.prompts.read_text())[: args.limit]
    args.audio_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(args.batch_size) as pool:
        for start in range(0, len(prompts), args.batch_size):
            group = prompts[start : start + args.batch_size]
            audio = pool.map(
                lambda prompt: speak(args.base_url, prompt, args.codes_run, args.max_new_tokens, args.timeout),
                group,
            )
            for prompt, wav in zip(group, audio, strict=True):
                path = args.audio_dir / f"{args.run}-{prompt['id']}.wav"
                path.write_bytes(wav)
                print(f"{args.run} {prompt['id']}: {len(wav)} bytes -> {path}", flush=True)


if __name__ == "__main__":
    main()
