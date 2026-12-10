#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Send the parity prompts to a running Voxtral-TTS server, tagged for the trace probe.

With --batch-size N, each group of N prompts is sent concurrently and the next
group starts after all N finish.
"""

import argparse
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def speak(
    base_url: str, prompt: dict, run: str, record_inputs: bool, max_new_tokens: int, timeout: float
) -> bytes:
    body = {
        "input": prompt["text"],
        "voice": prompt["voice"],
        "response_format": "wav",
        "max_new_tokens": max_new_tokens,
        # Not "seed": that runs each request alone, so B>1 would not batch.
        "extra_params": {
            "tts_local_seed": prompt["seed"],
            "parity_run": run,
            "parity_prompt_id": prompt["id"],
        },
    }
    if record_inputs:
        body["extra_params"]["parity_record_inputs"] = True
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run name recorded in the traces, e.g. mps-b3")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--base-url", default="http://127.0.0.1:8091")
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.json"))
    parser.add_argument("--limit", type=int, help="Send only the first N prompts (smoke tests)")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--audio-dir", type=Path, help="Also save each WAV here for listening")
    parser.add_argument(
        "--record-inputs",
        action="store_true",
        help="Also record each frame's llm_hidden and noise, which inject_parity replays. "
        "Off by default: they make the traces far larger.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    prompts = json.loads(args.prompts.read_text())[: args.limit]
    if args.audio_dir:
        args.audio_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(args.batch_size) as pool:
        for start in range(0, len(prompts), args.batch_size):
            group = prompts[start : start + args.batch_size]
            audio = pool.map(
                lambda prompt: speak(
                    args.base_url, prompt, args.run, args.record_inputs, args.max_new_tokens, args.timeout
                ),
                group,
            )
            for prompt, wav in zip(group, audio, strict=True):
                print(f"{args.run} {prompt['id']}: {len(wav)} bytes", flush=True)
                if args.audio_dir:
                    (args.audio_dir / f"{args.run}-{prompt['id']}.wav").write_bytes(wav)


if __name__ == "__main__":
    main()
