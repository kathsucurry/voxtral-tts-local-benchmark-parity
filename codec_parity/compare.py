#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare Voxtral-TTS WAVs decoded from the same codes against a reference run.

WAVs are found as <run>-<prompt id>.wav in the given directories, the naming of
codec_parity/send_requests.py and trace_parity's --audio-dir. A prompt is
IDENTICAL when both WAVs have the same sample rate, the same length and the same
16-bit samples; otherwise it is DIFF, reported with the number of differing
samples, the largest sample difference, the SNR and where the largest
differences are.

Exits with status 1 on any DIFF or missing WAV.
"""

import argparse
import json
import math
import sys
import wave
from pathlib import Path

import numpy as np

WORST_BLOCKS = 5


def load_wav(path: Path) -> tuple[int, np.ndarray]:
    """Read a mono 16-bit WAV and return ``(sample_rate, int16 samples)``.

    Exits with an error for any other channel count or sample width.
    """
    with wave.open(str(path)) as reader:
        if reader.getsampwidth() != 2 or reader.getnchannels() != 1:
            raise SystemExit(
                f"{path}: expected mono 16-bit WAV, got {reader.getnchannels()} channel(s), "
                f"{8 * reader.getsampwidth()}-bit"
            )
        rate = reader.getframerate()
        samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")
    return rate, samples


def find(directories: list[Path], run: str, prompt_id: str) -> Path | None:
    """Return the path of ``<run>-<prompt_id>.wav`` in ``directories``, or None.

    Exits with an error if more than one directory has the file.
    """
    paths = [directory / f"{run}-{prompt_id}.wav" for directory in directories]
    paths = [path for path in paths if path.exists()]
    if len(paths) > 1:
        raise SystemExit(f"{run}-{prompt_id}.wav is in more than one directory: {', '.join(map(str, paths))}")
    return paths[0] if paths else None


def compare(ref_path: Path, got_path: Path) -> dict:
    """Compare a target WAV with its reference WAV, sample by sample.

    Returns a dict with ``status`` (IDENTICAL or DIFF), ``rate``, both lengths
    in samples, and, over the samples both WAVs have: ``compared``,
    ``identical`` (equal samples), ``max_diff`` (in 16-bit steps), ``snr``
    (reference power over difference power, in dB; inf with no difference),
    ``first_diff`` (seconds, or None) and ``worst`` (start times in seconds of
    the 10 ms blocks with the largest differences). A sample rate mismatch
    gives a DIFF with ``reason`` set and nothing compared.
    """
    rate, ref = load_wav(ref_path)
    got_rate, got = load_wav(got_path)
    result = {"rate": rate, "ref_len": len(ref), "got_len": len(got), "reason": None}
    if got_rate != rate:
        return result | {"status": "DIFF", "reason": f"sample rate {got_rate} vs {rate}", "compared": 0,
                         "identical": 0, "max_diff": 0, "snr": math.inf, "first_diff": None, "worst": []}
    n = min(len(ref), len(got))
    a, b = ref[:n].astype(np.float64), got[:n].astype(np.float64)
    diff = np.abs(a - b)
    noise_power = float(np.sum(diff**2))
    snr = math.inf if noise_power == 0 else 10 * math.log10(max(float(np.sum(a**2)), 1.0) / noise_power)
    block = max(rate // 100, 1)  # 10 ms
    block_max = diff[: n // block * block].reshape(-1, block).max(axis=1) if n >= block else np.zeros(0)
    worst = sorted(int(i) for i in np.argsort(block_max)[-WORST_BLOCKS:] if block_max[i] > 0)
    identical = int(np.sum(diff == 0))
    return result | {
        "status": "IDENTICAL" if len(ref) == len(got) and identical == n else "DIFF",
        "compared": n,
        "identical": identical,
        "max_diff": int(diff.max()) if n else 0,
        "snr": snr,
        "first_diff": float(np.argmax(diff > 0)) / rate if diff.any() else None,
        "worst": [i * block / rate for i in worst],
    }


def describe(target: str, prompt_id: str, result: dict) -> str:
    """Describe a DIFF result as indented text for the report."""
    rate = result["rate"]
    lines = [
        f"DIFF {target} {prompt_id}: {result['ref_len'] / rate:.2f} s reference / "
        f"{result['got_len'] / rate:.2f} s target"
    ]
    if result["reason"]:
        lines.append(f"  {result['reason']}")
        return "\n".join(lines)
    if result["ref_len"] != result["got_len"]:
        lines.append(f"  Length differs by {(result['got_len'] - result['ref_len']) / rate * 1000:+.0f} ms")
    if result["first_diff"] is not None:
        lines.append(
            f"  {differing(result['compared'] - result['identical'], result['compared'])} samples differ, "
            f"max |diff| {result['max_diff']}/32767, SNR {result['snr']:.1f} dB"
        )
        lines.append(
            f"  First difference at {result['first_diff']:.3f} s; largest differences near "
            + ", ".join(f"{t:.2f}" for t in result["worst"])
            + " s"
        )
    return "\n".join(lines)


def differing(count: int, whole: int) -> str:
    """Format a count of differing samples with its share of ``whole``, e.g. "3 (0.0021%)".

    A count rather than a rounded share alone, so a few flipped samples never
    read as 0%.
    """
    return f"{count} ({100 * count / whole:.4f}%)" if whole else "—"


def main() -> None:
    """Compare each target run's WAVs with the reference run's and print a Markdown report.

    The report has one table row per target, a one-line summary, and details of
    every non-IDENTICAL prompt. Exits with status 1 on any DIFF or missing WAV.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio_dirs", nargs="+", type=Path, help="Directories holding <run>-<prompt id>.wav")
    parser.add_argument("--reference", required=True, help="Reference run name, e.g. cuda-codes-cuda-b1")
    parser.add_argument("--targets", nargs="+", required=True, help="Target run names, e.g. mps-codes-cuda-b1")
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "trace_parity" / "prompts.json",
    )
    parser.add_argument("--limit", type=int, help="Compare only the first N prompts (smoke tests)")
    args = parser.parse_args()

    prompts = json.loads(args.prompts.read_text())[: args.limit]
    totals = {"IDENTICAL": 0, "DIFF": 0, "MISSING": 0}
    rows, details = [], []
    for target in args.targets:
        counts = {"IDENTICAL": 0, "DIFF": 0, "MISSING": 0}
        compared = identical = max_diff = length_mismatches = 0
        seconds = 0.0
        lowest_snr = math.inf
        for prompt in prompts:
            ref_path = find(args.audio_dirs, args.reference, prompt["id"])
            got_path = find(args.audio_dirs, target, prompt["id"])
            if ref_path is None or got_path is None:
                counts["MISSING"] += 1
                missing = f"{args.reference if ref_path is None else target}-{prompt['id']}.wav"
                details.append(f"MISSING {target} {prompt['id']}: no {missing}")
                continue
            result = compare(ref_path, got_path)
            counts[result["status"]] += 1
            compared += result["compared"]
            identical += result["identical"]
            seconds += result["compared"] / result["rate"]
            max_diff = max(max_diff, result["max_diff"])
            lowest_snr = min(lowest_snr, result["snr"])
            length_mismatches += result["ref_len"] != result["got_len"]
            if result["status"] != "IDENTICAL":
                details.append(describe(target, prompt["id"], result))
        for status, n in counts.items():
            totals[status] += n
        rows.append(
            f"| {target} | {counts['IDENTICAL']} | {counts['DIFF']} | {counts['MISSING']} | {seconds:.1f} s "
            f"| {differing(compared - identical, compared)} | {max_diff} | "
            f"{'—' if math.isinf(lowest_snr) else f'{lowest_snr:.1f} dB'} | {length_mismatches} |"
        )

    print(f"### Voxtral-TTS codec parity vs `{args.reference}`\n")
    print(
        f"{len(prompts)} prompts. Both sides decoded the same codes; samples are 16-bit, "
        "so differences are in steps of 1/32767.\n"
    )
    print(
        "| Target | IDENTICAL | DIFF | Missing | Audio compared | Differing samples "
        "| Max \\|Δ\\| | Lowest SNR | Length mismatches |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print("\n".join(rows))
    print(
        f"\nCodec parity vs {args.reference} for {', '.join(args.targets)}: "
        f"{totals['IDENTICAL']} IDENTICAL, {totals['DIFF']} DIFF"
        + (f", {totals['MISSING']} missing." if totals["MISSING"] else ".")
    )
    if details:
        print("\n<details><summary>Non-IDENTICAL prompts</summary>\n\n```text")
        print("\n\n".join(details))
        print("```\n</details>")
    sys.exit(1 if totals["DIFF"] or totals["MISSING"] else 0)


if __name__ == "__main__":
    main()
