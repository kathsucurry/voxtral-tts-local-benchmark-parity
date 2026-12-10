#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Grade Voxtral-TTS frame traces against a reference run.

Semantic tokens are graded like vllm-metal's tools/parity_utils.py: EXACT, or
mutual top-k membership at the first differing token (TOP_K_MATCH), else FAIL.
Acoustic codes are rounded continuous values, so they are reported as level
differences on the frames before the first semantic divergence, not graded.

Exits with status 1 on any FAIL or missing trace.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

RECORDED_TOP_K = 8


def load_traces(directories: list[Path]) -> dict:
    """Load trace records as one frame list per ``(run, prompt_id)``.

    Reads every ``trace-*.jsonl`` file in each directory, sorts each list by
    step and drops the frames after the first end-of-audio frame. Exits with an
    error if a directory has no trace files, if a ``(run, prompt_id)`` was
    traced by more than one request, or if its steps are not exactly 0, 1,
    2, ... with none missing or repeated.
    """
    records = defaultdict(list)
    for directory in directories:
        paths = sorted(directory.glob("trace-*.jsonl"))
        if not paths:
            raise SystemExit(f"No trace-*.jsonl files in {directory}")
        for path in paths:
            for line in path.read_text().splitlines():
                record = json.loads(line)
                records[record["run"], record["prompt_id"]].append(record)
    traces = {}
    for key, frames in records.items():
        if len({frame["req_id"] for frame in frames}) != 1:
            raise SystemExit(f"{key}: traced by more than one request; use a new run name for each run")
        frames.sort(key=lambda frame: frame["step"])
        if [frame["step"] for frame in frames] != list(range(len(frames))):
            raise SystemExit(f"{key}: missing or repeated steps")
        # The CUDA reference (async scheduling) records one frame after
        # end-of-audio; MPS stops on it. Grade up to end-of-audio only.
        end = next((index for index, frame in enumerate(frames) if frame["end"]), len(frames) - 1)
        traces[key] = frames[: end + 1]
    return traces


def compare(ref: list[dict], got: list[dict], top_k: int) -> dict:
    """Grade one prompt's target trace against its reference trace.

    Returns a dict with these keys:

    - ``status``: EXACT if the semantic tokens match on every frame;
      TOP_K_MATCH if, at the first differing frame, each side's token is in the
      other side's top ``top_k``; otherwise FAIL. A trace that ends before the
      other with no differing token is a FAIL.
    - ``mismatch``: index of the first differing frame, or None.
    - ``matched``: number of frames before the first difference.
    - ``reason``: why the trace failed when there was no token to compare,
      otherwise None.
    - ``acoustic``: Counter of absolute acoustic code differences over the
      matched frames, skipping end-of-audio frames.
    - ``first_acoustic_difference``: index of the first matched frame whose
      acoustic codes differ, or None.
    """
    ref_tokens =[frame["semantic"] for frame in ref]
    got_tokens = [frame["semantic"] for frame in got]
    mismatch = next(
        (i for i, (a, b) in enumerate(zip_longest(ref_tokens, got_tokens)) if a != b),
        None,
    )
    matched = len(ref) if mismatch is None else mismatch
    result = {"mismatch": mismatch, "matched": matched, "reason": None}
    if mismatch is None:
        result["status"] = "EXACT"
    elif mismatch >= min(len(ref), len(got)):
        result["status"] = "FAIL"
        result["reason"] = "one trace stopped without diverging (output cap or aborted request)"
    else:
        ref_top = ref[mismatch]["top_ids"][:top_k]
        got_top = got[mismatch]["top_ids"][:top_k]
        compatible = ref_tokens[mismatch] in got_top and got_tokens[mismatch] in ref_top
        result["status"] = "TOP_K_MATCH" if compatible else "FAIL"

    # Acoustic codes on frames both sides decoded from the same semantic token.
    deltas = Counter()
    first_acoustic = None
    for index, (r, g) in enumerate(zip(ref[:matched], got[:matched], strict=True)):
        if r["end"]:
            continue
        frame_deltas = [abs(a - b) for a, b in zip(r["acoustic"], g["acoustic"], strict=True)]
        deltas.update(frame_deltas)
        if first_acoustic is None and any(frame_deltas):
            first_acoustic = index
    result["acoustic"] = deltas
    result["first_acoustic_difference"] = first_acoustic
    return result


def describe(target: str, prompt_id: str, result: dict, ref: list[dict], got: list[dict], top_k: int) -> str:
    """Describe a non-EXACT result as indented text for the report.

    Starts with the status and both traces' frame counts. If ``result`` has a
    reason, adds only the reason. Otherwise adds the first differing frame, the
    first acoustic difference if any, and, for the reference and the target at
    that frame, the top-1/top-2 logit gap and the rank and logit of each of the
    two differing tokens.
    """
    lines = [f"{result['status']} {target} {prompt_id}: {len(ref)} reference / {len(got)} target frames"]
    if result["reason"]:
        lines.append(f"  {result['reason']}")
        return "\n".join(lines)
    index = result["mismatch"]
    end_ids = {frame["semantic"] for frame in ref + got if frame["end"]}
    tokens = (ref[index]["semantic"], got[index]["semantic"])
    lines.append(f"  First differing semantic token at frame {index}")
    if result["first_acoustic_difference"] is not None:
        lines.append(f"  First acoustic difference at frame {result['first_acoustic_difference']}")
    for label, frame in (("reference", ref[index]), ("target", got[index])):
        ranks = {token: rank for rank, token in enumerate(frame["top_ids"], start=1)}
        gap = frame["top_logits"][0] - frame["top_logits"][1]
        lines.append(f"  {label}: top-1/top-2 logit gap {gap:.6f}")
        for token in tokens:
            name = f"{token} (end of audio)" if token in end_ids else str(token)
            rank = ranks.get(token)
            if rank is None:
                lines.append(f"    token {name}: outside top-{RECORDED_TOP_K}")
            else:
                outside = f", outside top-{top_k}" if rank > top_k else ""
                logit = frame["top_logits"][rank - 1]
                lines.append(f"    token {name}: rank {rank}, logit {logit:.6f}{outside}")
    return "\n".join(lines)


def percent(part: int, whole: int) -> str:
    """Format ``part / whole`` as a percentage to two decimals, or "—" if ``whole`` is 0."""
    return f"{100 * part / whole:.2f}%" if whole else "—"


def main() -> None:
    """Grade each target run against the reference and print a Markdown report.

    The report has a table each for semantic grades, acoustic code differences
    and batch sizes, a one-line summary, and details of every non-EXACT
    request. Exits with status 1 on any FAIL or missing trace.
    """
    parser =argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace_dirs", nargs="+", type=Path, help="Directories holding trace-*.jsonl")
    parser.add_argument("--reference", required=True, help="Reference run name, e.g. cuda-b1")
    parser.add_argument("--targets", nargs="+", required=True, help="Target run names, e.g. mps-b1 mps-b3")
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.json"))
    parser.add_argument("--limit", type=int, help="Grade only the first N prompts (smoke tests)")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.top_k <= RECORDED_TOP_K:
        parser.error(f"--top-k must be between 1 and {RECORDED_TOP_K}; the probe records top-{RECORDED_TOP_K}")

    prompts = json.loads(args.prompts.read_text())[: args.limit]
    traces = load_traces(args.trace_dirs)

    totals = Counter()
    grade_rows, acoustic_rows, batch_rows, details = [], [], [], []
    for target in args.targets:
        counts, deltas, batch = Counter(), Counter(), Counter()
        frame0_same = frame0_total = 0
        for prompt in prompts:
            ref = traces.get((args.reference, prompt["id"]))
            got = traces.get((target, prompt["id"]))
            if ref is None or got is None:
                counts["MISSING"] += 1
                side = "reference" if ref is None else "target"
                details.append(f"MISSING {target} {prompt['id']}: no {side} trace")
                continue
            result = compare(ref, got, args.top_k)
            counts[result["status"]] += 1
            deltas.update(result["acoustic"])
            if result["matched"] and not ref[0]["end"]:
                frame0_total += 1
                frame0_same += result["first_acoustic_difference"] != 0
            batch.update(frame["rows"] for frame in got)
            if result["status"] != "EXACT":
                details.append(describe(target, prompt["id"], result, ref, got, args.top_k))
        totals.update(counts)

        grade_rows.append(
            f"| {target} | {counts['EXACT']} | {counts['TOP_K_MATCH']} | {counts['FAIL']} | {counts['MISSING']} |"
        )
        codes = sum(deltas.values())
        beyond_one = sum(n for delta, n in deltas.items() if delta > 1)
        largest = max((delta for delta, n in deltas.items() if n), default=None)
        acoustic_rows.append(
            f"| {target} | {codes} | {percent(deltas[0], codes)} | {percent(deltas[1], codes)} "
            f"| {percent(beyond_one, codes)} | {'—' if largest is None else largest} "
            f"| {frame0_same}/{frame0_total} |"
        )
        frames = sum(batch.values())
        shares = ", ".join(f"{rows}: {percent(n, frames)}" for rows, n in sorted(batch.items()))
        batch_rows.append(f"| {target} | {shares or '—'} |")

    print(f"### Voxtral-TTS semantic trace parity vs `{args.reference}`\n")
    print(
        f"{len(prompts)} prompts, greedy. TOP_K_MATCH is mutual top-{args.top_k} membership "
        "at the first differing semantic token.\n"
    )
    print("| Target | EXACT | TOP_K_MATCH | FAIL | Missing |\n|---|---:|---:|---:|---:|")
    print("\n".join(grade_rows))
    print(
        "\nAcoustic codes on frames before the first semantic divergence "
        "(level differences; codes are rounded, so off-by-1 flips are expected across devices):\n"
    )
    print("| Target | Codes | Equal | Off by 1 | Off by >1 | Max | Frame 0 identical |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    print("\n".join(acoustic_rows))
    print("\nShare of target frames decoded in steps with N requests:\n")
    print("| Target | N: share |\n|---|---|")
    print("\n".join(batch_rows))
    print(
        f"\nSemantic trace parity vs {args.reference} for {', '.join(args.targets)}: "
        f"{totals['EXACT']} EXACT, {totals['TOP_K_MATCH']} TOP_K_MATCH, {totals['FAIL']} FAIL"
        + (f", {totals['MISSING']} missing." if totals["MISSING"] else ".")
    )
    if details:
        print("\n<details><summary>Non-EXACT requests</summary>\n\n```text")
        print("\n\n".join(details))
        print("```\n</details>")
    sys.exit(1 if totals["FAIL"] or totals["MISSING"] else 0)


if __name__ == "__main__":
    main()
