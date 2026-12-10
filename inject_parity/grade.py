#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Grade injected Voxtral-TTS runs against the runs whose inputs they replayed.

A target run comes from the inject_parity probe, which gave the acoustic
transformer, at every frame, the LLM hidden state and noise that the
trace_parity probe recorded at that frame in a reference run (the target's
``inject_run``). Both sides had the same inputs on every frame, so every frame
is compared, not only those before the first difference.

A prompt is EXACT when both traces have the same number of frames and every
frame has the same semantic token and acoustic codes; otherwise it is DIFF.
Semantic logits and the target's own LLM hidden state are reported, not graded.

Exits with status 1 on any DIFF or missing trace.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

RECORDED_TOP_K = 8
LISTED_FRAMES = 10
HEAVY_FIELDS = ("llm_hidden", "noise")


def load_records(directories: list[Path]) -> dict:
    """Load trace records grouped by ``(run, prompt_id)``, without recorded inputs.

    Reads every ``trace-*.jsonl`` (trace_parity) and ``inject-*.jsonl``
    (inject_parity) file in each directory, dropping ``llm_hidden`` and
    ``noise``. Exits with an error if a directory has neither.
    """
    records = defaultdict(list)
    for directory in directories:
        paths = sorted([*directory.glob("trace-*.jsonl"), *directory.glob("inject-*.jsonl")])
        if not paths:
            raise SystemExit(f"No trace-*.jsonl or inject-*.jsonl files in {directory}")
        for path in paths:
            with path.open() as lines:
                for line in lines:
                    record = json.loads(line)
                    for field in HEAVY_FIELDS:
                        record.pop(field, None)
                    records[record["run"], record["prompt_id"]].append(record)
    return records


def trace(records: dict, key: tuple[str, str]) -> list[dict] | None:
    """Return the frames of ``key`` sorted by step, or None if there are none.

    Frames after the first end-of-audio frame are dropped. Exits with an error
    if the ``(run, prompt_id)`` was traced by more than one request, or if its
    steps are not exactly 0, 1, 2, ... Only keys that are graded are checked,
    so stale runs elsewhere in the directories do no harm.
    """
    frames = records.get(key)
    if frames is None:
        return None
    if len({frame["req_id"] for frame in frames}) != 1:
        raise SystemExit(f"{key}: traced by more than one request; use a new run name for each run")
    frames.sort(key=lambda frame: frame["step"])
    if [frame["step"] for frame in frames] != list(range(len(frames))):
        raise SystemExit(f"{key}: missing or repeated steps")
    # The CUDA reference (async scheduling) records one frame after
    # end-of-audio; MPS stops on it. Grade up to end-of-audio only.
    end = next((index for index, frame in enumerate(frames) if frame["end"]), len(frames) - 1)
    return frames[: end + 1]


def inject_run(records: dict, target: str) -> str:
    """Return the run whose inputs ``target`` replayed.

    Exits with an error if ``target`` has no records, was not made by the
    injection probe, or replayed more than one run.
    """
    runs = {frame.get("inject_run") for (run, _), frames in records.items() if run == target for frame in frames}
    if not runs:
        raise SystemExit(f"No records for target run {target}")
    if None in runs:
        raise SystemExit(f"{target}: not an injected run (records without inject_run)")
    if len(runs) > 1:
        raise SystemExit(f"{target}: replayed more than one run: {', '.join(sorted(runs))}")
    return runs.pop()


def compare(ref: list[dict], got: list[dict]) -> dict:
    """Compare one prompt's target frames with its reference frames, frame by frame.

    Returns a dict with these keys:

    - ``status``: EXACT if both traces have the same length and every frame has
      the same semantic token and acoustic codes, else DIFF.
    - ``frames``: number of frames compared (the shorter trace's length).
    - ``identical``: number of compared frames with the same codes.
    - ``semantic_diffs``: indices of frames whose semantic tokens differ.
    - ``acoustic_diffs``: indices of frames, neither one end-of-audio, whose
      acoustic codes differ.
    - ``acoustic``: Counter of absolute acoustic code differences over frames
      where neither side ended.
    - ``logits_identical``: frames whose top-8 semantic ids and logits match exactly.
    - ``logit_delta``: largest absolute logit difference over tokens in both
      sides' top-8, over all compared frames.
    - ``hidden``: ``(max_abs_diff, rel_l2, cosine)`` of the target's own LLM
      hidden state against the injected one, on the frames whose earlier
      frames all matched, up to and including the first frame that differs. On
      those frames both LLMs saw the same token history. ``rel_l2`` and
      ``cosine`` are None for records from a probe that did not write them.
    """
    frames = min(len(ref), len(got))
    semantic_diffs, acoustic_diffs = [], []
    acoustic = Counter()
    identical = logits_identical = 0
    logit_delta = 0.0
    first_diff = None
    for index in range(frames):
        r, g = ref[index], got[index]
        same_codes = r["semantic"] == g["semantic"] and r["acoustic"] == g["acoustic"]
        identical += same_codes
        if not same_codes and first_diff is None:
            first_diff = index
        if r["semantic"] != g["semantic"]:
            semantic_diffs.append(index)
        logits_identical += r["top_ids"] == g["top_ids"] and r["top_logits"] == g["top_logits"]
        ref_logits = dict(zip(r["top_ids"], r["top_logits"], strict=True))
        got_logits = dict(zip(g["top_ids"], g["top_logits"], strict=True))
        for token in ref_logits.keys() & got_logits.keys():
            logit_delta = max(logit_delta, abs(ref_logits[token] - got_logits[token]))
        if r["end"] or g["end"]:
            continue
        frame_deltas = [abs(a - b) for a, b in zip(r["acoustic"], g["acoustic"], strict=True)]
        acoustic.update(frame_deltas)
        if any(frame_deltas):
            acoustic_diffs.append(index)
    forced = frames if first_diff is None else first_diff + 1
    return {
        "status": "EXACT" if identical == frames == len(ref) == len(got) else "DIFF",
        "frames": frames,
        "identical": identical,
        "semantic_diffs": semantic_diffs,
        "acoustic_diffs": acoustic_diffs,
        "acoustic": acoustic,
        "logits_identical": logits_identical,
        "logit_delta": logit_delta,
        "hidden": [
            (frame["hidden_max_abs_diff"], frame.get("hidden_rel_l2"), frame.get("hidden_cosine"))
            for frame in got[:forced]
        ],
    }


def listing(indices: list[int]) -> str:
    """Format frame indices as a comma-separated list, truncated after LISTED_FRAMES."""
    shown = ", ".join(map(str, indices[:LISTED_FRAMES]))
    return shown + (f", ... ({len(indices)} in all)" if len(indices) > LISTED_FRAMES else "")


def describe(target: str, prompt_id: str, result: dict, ref: list[dict], got: list[dict]) -> str:
    """Describe a DIFF result as indented text for the report.

    Lists the frames whose semantic tokens or acoustic codes differ, and, at the
    first semantic difference, each side's top-1/top-2 logit gap and the rank
    and logit of both differing tokens. Notes a difference in length.
    """
    lines = [f"DIFF {target} {prompt_id}: {len(ref)} reference / {len(got)} target frames"]
    if len(got) < len(ref):
        lines.append(f"  Target ended {len(ref) - len(got)} frames early")
    if result["semantic_diffs"]:
        index = result["semantic_diffs"][0]
        lines.append(f"  Semantic tokens differ on frames {listing(result['semantic_diffs'])}")
        end_ids = {frame["semantic"] for frame in ref + got if frame["end"]}
        tokens = (ref[index]["semantic"], got[index]["semantic"])
        for label, frame in (("reference", ref[index]), ("target", got[index])):
            ranks = {token: rank for rank, token in enumerate(frame["top_ids"], start=1)}
            gap = frame["top_logits"][0] - frame["top_logits"][1]
            lines.append(f"    frame {index} {label}: top-1/top-2 logit gap {gap:.6f}")
            for token in tokens:
                name = f"{token} (end of audio)" if token in end_ids else str(token)
                rank = ranks.get(token)
                if rank is None:
                    lines.append(f"      token {name}: outside top-{RECORDED_TOP_K}")
                else:
                    lines.append(f"      token {name}: rank {rank}, logit {frame['top_logits'][rank - 1]:.6f}")
    if result["acoustic_diffs"]:
        largest = max(delta for delta, n in result["acoustic"].items() if n)
        lines.append(
            f"  Acoustic codes differ on frames {listing(result['acoustic_diffs'])} (max {largest} level(s))"
        )
    return "\n".join(lines)


def percent(part: float, whole: float) -> str:
    """Format ``part / whole`` as a percentage to two decimals, or "—" if ``whole`` is 0."""
    return f"{100 * part / whole:.2f}%" if whole else "—"


def main() -> None:
    """Grade each target run against the run it replayed and print a Markdown report.

    The report has tables for prompt grades, semantic tokens and logits,
    acoustic codes, the target's own LLM hidden state, and batch sizes, a
    one-line summary, and details of every non-EXACT request. Exits with status
    1 on any DIFF or missing trace.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "trace_dirs", nargs="+", type=Path, help="Directories holding the reference and target trace files"
    )
    parser.add_argument("--targets", nargs="+", required=True, help="Injected run names, e.g. mps-inject-cuda-b1")
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "trace_parity" / "prompts.json",
    )
    parser.add_argument("--limit", type=int, help="Grade only the first N prompts (smoke tests)")
    args = parser.parse_args()

    prompts = json.loads(args.prompts.read_text())[: args.limit]
    records = load_records(args.trace_dirs)

    totals = Counter()
    frame_totals = Counter()
    grade_rows, semantic_rows, acoustic_rows, hidden_rows, batch_rows, details = [], [], [], [], [], []
    for target in args.targets:
        reference = inject_run(records, target)
        counts, deltas, batch, sums = Counter(), Counter(), Counter(), Counter()
        logit_delta = 0.0
        hidden = []
        for prompt in prompts:
            ref = trace(records, (reference, prompt["id"]))
            got = trace(records, (target, prompt["id"]))
            if ref is None or got is None:
                counts["MISSING"] += 1
                side = f"reference ({reference})" if ref is None else "target"
                details.append(f"MISSING {target} {prompt['id']}: no {side} trace")
                continue
            result = compare(ref, got)
            counts[result["status"]] += 1
            deltas.update(result["acoustic"])
            sums.update(
                frames=result["frames"],
                identical=result["identical"],
                unmatched=abs(len(ref) - len(got)),
                semantic_equal=result["frames"] - len(result["semantic_diffs"]),
                logits_identical=result["logits_identical"],
                acoustic_frames_diff=len(result["acoustic_diffs"]),
            )
            logit_delta = max(logit_delta, result["logit_delta"])
            hidden.extend(result["hidden"])
            batch.update(frame["rows"] for frame in got)
            if result["status"] != "EXACT":
                details.append(describe(target, prompt["id"], result, ref, got))
        totals.update(counts)
        frame_totals.update(frames=sums["frames"], identical=sums["identical"])

        frames = sums["frames"]
        grade_rows.append(
            f"| {target} | {reference} | {counts['EXACT']} | {counts['DIFF']} | {counts['MISSING']} "
            f"| {frames} | {percent(sums['identical'], frames)} | {sums['unmatched']} |"
        )
        semantic_rows.append(
            f"| {target} | {percent(sums['semantic_equal'], frames)} "
            f"| {percent(sums['logits_identical'], frames)} | {logit_delta:.6g} |"
        )
        codes = sum(deltas.values())
        beyond_one = sum(n for delta, n in deltas.items() if delta > 1)
        largest = max((delta for delta, n in deltas.items() if n), default=None)
        acoustic_rows.append(
            f"| {target} | {codes} | {percent(deltas[0], codes)} | {percent(deltas[1], codes)} "
            f"| {percent(beyond_one, codes)} | {'—' if largest is None else largest} "
            f"| {sums['acoustic_frames_diff']} |"
        )
        max_abs = [diff for diff, _, _ in hidden]
        rel_l2 = [rel for _, rel, _ in hidden if rel is not None]
        cosine = [cos for _, _, cos in hidden if cos is not None]
        worst_rel_l2 = f"{max(rel_l2):.3g}" if rel_l2 else "—"
        worst_cosine = f"{min(cosine):.6f}" if cosine else "—"
        hidden_rows.append(
            f"| {target} | {len(hidden)} | {percent(sum(diff == 0 for diff in max_abs), len(hidden))} "
            f"| {max(max_abs, default=0):.6g} | {worst_rel_l2} | {worst_cosine} |"
        )
        batch_frames = sum(batch.values())
        shares = ", ".join(f"{rows}: {percent(n, batch_frames)}" for rows, n in sorted(batch.items()))
        batch_rows.append(f"| {target} | {shares or '—'} |")

    print("### Voxtral-TTS parity with injected inputs\n")
    print(
        f"{len(prompts)} prompts. Each target replayed, at every frame, the LLM hidden state and noise "
        "recorded in its reference run, so every frame is compared.\n"
    )
    print("| Target | Reference | EXACT | DIFF | Missing | Frames | Identical frames | Unmatched frames |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    print("\n".join(grade_rows))
    print(f"\nSemantic tokens and top-{RECORDED_TOP_K} semantic logits on all compared frames:\n")
    print(f"| Target | Same token | Top-{RECORDED_TOP_K} logits bit-identical | Max \\|Δ logit\\| |")
    print("|---|---:|---:|---:|")
    print("\n".join(semantic_rows))
    print("\nAcoustic codes on frames where neither side ended (level differences):\n")
    print("| Target | Codes | Equal | Off by 1 | Off by >1 | Max | Frames with a difference |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    print("\n".join(acoustic_rows))
    print(
        "\nThe target's own LLM hidden state against the injected one, on frames whose earlier frames all "
        "matched, so both LLMs had the same token history. Each column is its worst frame; relative L2 is "
        "‖own − injected‖ / ‖injected‖:\n"
    )
    print("| Target | Frames | Bit-identical | Max \\|Δ\\| | Max relative L2 | Min cosine |")
    print("|---|---:|---:|---:|---:|---:|")
    print("\n".join(hidden_rows))
    print("\nShare of target frames decoded in steps with N requests:\n")
    print("| Target | N: share |\n|---|---|")
    print("\n".join(batch_rows))
    print(
        f"\nInjected-input parity for {', '.join(args.targets)}: "
        f"{totals['EXACT']} EXACT, {totals['DIFF']} DIFF"
        + (f", {totals['MISSING']} missing" if totals["MISSING"] else "")
        + f"; {percent(frame_totals['identical'], frame_totals['frames'])} of frames identical."
    )
    if details:
        print("\n<details><summary>Non-EXACT requests</summary>\n\n```text")
        print("\n\n".join(details))
        print("```\n</details>")
    sys.exit(1 if totals["DIFF"] or totals["MISSING"] else 0)


if __name__ == "__main__":
    main()
