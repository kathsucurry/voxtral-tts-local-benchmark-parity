#!/usr/bin/env python3
"""Small streaming benchmark for Voxtral-TTS served by vllm-metal, mlx-audio or sglang-omni.

Sends `rounds x prompts` requests to /v1/audio/speech, the same way
`vllm bench serve --omni --backend openai-audio-speech` does
(stream=true, stream_format=audio, response_format=pcm), and reports the
same metrics with the same formulas:

  TTFP            time to first audio packet
  E2EL            end-to-end latency (request start -> response end)
  audio duration  PCM samples / sample rate
  RTF             time to last audio chunk / audio duration  (< 1 = faster than real time)
  max underrun    worst playback gap if audio were played as it arrived
  continuity OK   share of requests whose max underrun <= --underrun-threshold-s

When the server runs on this machine (macOS), the report also gives its memory:
the phys footprint of the process listening on the port and of all its child
processes. That is Activity Monitor's Memory column, and it counts Metal (GPU)
buffers, which RSS misses.

  idle              after warmup, before the timed requests
  peak              the kernel's own maximum during the timed requests (not sampled),
                    per process, summed
  after             right after the timed requests; well above idle means memory kept
  peak since start  since the server started, model loading included
  system swap       in use before and after; if it grows, the machine ran short of memory

--server-pid names the server's root process when the port lookup finds the wrong one.

--engine names the server, which you start yourself. All three take the same
streaming request; each runs with its own defaults (sampling, chunk sizes).

  vllm-metal  `vllm-omni serve ... --omni` on vllm-metal (default; port 8091)
  mlx-audio   `python -m mlx_audio.server` (port 8000). Needs --model, the
              checkpoint it loads, e.g. mlx-community/Voxtral-4B-TTS-2603-mlx-bf16.
              It sends no sample-rate header; its PCM is taken as 24 kHz mono.
  sglang      sglang-omni's `sgl-omni serve` or native `voxtral_tts_server` (port 8000)

Only vllm-metal lists Voxtral's voices at /v1/audio/voices. For the others the
script uses Voxtral's 20 preset voices in the order vllm-metal lists them, so
every engine reads each prompt with the same voice.

Prompts come from --input (default files/bench_input.txt), one per line as
`<lang><id>|||<text>`, e.g. `fr031|||Il n'y a pas de tigres...`. The language
is the id's leading letters. Each prompt is read by a voice of its language.
Voices named `<lang>_...` speak <lang>; the others (casual_female,
neutral_male, ...) speak English. Prompts whose language has no voice are
skipped.

With all the voices (no --voices), each language's prompts are split
equally between female and male and, in English, between casual, cheerful and
neutral, as far as the voices allow: Arabic has only ar_male, and cheerful has
no male voice, so cheerful_female reads all the cheerful prompts. Each voice's
prompts are spread through the file. With --voices, the listed voices of a
language take its prompts in turn.

The report gives the metrics over all requests, then the same metrics for
each language, then per-voice means.

Only needs aiohttp (installed with vllm).

Examples:
  python bench.py --port 8091 --concurrency 4 --rounds 2
  python bench.py --engine mlx-audio --model mlx-community/Voxtral-4B-TTS-2603-mlx-bf16
  python bench.py --engine sglang
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

SAMPLE_WIDTH = 2  # s16le
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_CHANNELS = 1
DEFAULT_INPUT = Path(__file__).resolve().parent / "files" / "bench_input.txt"
METRIC_KEYS = ("mean", "median", "p90", "p99", "max")

# Voxtral's preset voices, sorted as vllm-omni's GET /v1/audio/voices lists them, for
# engines that don't list them. The order decides which voice reads which prompt.
VOXTRAL_VOICES: tuple[str, ...] = (
    "ar_male", "casual_female", "casual_male", "cheerful_female", "de_female", "de_male",
    "es_female", "es_male", "fr_female", "fr_male", "hi_female", "hi_male", "it_female",
    "it_male", "neutral_female", "neutral_male", "nl_female", "nl_male", "pt_female", "pt_male",
)  # fmt: skip


@dataclass(frozen=True)
class Engine:
    """What differs between the servers; all take the same streaming /v1/audio/speech request."""

    default_port: int
    format_headers: tuple[str, str] | None  # (sample rate, channels); None: taken as 24 kHz mono
    lists_voices: bool  # GET /v1/audio/voices answers {"voices": [...]} with Voxtral's presets
    requires_model: bool


ENGINES = {
    # vllm-omni serve --omni on the vllm-metal platform.
    "vllm-metal": Engine(8091, ("X-Audio-Sample-Rate", "X-Audio-Channels"), lists_voices=True, requires_model=False),
    # python -m mlx_audio.server: `model` names the checkpoint it loads. Its /v1/audio/voices
    # takes ?model= and lists only voices/*.safetensors, which Voxtral doesn't have.
    "mlx-audio": Engine(8000, None, lists_voices=False, requires_model=True),
    # sglang-omni's Python server doesn't list Voxtral's presets; the native MLX
    # voxtral_tts_server has no /v1/audio/voices, and answers 503 past 3 requests in flight.
    "sglang": Engine(8000, ("X-Sample-Rate", "X-Channels"), lists_voices=False, requires_model=False),
}


@dataclass
class Prompt:
    prompt_id: str
    language: str
    text: str


@dataclass
class Result:
    prompt_id: str
    language: str
    voice: str
    text: str
    success: bool = False
    error: str = ""
    ttfp_s: float = 0.0
    audio_latency_s: float = 0.0  # time of last audio chunk
    e2el_s: float = 0.0
    audio_duration_s: float = 0.0
    rtf: float = 0.0
    max_underrun_s: float = 0.0
    underrun_events: int = 0
    sample_rate: int = DEFAULT_SAMPLE_RATE
    channels: int = DEFAULT_CHANNELS
    num_chunks: int = 0
    pcm: bytes = field(default=b"", repr=False)


def load_prompts(path: Path) -> list[Prompt]:
    """Read `<lang><id>|||<text>` lines; blank lines and `#` comments are skipped."""
    prompts = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        prompt_id, sep, text = line.partition("|||")
        prompt_id, text = prompt_id.strip(), text.strip()
        lang = re.match(r"[A-Za-z]+", prompt_id)
        if not sep or not text or not lang:
            raise ValueError(f"{path}:{lineno}: expected '<lang><id>|||<text>', got {line[:60]!r}")
        prompts.append(Prompt(prompt_id, lang.group().lower(), text))
    if not prompts:
        raise ValueError(f"{path}: no prompts")
    return prompts


def voice_language(voice: str) -> str:
    """Voxtral voices are `<lang>_<gender>` except the English ones (casual_female, neutral_male, ...)."""
    prefix = voice.split("_", 1)[0]
    return prefix.lower() if len(prefix) == 2 else "en"


def voice_traits(voice: str) -> tuple[str, str]:
    """(style, gender) of a `<style>_<gender>` voice; for `fr_male` the style is just `fr`."""
    head, _, gender = voice.rpartition("_")
    return (head, gender) if head else (voice, "")


def even_split(n: int, keys: list[str]) -> dict[str, int]:
    return {k: n // len(keys) + (i < n % len(keys)) for i, k in enumerate(keys)}


def can_fill(style_need: dict[str, int], gender_need: dict[str, int], genders_of: dict[str, set[str]]) -> bool:
    """Whether voices can still meet every style's need without exceeding any gender's.

    Hall's condition: every group of styles needs no more than the genders it has voices for.
    """
    open_styles = [s for s, k in style_need.items() if k]
    for size in range(1, len(open_styles) + 1):
        for group in itertools.combinations(open_styles, size):
            reach = set().union(*(genders_of[s] for s in group))
            if sum(style_need[s] for s in group) > sum(gender_need[g] for g in reach):
                return False
    return True


def balanced_counts(voices: list[str], n: int) -> dict[str, int]:
    """How many of n prompts each voice reads, so each style and each gender gets an equal share.

    Where the voices allow both, both are exact; within that, voices get shares
    as even as possible. Voxtral's English has cheerful_female but no cheerful
    male, so for 30 prompts cheerful_female reads all 10 cheerful ones and the
    other 5 female prompts go to casual_female and neutral_female.
    """
    traits = {v: voice_traits(v) for v in voices}
    genders_of: dict[str, set[str]] = {}
    for style, gender in traits.values():
        genders_of.setdefault(style, set()).add(gender)
    style_need = even_split(n, list(genders_of))
    gender_need = even_split(n, list(dict.fromkeys(g for _, g in traits.values())))
    if not can_fill(style_need, gender_need, genders_of):
        gender_need = dict.fromkeys(gender_need, n)  # both can't be met: balance styles only

    counts = dict.fromkeys(voices, 0)
    for _ in range(n):
        # The least-used voice whose pick still lets every style and gender reach its share.
        for voice in sorted(voices, key=counts.__getitem__):
            style, gender = traits[voice]
            if not (style_need[style] and gender_need[gender]):
                continue
            style_need[style] -= 1
            gender_need[gender] -= 1
            if can_fill(style_need, gender_need, genders_of):
                counts[voice] += 1
                break
            style_need[style] += 1
            gender_need[gender] += 1
    return counts


def interleave(counts: dict[str, int]) -> list[str]:
    """Spread each voice's turns evenly through the sequence, so no voice gets only the first prompts."""
    used = dict.fromkeys(counts, 0)
    sequence = []
    for _ in range(sum(counts.values())):
        voice = min((v for v in counts if used[v] < counts[v]), key=lambda v: (used[v] + 0.5) / counts[v])
        used[voice] += 1
        sequence.append(voice)
    return sequence


def assign_voices(
    prompts: list[Prompt], voices: list[str], balance: bool
) -> tuple[list[tuple[Prompt, str]], list[str]]:
    """Pair each prompt with a voice of its language.

    With balance, each language's styles and genders get equal shares of its
    prompts (see balanced_counts); otherwise its voices take the prompts in turn.
    Returns the pairs, in prompt order, and the languages skipped for lack of a voice.
    """
    by_language: dict[str, list[str]] = {}
    for voice in voices:
        by_language.setdefault(voice_language(voice), []).append(voice)
    sequences = {}
    for lang, pool in by_language.items():
        n = sum(p.language == lang for p in prompts)
        if n:
            seq = interleave(balanced_counts(pool, n)) if balance else [pool[i % len(pool)] for i in range(n)]
            sequences[lang] = iter(seq)
    pairs = []
    skipped: dict[str, None] = {}
    for prompt in prompts:
        if prompt.language in sequences:
            pairs.append((prompt, next(sequences[prompt.language])))
        else:
            skipped[prompt.language] = None
    return pairs, list(skipped)


def underrun_stats(arrivals_s: list[float], sizes: list[int], bytes_per_s: int) -> tuple[float, int]:
    """Same as vllm_omni.benchmarks.audio_continuity.compute_continuity_stats."""
    t0 = arrivals_s[0]
    received = 0
    worst = 0.0
    events = 0
    for i, (t, n) in enumerate(zip(arrivals_s, sizes)):
        if i > 0:
            deficit_s = (t - t0) - received / bytes_per_s
            if deficit_s > 0:
                worst = max(worst, deficit_s)
                events += 1
        received += n
    return worst, events


GIB = 1 << 30
LIBSYSTEM = "/usr/lib/libSystem.B.dylib"
RUSAGE_INFO_V4 = 4
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "0.0.0.0")


class RusageInfoV4(ctypes.Structure):
    """`struct rusage_info_v4` from macOS <sys/resource.h>, filled by proc_pid_rusage."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size",
            "resident_size", "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time",
            "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins",
            "child_elapsed_abstime", "diskio_bytesread", "diskio_byteswritten", "cpu_time_qos_default",
            "cpu_time_qos_maintenance", "cpu_time_qos_background", "cpu_time_qos_utility", "cpu_time_qos_legacy",
            "cpu_time_qos_user_initiated", "cpu_time_qos_user_interactive", "billed_system_time",
            "serviced_system_time", "logical_writes", "lifetime_max_phys_footprint", "instructions", "cycles",
            "billed_energy", "serviced_energy", "interval_max_phys_footprint", "runnable_time",
        )
    ]  # fmt: skip


@dataclass
class ProcessMemory:
    """One server process's phys footprint, in GiB."""

    pid: int
    command: str
    idle_gib: float = math.nan
    peak_gib: float = math.nan  # the kernel's maximum during the timed requests
    after_gib: float = math.nan
    peak_since_start_gib: float = math.nan


def find_server_processes(base_url: str, server_pid: int | None) -> tuple[dict[int, str], str]:
    """{pid: command} of the server and all its descendants, or ({}, why it can't be measured).

    The server is server_pid, or else whatever listens on base_url's port on this machine.
    """
    if sys.platform != "darwin":
        return {}, "macOS only"
    if not hasattr(ctypes.CDLL(LIBSYSTEM), "proc_reset_footprint_interval"):
        return {}, "this macOS can't restart a process's peak footprint"
    if server_pid:
        roots = {server_pid}
    else:
        url = urlsplit(base_url)
        if url.hostname not in LOCAL_HOSTS:
            return {}, f"{url.hostname} is not this machine; pass --server-pid"
        port = url.port or (443 if url.scheme == "https" else 80)
        lsof = subprocess.run(  # exits 1 when nothing listens
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True, check=False
        )
        roots = {int(pid) for pid in lsof.stdout.split()}
        if not roots:
            return {}, f"nothing on this machine listens on port {port}; pass --server-pid"
    ps = subprocess.run(["ps", "-A", "-ww", "-o", "pid=,ppid=,command="], capture_output=True, text=True, check=True)
    commands: dict[int, str] = {}
    children: dict[int, list[int]] = {}
    for line in ps.stdout.splitlines():
        pid, ppid, *command = line.split(None, 2)
        commands[int(pid)] = command[0] if command else ""
        children.setdefault(int(ppid), []).append(int(pid))
    tree = [pid for pid in roots if pid in commands]
    for pid in tree:  # the loop also visits the children it appends: all descendants
        tree.extend(child for child in children.get(pid, ()) if child not in tree)
    tree = [pid for pid in tree if process_alive(pid)]  # e.g. not the `ps` above, if this runs in the server
    if not tree:
        return {}, f"no process {server_pid}"
    return {pid: commands[pid] for pid in sorted(tree)}, ""


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # another user's process: alive, though its memory can't be read
        pass
    return True


def short_command(command: str) -> str:
    """`/a/b/python /a/b/mlx_audio.server --port 8000` -> `python mlx_audio.server --port 8000`."""
    return " ".join(Path(word).name if word.startswith("/") else word for word in command.split())[:60]


def swap_used_gib() -> float:
    """The system's swap in use, from `sysctl vm.swapusage` (`total = 1024.00M  used = 95.31M ...`)."""
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=False).stdout
    used = re.search(r"used = ([\d.]+)([MG])", out)
    return float(used.group(1)) / (1 if used.group(2) == "G" else 1024) if used else math.nan


class ServerMemory:
    """The phys footprint of the server's processes, as Activity Monitor shows it: Metal buffers included.

    start() reads the idle footprints and restarts the kernel's per-process maximum
    (proc_reset_footprint_interval), so stop() reads each process's true peak during
    the timed requests, however brief, rather than a sample of it.
    """

    def __init__(self, processes: dict[int, str]):
        self.libc = ctypes.CDLL(LIBSYSTEM, use_errno=True)
        self.processes = [ProcessMemory(pid, command) for pid, command in processes.items()]
        self.swap_before_gib = self.swap_after_gib = math.nan

    def _usage(self, pid: int) -> RusageInfoV4 | None:
        info = RusageInfoV4()
        return info if self.libc.proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info)) == 0 else None

    def start(self) -> None:
        self.swap_before_gib = swap_used_gib()
        for p in self.processes:
            if (u := self._usage(p.pid)) is not None and self.libc.proc_reset_footprint_interval(p.pid) == 0:
                p.idle_gib = u.phys_footprint / GIB

    def stop(self) -> None:
        self.swap_after_gib = swap_used_gib()
        for p in self.processes:
            if (u := self._usage(p.pid)) is not None and not math.isnan(p.idle_gib):
                p.peak_gib = u.interval_max_phys_footprint / GIB
                p.after_gib = u.phys_footprint / GIB
                p.peak_since_start_gib = u.lifetime_max_phys_footprint / GIB

    def summary(self) -> dict:
        def total(key: str) -> float:  # NaN when a process couldn't be read
            return sum(getattr(p, key) for p in self.processes)

        return {
            "idle_gib": total("idle_gib"),
            "peak_gib": total("peak_gib"),
            "after_gib": total("after_gib"),
            "peak_since_start_gib": total("peak_since_start_gib"),
            "swap_used_before_gib": self.swap_before_gib,
            "swap_used_after_gib": self.swap_after_gib,
            "processes": [asdict(p) for p in self.processes],
        }


def print_memory(memory: dict | None, note: str) -> None:
    print("-" * 78)
    if memory is None:
        print(f"Server memory: not measured ({note})")
        return
    processes = memory["processes"]
    n = len(processes)
    print(f"Server memory (GiB): phys footprint of {n} process{'es' if n > 1 else ''}, Metal buffers included")
    growth = memory["peak_gib"] - memory["idle_gib"]
    print(f"{'Idle after warmup:':<40}{memory['idle_gib']:.2f}")
    print(f"{'Peak during benchmark:':<40}{memory['peak_gib']:.2f}  (+{growth:.2f} over idle)")
    print(f"{'After benchmark:':<40}{memory['after_gib']:.2f}")
    print(f"{'Peak since server start:':<40}{memory['peak_since_start_gib']:.2f}  (model loading included)")
    before, after = memory["swap_used_before_gib"], memory["swap_used_after_gib"]
    grew = "  (grew: the machine ran short of memory; latencies may suffer)" if after - before > 0.1 else ""
    print(f"{'System swap in use:':<40}{before:.2f} -> {after:.2f}{grew}")
    if n > 1:
        print("Per process (peaks are each process's own maximum; the total above sums them):")
        print(f"{'pid':>8}{'idle':>8}{'peak':>8}{'after':>8}{'since start':>13}  command")
        for p in processes:
            print(
                f"{p['pid']:>8}{p['idle_gib']:>8.2f}{p['peak_gib']:>8.2f}{p['after_gib']:>8.2f}"
                f"{p['peak_since_start_gib']:>13.2f}  {short_command(p['command'])}"
            )


async def fetch_voices(session: aiohttp.ClientSession, base_url: str) -> list[str]:
    """The server's preset voices, without its `default` placeholder.

    vllm-omni always lists `default`, which means "no voice"; Voxtral has no
    default speaker, so a request with it fails with HTTP 400.
    """
    async with session.get(f"{base_url}/v1/audio/voices") as resp:
        resp.raise_for_status()
        voices = [v for v in (await resp.json())["voices"] if v != "default"]
    if not voices:
        raise RuntimeError("Server returned no voices from /v1/audio/voices")
    return voices


async def run_one(
    session: aiohttp.ClientSession,
    url: str,
    engine: Engine,
    prompt: Prompt,
    voice: str,
    model: str | None,
    keep_pcm: bool,
) -> Result:
    result = Result(prompt_id=prompt.prompt_id, language=prompt.language, voice=voice, text=prompt.text)
    payload = {
        "input": prompt.text,
        "voice": voice,
        "stream": True,
        "stream_format": "audio",
        "response_format": "pcm",
    }
    if model:
        payload["model"] = model

    arrivals: list[float] = []
    sizes: list[int] = []
    pcm = bytearray()
    start = time.perf_counter()
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                result.error = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                return result
            if engine.format_headers:
                rate_header, channels_header = engine.format_headers
                result.sample_rate = int(resp.headers.get(rate_header, DEFAULT_SAMPLE_RATE))
                result.channels = int(resp.headers.get(channels_header, DEFAULT_CHANNELS))
            async for chunk in resp.content.iter_any():
                if not chunk:
                    continue
                arrivals.append(time.perf_counter() - start)
                sizes.append(len(chunk))
                pcm.extend(chunk)
        result.e2el_s = time.perf_counter() - start
    except Exception as e:  # noqa: BLE001 - report per-request failures, keep the run going
        result.error = f"{type(e).__name__}: {e}"
        return result

    frame_bytes = SAMPLE_WIDTH * result.channels
    if not pcm:
        result.error = "No PCM data returned"
        return result
    if len(pcm) % frame_bytes:
        result.error = f"Incomplete PCM frame ({len(pcm)} bytes)"
        return result

    result.ttfp_s = arrivals[0]
    result.audio_latency_s = arrivals[-1]
    result.audio_duration_s = len(pcm) / frame_bytes / result.sample_rate
    result.rtf = result.audio_latency_s / result.audio_duration_s
    result.max_underrun_s, result.underrun_events = underrun_stats(
        arrivals, sizes, result.sample_rate * frame_bytes
    )
    result.num_chunks = len(arrivals)
    result.success = True
    if keep_pcm:
        result.pcm = bytes(pcm)
    return result


def percentile(values: list[float], p: float) -> float:
    """Linear interpolation, same as numpy.percentile's default."""
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo = math.floor(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {k: math.nan for k in METRIC_KEYS}
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def metric_rows(ok: list[Result]) -> dict[str, dict[str, float]]:
    return {
        "TTFP (ms)": summarize([r.ttfp_s * 1000 for r in ok]),
        "E2EL (ms)": summarize([r.e2el_s * 1000 for r in ok]),
        "Audio duration (s)": summarize([r.audio_duration_s for r in ok]),
        "RTF": summarize([r.rtf for r in ok]),
        "Max underrun (s)": summarize([r.max_underrun_s for r in ok]),
    }


def continuity_ok_rate(ok: list[Result], threshold_s: float) -> float:
    if not ok:
        return math.nan
    return sum(r.max_underrun_s <= threshold_s for r in ok) / len(ok)


def print_metric_table(rows: dict[str, dict[str, float]]) -> None:
    print(f"{'Metric':<22}" + "".join(f"{k:>11}" for k in METRIC_KEYS))
    for name, s in rows.items():
        fmt = ".1f" if "ms" in name else ".3f"
        print(f"{name:<22}" + "".join(f"{s[k]:>11{fmt}}" for k in METRIC_KEYS))


def print_report(
    results: list[Result], wall_s: float, args: argparse.Namespace, memory: dict | None, memory_note: str
) -> dict:
    ok = [r for r in results if r.success]
    failed = [r for r in results if not r.success]
    total_audio_s = sum(r.audio_duration_s for r in ok)
    rows = metric_rows(ok)
    continuity = continuity_ok_rate(ok, args.underrun_threshold_s)
    languages = list(dict.fromkeys(r.language for r in results))

    line = "=" * 78
    print(f"\n{line}\nVoxtral-TTS streaming benchmark: {args.engine}\n{line}")
    print(f"{'Successful / total requests:':<40}{len(ok)} / {len(results)}")
    print(f"{'Max concurrency:':<40}{args.concurrency}")
    print(f"{'Prompts x rounds:':<40}{len(results) // args.rounds} x {args.rounds}")
    print(f"{'Languages:':<40}{', '.join(languages)}")
    print(f"{'Benchmark duration (s):':<40}{wall_s:.2f}")
    print(f"{'Request throughput (req/s):':<40}{len(ok) / wall_s:.3f}")
    print(f"{'Total audio generated (s):':<40}{total_audio_s:.2f}")
    print(f"{'Audio throughput (audio s / wall s):':<40}{total_audio_s / wall_s:.3f}")
    if ok:
        print(f"{'Continuity OK rate:':<40}{continuity:.1%}  (max underrun <= {args.underrun_threshold_s:g} s)")
    print_memory(memory, memory_note)

    print("-" * 78)
    print("All languages")
    print_metric_table(rows)

    # Requests of all languages share the server and the wall clock, so
    # throughput is only reported overall; latency and RTF split cleanly.
    per_language: dict[str, dict] = {}
    for lang in languages:
        lr = [r for r in results if r.language == lang]
        lok = [r for r in lr if r.success]
        lang_audio_s = sum(r.audio_duration_s for r in lok)
        lang_continuity = continuity_ok_rate(lok, args.underrun_threshold_s)
        lang_rows = metric_rows(lok)
        per_language[lang] = {
            "num_requests": len(lr),
            "num_successful": len(lok),
            "total_audio_duration_s": lang_audio_s,
            "continuity_ok_rate": lang_continuity,
            "metrics": lang_rows,
        }
        print("-" * 78)
        if not lok:
            print(f"Language: {lang}  (0 / {len(lr)} successful)")
            continue
        print(
            f"Language: {lang}  ({len(lok)} / {len(lr)} successful, {lang_audio_s:.1f} s audio,"
            f" continuity OK {lang_continuity:.1%})"
        )
        print_metric_table(lang_rows)

    print("-" * 78)
    print(f"{'Voice':<18}{'lang':>5}{'n':>4}{'TTFP ms':>10}{'E2EL ms':>10}{'audio s':>9}{'RTF':>8}{'underrun s':>12}")
    per_voice: dict[str, dict] = {}
    voices = sorted(dict.fromkeys(r.voice for r in results), key=lambda v: languages.index(voice_language(v)))
    for voice in voices:
        lang = voice_language(voice)
        vr = [r for r in ok if r.voice == voice]
        if not vr:
            print(f"{voice:<18}{lang:>5}{0:>4}   (all failed)")
            continue
        per_voice[voice] = {
            "language": lang,
            "n": len(vr),
            "mean_ttfp_ms": statistics.fmean(r.ttfp_s * 1000 for r in vr),
            "mean_e2el_ms": statistics.fmean(r.e2el_s * 1000 for r in vr),
            "mean_audio_duration_s": statistics.fmean(r.audio_duration_s for r in vr),
            "mean_rtf": statistics.fmean(r.rtf for r in vr),
            "max_underrun_s": max(r.max_underrun_s for r in vr),
        }
        v = per_voice[voice]
        print(
            f"{voice:<18}{lang:>5}{len(vr):>4}{v['mean_ttfp_ms']:>10.1f}{v['mean_e2el_ms']:>10.1f}"
            f"{v['mean_audio_duration_s']:>9.2f}{v['mean_rtf']:>8.3f}{v['max_underrun_s']:>12.3f}"
        )

    if failed:
        print("-" * 78)
        print(f"Failed requests ({len(failed)}):")
        for r in failed[:10]:
            print(f"  {r.prompt_id} ({r.voice}): {r.error}")
    print(line)

    return {
        "engine": args.engine,
        "model": args.model,
        "num_requests": len(results),
        "num_successful": len(ok),
        "max_concurrency": args.concurrency,
        "duration_s": wall_s,
        "request_throughput": len(ok) / wall_s,
        "total_audio_duration_s": total_audio_s,
        "audio_throughput": total_audio_s / wall_s,
        "continuity_ok_rate": continuity,
        "metrics": rows,
        "memory": memory if memory is not None else {"not_measured": memory_note},
        "per_language": per_language,
        "per_voice": per_voice,
    }


def save_wav(path: Path, r: Result) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(r.channels)
        w.setsampwidth(SAMPLE_WIDTH)
        w.setframerate(r.sample_rate)
        w.writeframes(r.pcm)


async def main(args: argparse.Namespace) -> None:
    try:
        prompts = load_prompts(Path(args.input))
    except (OSError, ValueError) as e:
        raise SystemExit(f"Cannot read prompts: {e}") from e

    engine = ENGINES[args.engine]
    base_url = args.base_url or f"http://{args.host}:{args.port or engine.default_port}"
    url = f"{base_url}/v1/audio/speech"
    timeout = aiohttp.ClientTimeout(total=args.timeout_s)
    connector = aiohttp.TCPConnector(limit=args.concurrency)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        if args.voices:
            voices = args.voices.split(",")
        elif engine.lists_voices:
            voices = await fetch_voices(session, base_url)
        else:
            voices = list(VOXTRAL_VOICES)
        balance = not args.voices
        pairs, skipped = assign_voices(prompts, voices, balance)
        print(f"Voices ({len(voices)}): {', '.join(voices)}")
        print(f"Prompts: {len(prompts)} from {Path(args.input).resolve()}")
        if skipped:
            print(f"Skipping prompts in {', '.join(skipped)}: no voice of that language")
        if not pairs:
            raise SystemExit("No prompt has a voice of its language; check --voices and --input")
        jobs = pairs * args.rounds
        how = "balanced by style and gender" if balance else "the listed voices in turn"
        print(f"Prompts per voice, each round ({how}):")
        for lang in dict.fromkeys(p.language for p, _ in pairs):
            per_voice = {v: n for v in voices if (n := sum(p.language == lang and pv == v for p, pv in pairs))}
            print(f"  {lang:<3}{sum(per_voice.values()):>4}: " + ", ".join(f"{v} {n}" for v, n in per_voice.items()))
        print(
            f"Requests: {len(jobs)}  |  max concurrency: {args.concurrency}  |  engine: {args.engine}"
            f"  |  endpoint: {url}"
        )

        warm_prompt, warm_voice = jobs[0]
        for i in range(args.warmup):
            r = await run_one(session, url, engine, warm_prompt, warm_voice, args.model, False)
            status = f"RTF {r.rtf:.3f}" if r.success else f"FAILED: {r.error}"
            print(f"Warmup {i + 1}/{args.warmup} ({warm_prompt.prompt_id}, {warm_voice}): {status}")
            if not r.success:
                raise SystemExit(f"Warmup request failed; is {args.engine} up at {base_url}, serving Voxtral-TTS?")

        # Found after warmup, so that every engine has spawned its workers and loaded its model.
        processes, memory_note = find_server_processes(base_url, args.server_pid)
        memory = ServerMemory(processes) if processes else None
        if memory:
            print(f"Memory of {len(processes)} server process(es):")
            for pid, command in processes.items():
                print(f"  {pid:>7}  {short_command(command)}")
        else:
            print(f"Memory: not measured ({memory_note})")

        semaphore = asyncio.Semaphore(args.concurrency)
        done = 0

        async def limited(prompt: Prompt, voice: str) -> Result:
            nonlocal done
            async with semaphore:
                r = await run_one(session, url, engine, prompt, voice, args.model, bool(args.save_dir))
            done += 1
            status = f"RTF {r.rtf:.3f}  TTFP {r.ttfp_s * 1000:.0f} ms" if r.success else f"FAILED: {r.error}"
            print(f"  [{done:>3}/{len(jobs)}] {prompt.prompt_id:<7} {voice:<16} {status}")
            return r

        if memory:
            memory.start()
        start = time.perf_counter()
        results = await asyncio.gather(*(limited(p, v) for p, v in jobs))
        wall_s = time.perf_counter() - start
        if memory:
            memory.stop()

    summary = print_report(list(results), wall_s, args, memory.summary() if memory else None, memory_note)

    if args.save_dir:
        out = Path(args.save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(results):
            if r.success:
                save_wav(out / f"{i:03d}_{r.prompt_id}_{r.voice}.wav", r)
        print(f"Saved WAVs to {out.resolve()}")

    if args.result_json:
        summary["requests"] = [{k: v for k, v in asdict(r).items() if k != "pcm"} for r in results]
        Path(args.result_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Saved results to {Path(args.result_json).resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=list(ENGINES), default="vllm-metal", help="The server's engine (see above)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, help="Default: 8091 for vllm-metal, 8000 for mlx-audio and sglang")
    parser.add_argument("--base-url", help="Overrides --host/--port, e.g. http://127.0.0.1:8091")
    parser.add_argument(
        "--server-pid", type=int, help="Server's root process for memory, with its children (default: port's listener)"
    )
    parser.add_argument("--model", help="Model name sent in the request; required for mlx-audio, which loads it")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Prompt file, one `<lang><id>|||<text>` per line")
    parser.add_argument(
        "--voices", help="Comma-separated voices (default: vllm-metal's GET /v1/audio/voices, else Voxtral's 20)"
    )
    parser.add_argument("--rounds", type=int, default=1, help="Each round sends every prompt once")
    parser.add_argument("--concurrency", type=int, default=1, help="Max requests in flight")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed warmup requests")
    parser.add_argument("--underrun-threshold-s", type=float, default=0.1)
    parser.add_argument("--timeout-s", type=float, default=600)
    parser.add_argument("--save-dir", help="Save each generated clip as a WAV here")
    parser.add_argument("--result-json", help="Save summary + per-request results here")
    main_args = parser.parse_args()
    if main_args.rounds < 1 or main_args.concurrency < 1:
        parser.error("--rounds and --concurrency must be >= 1")
    if ENGINES[main_args.engine].requires_model and not main_args.model:
        parser.error(
            f"--engine {main_args.engine} needs --model, the checkpoint it loads"
            " (e.g. mlx-community/Voxtral-4B-TTS-2603-mlx-bf16)"
        )
    asyncio.run(main(main_args))
