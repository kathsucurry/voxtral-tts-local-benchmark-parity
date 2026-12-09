#!/usr/bin/env python3
"""Small streaming benchmark for Voxtral-TTS served by `vllm-omni serve --omni`.

Sends `rounds x voices` requests to /v1/audio/speech, the same way
`vllm bench serve --omni --backend openai-audio-speech` does
(stream=true, stream_format=audio, response_format=pcm), and reports the
same metrics with the same formulas:

  TTFP            time to first audio packet
  E2EL            end-to-end latency (request start -> response end)
  audio duration  PCM samples / sample rate
  RTF             time to last audio chunk / audio duration  (< 1 = faster than real time)
  max underrun    worst playback gap if audio were played as it arrived
  continuity OK   share of requests whose max underrun <= --underrun-threshold-s

Each voice reads a sentence in its own language (same meaning for all), so
per-voice numbers are comparable. Override with --text.

Only needs aiohttp (installed with vllm).

Example:
  python bench.py --port 8091 --concurrency 4 --rounds 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

import aiohttp

SAMPLE_WIDTH = 2  # s16le
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_CHANNELS = 1

TEXT_BY_LANGUAGE = {
    "en": "The weather this morning was calm and clear, so we decided to walk to the old market and buy fresh bread for breakfast.",
    "fr": "Ce matin, le temps était calme et clair, alors nous avons décidé d'aller à pied au vieux marché pour acheter du pain frais pour le petit-déjeuner.",
    "es": "Esta mañana el tiempo estaba tranquilo y despejado, así que decidimos caminar hasta el viejo mercado y comprar pan fresco para el desayuno.",
    "de": "Heute Morgen war das Wetter ruhig und klar, also beschlossen wir, zum alten Markt zu laufen und frisches Brot zum Frühstück zu kaufen.",
    "it": "Stamattina il tempo era calmo e sereno, così abbiamo deciso di andare a piedi al vecchio mercato e comprare pane fresco per la colazione.",
    "pt": "Hoje de manhã o tempo estava calmo e limpo, então decidimos caminhar até o velho mercado e comprar pão fresco para o café da manhã.",
    "nl": "Vanochtend was het weer rustig en helder, dus besloten we naar de oude markt te lopen en vers brood voor het ontbijt te kopen.",
    "ar": "كان الطقس هذا الصباح هادئًا وصافيًا، فقررنا أن نمشي إلى السوق القديم ونشتري خبزًا طازجًا للفطور.",
    "hi": "आज सुबह मौसम शांत और साफ़ था, इसलिए हमने पुराने बाज़ार तक पैदल जाने और नाश्ते के लिए ताज़ी रोटी खरीदने का फ़ैसला किया।",
}


@dataclass
class Result:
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


def text_for_voice(voice: str) -> str:
    prefix = voice.split("_", 1)[0]
    return TEXT_BY_LANGUAGE.get(prefix, TEXT_BY_LANGUAGE["en"])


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


async def fetch_voices(session: aiohttp.ClientSession, base_url: str) -> list[str]:
    async with session.get(f"{base_url}/v1/audio/voices") as resp:
        resp.raise_for_status()
        voices = (await resp.json())["voices"]
    if not voices:
        raise RuntimeError("Server returned no voices from /v1/audio/voices")
    return voices


async def run_one(
    session: aiohttp.ClientSession,
    url: str,
    voice: str,
    text: str,
    model: str | None,
    keep_pcm: bool,
) -> Result:
    result = Result(voice=voice, text=text)
    payload = {
        "input": text,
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
            result.sample_rate = int(resp.headers.get("X-Audio-Sample-Rate", DEFAULT_SAMPLE_RATE))
            result.channels = int(resp.headers.get("X-Audio-Channels", DEFAULT_CHANNELS))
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
        return {"mean": math.nan, "median": math.nan, "p90": math.nan, "p99": math.nan, "max": math.nan}
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def print_report(results: list[Result], wall_s: float, args: argparse.Namespace) -> dict:
    ok = [r for r in results if r.success]
    failed = [r for r in results if not r.success]
    total_audio_s = sum(r.audio_duration_s for r in ok)

    rows = {
        "TTFP (ms)": summarize([r.ttfp_s * 1000 for r in ok]),
        "E2EL (ms)": summarize([r.e2el_s * 1000 for r in ok]),
        "Audio duration (s)": summarize([r.audio_duration_s for r in ok]),
        "RTF": summarize([r.rtf for r in ok]),
        "Max underrun (s)": summarize([r.max_underrun_s for r in ok]),
    }
    continuity_ok = sum(r.max_underrun_s <= args.underrun_threshold_s for r in ok)

    line = "=" * 78
    print(f"\n{line}\nVoxtral-TTS streaming benchmark\n{line}")
    print(f"{'Successful / total requests:':<40}{len(ok)} / {len(results)}")
    print(f"{'Max concurrency:':<40}{args.concurrency}")
    print(f"{'Voices x rounds:':<40}{len(results) // args.rounds} x {args.rounds}")
    print(f"{'Benchmark duration (s):':<40}{wall_s:.2f}")
    print(f"{'Request throughput (req/s):':<40}{len(ok) / wall_s:.3f}")
    print(f"{'Total audio generated (s):':<40}{total_audio_s:.2f}")
    print(f"{'Audio throughput (audio s / wall s):':<40}{total_audio_s / wall_s:.3f}")
    if ok:
        print(
            f"{'Continuity OK rate:':<40}{continuity_ok / len(ok):.1%}"
            f"  (max underrun <= {args.underrun_threshold_s:g} s)"
        )

    print("-" * 78)
    print(f"{'Metric':<22}{'mean':>11}{'median':>11}{'p90':>11}{'p99':>11}{'max':>11}")
    for name, s in rows.items():
        fmt = ".1f" if "ms" in name else ".3f"
        print(f"{name:<22}" + "".join(f"{s[k]:>11{fmt}}" for k in ("mean", "median", "p90", "p99", "max")))

    print("-" * 78)
    print(f"{'Voice':<18}{'n':>4}{'TTFP ms':>11}{'E2EL ms':>11}{'audio s':>10}{'RTF':>8}{'underrun s':>12}")
    per_voice: dict[str, dict[str, float]] = {}
    for voice in dict.fromkeys(r.voice for r in results):
        vr = [r for r in ok if r.voice == voice]
        if not vr:
            print(f"{voice:<18}{0:>4}   (all failed)")
            continue
        per_voice[voice] = {
            "n": len(vr),
            "mean_ttfp_ms": statistics.fmean(r.ttfp_s * 1000 for r in vr),
            "mean_e2el_ms": statistics.fmean(r.e2el_s * 1000 for r in vr),
            "mean_audio_duration_s": statistics.fmean(r.audio_duration_s for r in vr),
            "mean_rtf": statistics.fmean(r.rtf for r in vr),
            "max_underrun_s": max(r.max_underrun_s for r in vr),
        }
        v = per_voice[voice]
        print(
            f"{voice:<18}{len(vr):>4}{v['mean_ttfp_ms']:>11.1f}{v['mean_e2el_ms']:>11.1f}"
            f"{v['mean_audio_duration_s']:>10.2f}{v['mean_rtf']:>8.3f}{v['max_underrun_s']:>12.3f}"
        )

    if failed:
        print("-" * 78)
        print(f"Failed requests ({len(failed)}):")
        for r in failed[:10]:
            print(f"  {r.voice}: {r.error}")
    print(line)

    return {
        "num_requests": len(results),
        "num_successful": len(ok),
        "max_concurrency": args.concurrency,
        "duration_s": wall_s,
        "request_throughput": len(ok) / wall_s,
        "total_audio_duration_s": total_audio_s,
        "audio_throughput": total_audio_s / wall_s,
        "continuity_ok_rate": continuity_ok / len(ok) if ok else math.nan,
        "metrics": rows,
        "per_voice": per_voice,
    }


def save_wav(path: Path, r: Result) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(r.channels)
        w.setsampwidth(SAMPLE_WIDTH)
        w.setframerate(r.sample_rate)
        w.writeframes(r.pcm)


async def main(args: argparse.Namespace) -> None:
    base_url = args.base_url or f"http://{args.host}:{args.port}"
    url = f"{base_url}/v1/audio/speech"
    timeout = aiohttp.ClientTimeout(total=args.timeout_s)
    connector = aiohttp.TCPConnector(limit=args.concurrency)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        voices = args.voices.split(",") if args.voices else await fetch_voices(session, base_url)
        jobs = [(voice, args.text or text_for_voice(voice)) for _ in range(args.rounds) for voice in voices]
        print(f"Voices ({len(voices)}): {', '.join(voices)}")
        print(f"Requests: {len(jobs)}  |  max concurrency: {args.concurrency}  |  endpoint: {url}")

        for i in range(args.warmup):
            r = await run_one(session, url, voices[0], args.text or text_for_voice(voices[0]), args.model, False)
            status = f"RTF {r.rtf:.3f}" if r.success else f"FAILED: {r.error}"
            print(f"Warmup {i + 1}/{args.warmup} ({voices[0]}): {status}")
            if not r.success:
                raise SystemExit("Warmup request failed; is the server up and serving Voxtral-TTS?")

        semaphore = asyncio.Semaphore(args.concurrency)
        done = 0

        async def limited(voice: str, text: str) -> Result:
            nonlocal done
            async with semaphore:
                r = await run_one(session, url, voice, text, args.model, bool(args.save_dir))
            done += 1
            status = f"RTF {r.rtf:.3f}  TTFP {r.ttfp_s * 1000:.0f} ms" if r.success else f"FAILED: {r.error}"
            print(f"  [{done:>3}/{len(jobs)}] {voice:<16} {status}")
            return r

        start = time.perf_counter()
        results = await asyncio.gather(*(limited(v, t) for v, t in jobs))
        wall_s = time.perf_counter() - start

    summary = print_report(list(results), wall_s, args)

    if args.save_dir:
        out = Path(args.save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(results):
            if r.success:
                save_wav(out / f"{i:03d}_{r.voice}.wav", r)
        print(f"Saved WAVs to {out.resolve()}")

    if args.result_json:
        summary["requests"] = [{k: v for k, v in asdict(r).items() if k != "pcm"} for r in results]
        Path(args.result_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Saved results to {Path(args.result_json).resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--base-url", help="Overrides --host/--port, e.g. http://127.0.0.1:8091")
    parser.add_argument("--model", help="Optional model name sent in the request")
    parser.add_argument("--voices", help="Comma-separated voices (default: all from GET /v1/audio/voices)")
    parser.add_argument("--rounds", type=int, default=1, help="Each round sends one request per voice")
    parser.add_argument("--concurrency", type=int, default=1, help="Max requests in flight")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed warmup requests")
    parser.add_argument("--text", help="Use this text for every voice instead of the per-language sentence")
    parser.add_argument("--underrun-threshold-s", type=float, default=0.1)
    parser.add_argument("--timeout-s", type=float, default=600)
    parser.add_argument("--save-dir", help="Save each generated clip as a WAV here")
    parser.add_argument("--result-json", help="Save summary + per-request results here")
    main_args = parser.parse_args()
    if main_args.rounds < 1 or main_args.concurrency < 1:
        parser.error("--rounds and --concurrency must be >= 1")
    asyncio.run(main(main_args))
