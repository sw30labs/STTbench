#!/usr/bin/env python3
"""
transcription_cost_compare.py
=============================

Compare cost scenarios for transcribing Teams meeting recordings across:
  1. OpenAI gpt-4o-transcribe        (hosted API, per-audio-minute pricing)
  2. OpenAI gpt-4o-mini-transcribe   (hosted API, cheaper sibling)
  3. Self-hosted Whisper on rented GPU (per-GPU-hour, scaled by real-time factor)

Pipeline (when an actual recording is supplied):
  input file -> ffmpeg extract audio -> [optional demucs voice separation]
             -> measure duration -> estimate tokens (optional)
             -> cost-per-scenario -> sweep across hours -> plot + table

The cost sweep + plot are deterministic given the constants below — no audio
file is required to produce the comparison chart.

Note on model name: the user originally wrote "O4" — that is interpreted as
gpt-4o-transcribe (the audio-input model in the gpt-4o family). There is no
"o4-transcribe" product as of this writing. See OPENAI_GPT4O_TRANSCRIBE_MODEL
below.

Author: Nic (with Claude)
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

# ---------------------------------------------------------------------------
# PRICING CONSTANTS — tweak these and re-run.
# ---------------------------------------------------------------------------
# OpenAI audio-transcription pricing as of mid-2025. The hosted APIs bill per
# audio minute, NOT per text token (despite the newer models exposing a token
# accounting mode for input/output). Source: OpenAI pricing page, accessed
# 2025-05; verify before quoting these numbers in a real budget.
#
# If these have moved, just edit them here — the rest of the script picks the
# new numbers up automatically.
OPENAI_GPT4O_TRANSCRIBE_MODEL: str = "gpt-4o-transcribe"          # user's "O4"
OPENAI_GPT4O_MINI_TRANSCRIBE_MODEL: str = "gpt-4o-mini-transcribe"

# USD per minute of input audio. Placeholders — verify on the OpenAI pricing
# page before relying on these for a real procurement decision.
OPENAI_GPT4O_TRANSCRIBE_USD_PER_MIN: float = 0.006                # ~$0.006/min
OPENAI_GPT4O_MINI_TRANSCRIBE_USD_PER_MIN: float = 0.003           # ~$0.003/min

# Self-hosted GPU economics.
GPU_USD_PER_HOUR: float = 1.0       # rough mid-tier consumer/cloud GPU rental
GPU_REALTIME_FACTOR: float = 10.0   # 10 min of audio per 1 min of wall-clock
GPU_FIXED_OVERHEAD_USD: float = 0.0 # flat amortised cost for k8s/queue/cold start
GPU_UTILISATION: float = 1.0        # 0.2 = GPU sits idle 80% of the time, so
                                    # effective $/hr is divided by this number

# Token-mode constants (only used when --token-mode is set).
DEFAULT_WORDS_PER_MINUTE: float = 150.0          # average speaking pace
DEFAULT_TOKENS_PER_WORD: float = 1.3             # rough BPE expansion factor
# Per-token prices for gpt-4o-transcribe-style billing. Placeholders.
OPENAI_GPT4O_TRANSCRIBE_USD_PER_1K_TOK: float = 0.006
OPENAI_GPT4O_MINI_TRANSCRIBE_USD_PER_1K_TOK: float = 0.003

# Sweep bounds for the comparison chart.
DEFAULT_MIN_HOURS: float = 1.0
DEFAULT_MAX_HOURS: float = 1000.0
DEFAULT_POINTS: int = 200

# ---------------------------------------------------------------------------
# TRUSTED-LOCAL-MODELS ALLOW-LIST.
# ---------------------------------------------------------------------------
# The "self-hosted on rented GPU" column is restricted to enterprise-grade
# models with clear provenance and supportability. Random Whisper forks off
# HuggingFace don't belong here — in regulated environments the model's
# pedigree matters as much as the price tag.
#
# Allowed identifiers and the one-line "why this is trusted" note:
TRUSTED_LOCAL_MODELS: dict[str, str] = {
    "openai/whisper-large-v3":
        "OpenAI open-source Whisper (large-v3 checkpoint, MIT-licensed).",
    "openai/whisper-large-v2":
        "OpenAI open-source Whisper (large-v2 checkpoint, MIT-licensed).",
    "distil-whisper/distil-large-v3":
        "Distil-Whisper from HF/OpenAI collaboration — distilled large-v3.",
    "mcr.microsoft.com/azure-cognitive-services/speechservices/speech-to-text":
        "Azure STT container (disconnected SKU available for air-gapped use).",
}
DEFAULT_LOCAL_MODEL: str = "openai/whisper-large-v3"

# MLX repos for the local Whisper leg, keyed by trusted-model identifier. These
# are the Apple-MLX-converted checkpoints actually loaded by mlx_whisper.
MLX_WHISPER_REPOS: dict[str, str] = {
    "openai/whisper-large-v3": "mlx-community/whisper-large-v3-mlx",
    "openai/whisper-large-v2": "mlx-community/whisper-large-v2-mlx",
    "distil-whisper/distil-large-v3": "mlx-community/distil-whisper-large-v3",
}

# ---------------------------------------------------------------------------
# Subprocess helpers — graceful degradation when ffmpeg / demucs are missing.
# ---------------------------------------------------------------------------

FFMPEG_INSTALL_HINT = (
    "ffmpeg not found on PATH. Install it:\n"
    "  macOS:   brew install ffmpeg\n"
    "  Ubuntu:  sudo apt-get install -y ffmpeg\n"
    "  Windows: winget install ffmpeg\n"
)

DEMUCS_INSTALL_HINT = (
    "demucs not found on PATH. Install it (optional, CPU is slow — GPU rec'd):\n"
    "  pip install demucs\n"
)


def _tool_available(tool: str) -> bool:
    return shutil.which(tool) is not None


def extract_audio(input_path: Path, output_dir: Path,
                  target_format: str = "wav") -> Path:
    """Run ffmpeg to extract a single-channel 16 kHz audio track."""
    if not _tool_available("ffmpeg"):
        print(FFMPEG_INSTALL_HINT, file=sys.stderr)
        sys.exit(2)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / (input_path.stem + f".extracted.{target_format}")
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-ac", "1", "-ar", "16000",
        str(out_path),
    ]
    print(f"[extract_audio] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def separate_speakers(audio_path: Path, output_dir: Path) -> Path:
    """Run demucs to isolate voices. Heavy — GPU strongly recommended."""
    if not _tool_available("demucs"):
        print(DEMUCS_INSTALL_HINT, file=sys.stderr)
        sys.exit(2)
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "demucs", "--two-stems=vocals",
        "-o", str(output_dir),
        str(audio_path),
    ]
    print(f"[separate_speakers] {' '.join(cmd)}  (this is slow on CPU)")
    subprocess.run(cmd, check=True)
    # demucs writes to <out>/<model>/<stem>/{vocals,no_vocals}.wav
    # Best-effort lookup — the exact subdir depends on demucs version.
    vocals = list(output_dir.rglob("vocals.wav"))
    if not vocals:
        raise RuntimeError("demucs ran but no vocals.wav was produced")
    return vocals[0]


def measure_duration(audio_path: Path) -> float:
    """Return audio duration in seconds. Tries mutagen, falls back to ffprobe."""
    try:
        from mutagen import File as MutagenFile  # type: ignore
        mf = MutagenFile(str(audio_path))
        if mf is not None and mf.info is not None:
            return float(mf.info.length)
    except Exception:
        pass

    if not _tool_available("ffprobe"):
        print("Neither mutagen nor ffprobe could read this file's duration.",
              file=sys.stderr)
        sys.exit(2)
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path),
    ])
    return float(out.strip())


def estimate_tokens(duration_seconds: float,
                    wpm: float = DEFAULT_WORDS_PER_MINUTE,
                    tokens_per_word: float = DEFAULT_TOKENS_PER_WORD) -> float:
    """Very rough token estimate from audio duration. Used only in token mode."""
    minutes = duration_seconds / 60.0
    return minutes * wpm * tokens_per_word


# ---------------------------------------------------------------------------
# Real transcription via the OpenAI audio API (opt-in: --transcribe).
# ---------------------------------------------------------------------------
# Credentials come from the environment (loaded from .env if python-dotenv is
# installed). NOTE: OPENAI_MODEL in .env may be a chat model (e.g. gpt-5.5) —
# that is NOT a transcription model, so we deliberately ignore it here and use
# OPENAI_TRANSCRIBE_MODEL if set, else the gpt-4o-transcribe constant above.

# OpenAI rejects audio uploads larger than 25 MB. A 16 kHz mono 16-bit WAV is
# ~1.9 MB/min, so we segment anything longer than ~12 min. 600s leaves margin.
_OPENAI_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_CHUNK_SECONDS = 600


def _load_env() -> None:
    """Load .env next to this script, if python-dotenv is available."""
    try:
        from dotenv import load_dotenv  # type: ignore
    except ImportError:
        return  # env vars may still be set in the shell; that's fine.
    load_dotenv(Path(__file__).resolve().parent / ".env")


def _resolve_transcribe_model() -> str:
    """Pick the transcription model: env override, else the script constant."""
    return os.environ.get("OPENAI_TRANSCRIBE_MODEL",
                          OPENAI_GPT4O_TRANSCRIBE_MODEL)


def _segment_audio(audio_path: Path, output_dir: Path,
                   seconds: int = _CHUNK_SECONDS) -> list[Path]:
    """Split audio into <=`seconds` chunks with ffmpeg. Returns chunk paths."""
    if not _tool_available("ffmpeg"):
        print(FFMPEG_INSTALL_HINT, file=sys.stderr)
        sys.exit(2)
    chunk_dir = output_dir / (audio_path.stem + ".chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(chunk_dir / (audio_path.stem + ".%03d.wav"))
    cmd = [
        "ffmpeg", "-y", "-i", str(audio_path),
        "-f", "segment", "-segment_time", str(seconds),
        "-c", "copy", pattern,
    ]
    print(f"[segment] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, capture_output=True)
    chunks = sorted(chunk_dir.glob(audio_path.stem + ".*.wav"))
    if not chunks:
        raise RuntimeError("ffmpeg segmenting produced no chunks")
    return chunks


def transcribe_audio(audio_path: Path, output_dir: Path,
                     model: Optional[str] = None) -> str:
    """
    Transcribe `audio_path` with the OpenAI audio API and return the text.

    Auto-segments files over the 25 MB upload limit and concatenates the
    per-chunk transcripts. Requires OPENAI_API_KEY in the environment.
    """
    try:
        from openai import OpenAI  # type: ignore
    except ImportError:
        print("openai SDK not installed. `pip install openai` and re-run.",
              file=sys.stderr)
        sys.exit(2)

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set (looked in environment and .env).",
              file=sys.stderr)
        sys.exit(2)

    model = model or _resolve_transcribe_model()
    client = OpenAI()

    if audio_path.stat().st_size > _OPENAI_MAX_UPLOAD_BYTES:
        parts = _segment_audio(audio_path, output_dir)
        print(f"[transcribe] {audio_path.name} exceeds 25 MB — "
              f"split into {len(parts)} chunk(s).")
    else:
        parts = [audio_path]

    texts: list[str] = []
    for i, part in enumerate(parts, 1):
        print(f"[transcribe] chunk {i}/{len(parts)}: {part.name} "
              f"(model={model})")
        with part.open("rb") as fh:
            resp = client.audio.transcriptions.create(
                model=model, file=fh, response_format="text",
            )
        # response_format="text" returns the raw string in newer SDKs.
        texts.append(resp if isinstance(resp, str) else getattr(resp, "text", ""))

    return "\n".join(t.strip() for t in texts if t).strip()


def transcribe_local_mlx(audio_path: Path,
                         local_model: str = DEFAULT_LOCAL_MODEL) -> str:
    """
    Transcribe locally with Whisper via Apple MLX. Apple Silicon only.

    mlx_whisper handles long audio internally (30s windows), so no manual
    segmentation is needed — we hand it the full extracted WAV. The model is
    downloaded from HF on first use and cached.
    """
    try:
        import mlx_whisper  # type: ignore
    except ImportError:
        print("mlx_whisper not installed. `pip install mlx-whisper` "
              "(Apple Silicon only) and re-run.", file=sys.stderr)
        sys.exit(2)

    repo = MLX_WHISPER_REPOS.get(local_model)
    if repo is None:
        print(f"No MLX repo mapped for local model {local_model!r}. "
              f"Known: {', '.join(MLX_WHISPER_REPOS)}", file=sys.stderr)
        sys.exit(2)

    result = mlx_whisper.transcribe(str(audio_path), path_or_hf_repo=repo)
    return (result.get("text") or "").strip()


# ---------------------------------------------------------------------------
# Benchmark: run every backend on the same audio and collect results.
# ---------------------------------------------------------------------------

@dataclass
class BenchEntry:
    label: str          # human-readable model name
    backend: str        # "OpenAI API" | "Local MLX"
    text: str           # full transcript
    elapsed_s: float    # wall-clock time to produce it
    cost_usd: float     # real (API) or estimated (local GPU) cost


def run_benchmark(audio_path: Path, output_dir: Path, duration_s: float,
                  local_model: str = DEFAULT_LOCAL_MODEL,
                  include_local: bool = True) -> list[BenchEntry]:
    """Transcribe `audio_path` with every backend, timing each one."""
    hours = duration_s / 3600.0
    entries: list[BenchEntry] = []

    def _timed(fn) -> tuple[str, float]:
        t0 = time.perf_counter()
        text = fn()
        return text, time.perf_counter() - t0

    # 1. OpenAI gpt-4o-transcribe (real API cost, per audio minute).
    print(f"[bench] {OPENAI_GPT4O_TRANSCRIBE_MODEL} (OpenAI API)...")
    text, dt = _timed(lambda: transcribe_audio(
        audio_path, output_dir, model=OPENAI_GPT4O_TRANSCRIBE_MODEL))
    entries.append(BenchEntry(
        OPENAI_GPT4O_TRANSCRIBE_MODEL, "OpenAI API", text, dt,
        cost_openai(hours, OPENAI_GPT4O_TRANSCRIBE_USD_PER_MIN)))

    # 2. OpenAI gpt-4o-mini-transcribe.
    print(f"[bench] {OPENAI_GPT4O_MINI_TRANSCRIBE_MODEL} (OpenAI API)...")
    text, dt = _timed(lambda: transcribe_audio(
        audio_path, output_dir, model=OPENAI_GPT4O_MINI_TRANSCRIBE_MODEL))
    entries.append(BenchEntry(
        OPENAI_GPT4O_MINI_TRANSCRIBE_MODEL, "OpenAI API", text, dt,
        cost_openai(hours, OPENAI_GPT4O_MINI_TRANSCRIBE_USD_PER_MIN)))

    # 3. Local Whisper via MLX (estimated GPU cost; real wall-clock time).
    if include_local:
        short = local_model.split("/")[-1]
        print(f"[bench] {short} (Local MLX)...")
        text, dt = _timed(lambda: transcribe_local_mlx(audio_path, local_model))
        entries.append(BenchEntry(
            f"{short} (local)", "Local MLX", text, dt, cost_gpu(hours)))

    return entries


# ---------------------------------------------------------------------------
# Cost functions. All take hours of audio and return USD.
# ---------------------------------------------------------------------------

def cost_openai(hours: float, usd_per_min: float) -> float:
    """Hosted-API cost: linear in audio minutes."""
    return hours * 60.0 * usd_per_min


def cost_openai_token_mode(hours: float, usd_per_1k_tok: float,
                           wpm: float = DEFAULT_WORDS_PER_MINUTE,
                           tokens_per_word: float = DEFAULT_TOKENS_PER_WORD,
                           ) -> float:
    """Token-billed hosted cost (newer gpt-4o-transcribe accounting mode)."""
    minutes = hours * 60.0
    tokens = minutes * wpm * tokens_per_word
    return (tokens / 1000.0) * usd_per_1k_tok


def cost_gpu(hours: float,
             usd_per_hour: float = GPU_USD_PER_HOUR,
             realtime_factor: float = GPU_REALTIME_FACTOR,
             fixed_overhead: float = GPU_FIXED_OVERHEAD_USD,
             utilisation: float = GPU_UTILISATION) -> float:
    """
    Self-hosted GPU cost.
      gpu_hours    = audio_hours / realtime_factor
      effective $/hr scales inversely with utilisation — idle GPU still bills.
    """
    if utilisation <= 0:
        raise ValueError("utilisation must be > 0")
    gpu_hours = hours / realtime_factor
    effective_rate = usd_per_hour / utilisation
    return fixed_overhead + gpu_hours * effective_rate


# ---------------------------------------------------------------------------
# Sweep + break-even analysis.
# ---------------------------------------------------------------------------

@dataclass
class SweepResult:
    hours: list[float]
    cost_gpt4o: list[float]
    cost_gpt4o_mini: list[float]
    cost_gpu: list[float]
    breakeven_gpu_vs_gpt4o: Optional[float]
    breakeven_gpu_vs_gpt4o_mini: Optional[float]
    breakeven_mini_vs_full: Optional[float]
    mini_to_full_ratio: Optional[float]


def _logspace(lo: float, hi: float, n: int) -> list[float]:
    if lo <= 0 or hi <= 0 or lo >= hi or n < 2:
        raise ValueError("bad sweep bounds")
    log_lo, log_hi = math.log10(lo), math.log10(hi)
    step = (log_hi - log_lo) / (n - 1)
    return [10 ** (log_lo + i * step) for i in range(n)]


def _find_crossing(xs: list[float],
                   ya: list[float],
                   yb: list[float]) -> Optional[float]:
    """First x where ya - yb changes sign. Linear interp on log-x."""
    prev = ya[0] - yb[0]
    for i in range(1, len(xs)):
        cur = ya[i] - yb[i]
        if prev == 0:
            return xs[i - 1]
        if prev * cur < 0:
            # interpolate in log-space because x is log-spaced
            lx0, lx1 = math.log10(xs[i - 1]), math.log10(xs[i])
            t = prev / (prev - cur)
            return 10 ** (lx0 + t * (lx1 - lx0))
        prev = cur
    return None


def sweep(min_hours: float = DEFAULT_MIN_HOURS,
          max_hours: float = DEFAULT_MAX_HOURS,
          points: int = DEFAULT_POINTS,
          token_mode: bool = False,
          wpm: float = DEFAULT_WORDS_PER_MINUTE,
          tokens_per_word: float = DEFAULT_TOKENS_PER_WORD) -> SweepResult:
    """Build cost curves and locate break-even hours."""
    hours = _logspace(min_hours, max_hours, points)

    if token_mode:
        cost_full = [cost_openai_token_mode(h, OPENAI_GPT4O_TRANSCRIBE_USD_PER_1K_TOK,
                                            wpm, tokens_per_word) for h in hours]
        cost_mini = [cost_openai_token_mode(h, OPENAI_GPT4O_MINI_TRANSCRIBE_USD_PER_1K_TOK,
                                            wpm, tokens_per_word) for h in hours]
    else:
        cost_full = [cost_openai(h, OPENAI_GPT4O_TRANSCRIBE_USD_PER_MIN) for h in hours]
        cost_mini = [cost_openai(h, OPENAI_GPT4O_MINI_TRANSCRIBE_USD_PER_MIN) for h in hours]
    cost_g = [cost_gpu(h) for h in hours]

    be_gpu_full = _find_crossing(hours, cost_g, cost_full)
    be_gpu_mini = _find_crossing(hours, cost_g, cost_mini)
    be_mini_full = _find_crossing(hours, cost_mini, cost_full)

    # mini vs full is a flat ratio when both are linear-in-minutes — flag it.
    ratio = None
    if cost_full[0] > 0:
        r0 = cost_mini[0] / cost_full[0]
        # if ratio is constant across all sweep points (within fp tol), it's flat.
        rs = [cost_mini[i] / cost_full[i] for i in range(len(hours))]
        if max(rs) - min(rs) < 1e-9:
            ratio = r0

    return SweepResult(
        hours=hours,
        cost_gpt4o=cost_full,
        cost_gpt4o_mini=cost_mini,
        cost_gpu=cost_g,
        breakeven_gpu_vs_gpt4o=be_gpu_full,
        breakeven_gpu_vs_gpt4o_mini=be_gpu_mini,
        breakeven_mini_vs_full=be_mini_full,
        mini_to_full_ratio=ratio,
    )


# ---------------------------------------------------------------------------
# Plotting + text summary.
# ---------------------------------------------------------------------------

def plot(result: SweepResult, output_path: Path, token_mode: bool = False,
         local_model: str = DEFAULT_LOCAL_MODEL) -> Path:
    """Write a log-log cost plot with break-even annotations."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. `pip install matplotlib` and re-run.",
              file=sys.stderr)
        sys.exit(2)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.loglog(result.hours, result.cost_gpt4o,
              label=f"{OPENAI_GPT4O_TRANSCRIBE_MODEL} "
                    f"(${OPENAI_GPT4O_TRANSCRIBE_USD_PER_MIN:.4f}/min)",
              linewidth=2)
    ax.loglog(result.hours, result.cost_gpt4o_mini,
              label=f"{OPENAI_GPT4O_MINI_TRANSCRIBE_MODEL} "
                    f"(${OPENAI_GPT4O_MINI_TRANSCRIBE_USD_PER_MIN:.4f}/min)",
              linewidth=2)
    # Short label for the legend — full URIs blow out the box.
    local_short = local_model.split("/")[-1]
    ax.loglog(result.hours, result.cost_gpu,
              label=f"Self-hosted GPU — {local_short} "
                    f"(${GPU_USD_PER_HOUR:.2f}/hr, "
                    f"RTF={GPU_REALTIME_FACTOR:.1f}x, "
                    f"util={GPU_UTILISATION:.2f})",
              linewidth=2, linestyle="--")

    annotations = [
        (result.breakeven_gpu_vs_gpt4o_mini, "GPU = mini", "tab:green"),
        (result.breakeven_gpu_vs_gpt4o,      "GPU = full", "tab:red"),
        (result.breakeven_mini_vs_full,      "mini = full", "tab:purple"),
    ]
    for x, label, color in annotations:
        if x is None or not (result.hours[0] <= x <= result.hours[-1]):
            continue
        ax.axvline(x, color=color, alpha=0.45, linestyle=":")
        ax.text(x, ax.get_ylim()[1] * 0.5, f" {label}\n {x:.1f}h",
                rotation=90, va="top", ha="left", fontsize=9, color=color)

    mode_label = "token-billed" if token_mode else "per-minute"
    ax.set_title(f"Transcription cost vs. audio hours ({mode_label})")
    ax.set_xlabel("Hours of audio (log)")
    ax.set_ylabel("Total cost USD (log)")
    ax.grid(True, which="both", linestyle="-", alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def summarise(result: SweepResult,
              checkpoints: Iterable[float] = (1.0, 10.0, 100.0, 1000.0),
              local_model: str = DEFAULT_LOCAL_MODEL) -> str:
    """Return a small markdown table — printed to stdout."""
    lines = []
    local_short = local_model.split("/")[-1]
    gpu_col = f"Self-hosted GPU ({local_short})"
    lines.append(f"| Hours | gpt-4o-transcribe | gpt-4o-mini-transcribe | {gpu_col} |")
    lines.append("|------:|------------------:|-----------------------:|" +
                 "-" * (len(gpu_col) - 1) + ":|")
    for h in checkpoints:
        f = cost_openai(h, OPENAI_GPT4O_TRANSCRIBE_USD_PER_MIN)
        m = cost_openai(h, OPENAI_GPT4O_MINI_TRANSCRIBE_USD_PER_MIN)
        g = cost_gpu(h)
        lines.append(f"| {h:>5g} | ${f:>16,.2f} | ${m:>21,.2f} | ${g:>{len(gpu_col) - 2},.2f} |")
    lines.append("")
    lines.append(f"_GPU column assumes trusted local model:_ **{local_model}** — "
                 f"{TRUSTED_LOCAL_MODELS[local_model]}")
    if result.breakeven_gpu_vs_gpt4o_mini is not None:
        lines.append(f"- GPU beats {OPENAI_GPT4O_MINI_TRANSCRIBE_MODEL} above "
                     f"~{result.breakeven_gpu_vs_gpt4o_mini:.1f} hours of audio.")
    else:
        lines.append(f"- GPU does not cross {OPENAI_GPT4O_MINI_TRANSCRIBE_MODEL} "
                     "within the sweep range.")
    if result.breakeven_gpu_vs_gpt4o is not None:
        lines.append(f"- GPU beats {OPENAI_GPT4O_TRANSCRIBE_MODEL} above "
                     f"~{result.breakeven_gpu_vs_gpt4o:.1f} hours of audio.")
    if result.mini_to_full_ratio is not None:
        lines.append(f"- mini / full is a flat ratio of "
                     f"{result.mini_to_full_ratio:.3f} — no per-hour crossover.")
    elif result.breakeven_mini_vs_full is not None:
        lines.append(f"- mini = full crossover at "
                     f"~{result.breakeven_mini_vs_full:.1f} hours.")
    return "\n".join(lines)


def _normalize_words(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace — for fair WER."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


@dataclass
class WerResult:
    wer: float          # (S + D + I) / N
    subs: int           # substitutions
    dels: int           # deletions (in ref, missing from hyp)
    ins: int            # insertions (extra words in hyp)
    hits: int           # correct words
    n_ref: int          # reference word count


def _wer(ref_words: list[str], hyp_words: list[str]) -> WerResult:
    """
    Word error rate with a substitution/deletion/insertion breakdown.

    Full-matrix word-level Levenshtein, then backtrack to count each edit
    type. The matrix uses array('i') rows to keep memory reasonable on the
    multi-thousand-word transcripts this tool produces.
    """
    from array import array
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return WerResult(0.0 if m == 0 else 1.0, 0, 0, m, 0, 0)

    matrix = [array("i", bytes(4 * (m + 1))) for _ in range(n + 1)]
    for j in range(m + 1):
        matrix[0][j] = j
    for i in range(1, n + 1):
        row, prow = matrix[i], matrix[i - 1]
        row[0] = i
        ref_i = ref_words[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ref_i == hyp_words[j - 1] else 1
            row[j] = min(prow[j] + 1, row[j - 1] + 1, prow[j - 1] + cost)

    # Backtrack from (n, m) to tally edit types.
    i, j = n, m
    subs = dels = ins = hits = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub_cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            if matrix[i][j] == matrix[i - 1][j - 1] + sub_cost:
                if sub_cost == 0:
                    hits += 1
                else:
                    subs += 1
                i -= 1
                j -= 1
                continue
        if i > 0 and matrix[i][j] == matrix[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return WerResult((subs + dels + ins) / n, subs, dels, ins, hits, n)


def plot_benchmark(entries: list["BenchEntry"],
                   output_path: Path,
                   duration_s: float,
                   reference_text: Optional[str] = None) -> Optional[Path]:
    """Render a 3-panel bar chart of the real benchmark metrics."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping benchmark chart.",
              file=sys.stderr)
        return None
    if not entries:
        return None

    labels = [e.label.replace(" (local)", "\n(local)") for e in entries]
    costs = [e.cost_usd for e in entries]
    rts = [(duration_s / e.elapsed_s) if e.elapsed_s > 0 else 0.0
           for e in entries]

    # WER breakdown vs the reference (human if supplied, else first model).
    if reference_text is not None:
        ref_words, self_idx = _normalize_words(reference_text), None
    else:
        ref_words, self_idx = _normalize_words(entries[0].text), 0
    subs, dels, inss, wer_pct = [], [], [], []
    for i, e in enumerate(entries):
        if i == self_idx:
            subs.append(0); dels.append(0); inss.append(0); wer_pct.append(0.0)
        else:
            w = _wer(ref_words, _normalize_words(e.text))
            subs.append(w.subs); dels.append(w.dels); inss.append(w.ins)
            wer_pct.append(w.wer * 100)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5))

    # Per-panel "which direction is better" hint.
    _LOWER = "↓ lower is better"
    _HIGHER = "↑ higher is better"

    def _better(ax, title: str, hint: str) -> None:
        # Two-line title: metric on top, "better" direction underneath.
        ax.set_title(f"{title}\n{hint}", fontsize=11)
        # Shrink just the hint line via the title's secondary style isn't
        # supported, so keep one size but de-emphasise with a smaller pad.
        ax.title.set_linespacing(1.4)

    bars = axes[0].bar(labels, costs, color="tab:blue")
    _better(axes[0], "Cost (USD)", _LOWER)
    axes[0].set_ylabel("USD")
    axes[0].bar_label(bars, fmt="$%.4f", padding=2, fontsize=8)

    bars = axes[1].bar(labels, rts, color="tab:green")
    _better(axes[1], "Speed (× real-time)", _HIGHER)
    axes[1].set_ylabel("× real-time")
    axes[1].bar_label(bars, fmt="%.1f×", padding=2, fontsize=8)

    bottom_d = [s for s in subs]
    bottom_i = [s + d for s, d in zip(subs, dels)]
    axes[2].bar(labels, subs, label="Sub", color="tab:orange")
    axes[2].bar(labels, dels, bottom=bottom_d, label="Del", color="tab:red")
    axes[2].bar(labels, inss, bottom=bottom_i, label="Ins", color="tab:purple")
    _better(axes[2], "Word errors vs reference (WER %)", _LOWER)
    axes[2].set_ylabel("word edits")
    axes[2].legend(fontsize=8)
    for x, (tot, pct) in enumerate(zip(
            [s + d + i for s, d, i in zip(subs, dels, inss)], wer_pct)):
        axes[2].text(x, tot, f" {pct:.1f}%", ha="center", va="bottom",
                     fontsize=8)

    ref_label = "human reference" if reference_text is not None \
        else entries[0].label
    fig.suptitle(f"STT benchmark — WER reference: {ref_label}")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def build_report(input_path: Path,
                 duration_s: float,
                 entries: list["BenchEntry"],
                 reference_text: Optional[str] = None,
                 chart_filename: Optional[str] = None) -> str:
    """Assemble a self-contained markdown benchmark report for one recording."""
    hours = duration_s / 3600.0
    minutes = duration_s / 60.0

    # Reference for WER: a supplied human transcript (true accuracy) if given,
    # else the first model's output (agreement only).
    if reference_text is not None:
        ref_label = "human reference"
        ref_words = _normalize_words(reference_text)
        ref_is_human = True
    else:
        ref_label = entries[0].label if entries else "—"
        ref_words = _normalize_words(entries[0].text) if entries else []
        ref_is_human = False

    lines = [
        f"# Transcription benchmark — {input_path.name}",
        "",
        "## Recording",
        "",
        f"- **Source:** `{input_path}`",
        f"- **Duration:** {duration_s:,.1f}s ({minutes:,.1f} min / {hours:.3f} h)",
        f"- **Models benchmarked:** {len(entries)}",
        f"- **WER reference:** {ref_label} "
        f"({'true accuracy' if ref_is_human else 'agreement only'})",
        "",
        "## Results",
        "",
        "| Model | Backend | Cost (USD) | Wall-clock | Speed (×RT) | Chars "
        "| WER | Sub | Del | Ins |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    wers: list[Optional[float]] = []  # per-entry WER (None for the reference)
    for i, e in enumerate(entries):
        rt = (duration_s / e.elapsed_s) if e.elapsed_s > 0 else 0.0
        cost = "real" if e.backend == "OpenAI API" else "est."
        # A model never needs scoring against its own text.
        if not ref_is_human and i == 0:
            wer_cell, sub_c, del_c, ins_c = "ref", "—", "—", "—"
            wers.append(None)
        else:
            w = _wer(ref_words, _normalize_words(e.text))
            wer_cell = f"{w.wer * 100:,.1f}%"
            sub_c, del_c, ins_c = f"{w.subs:,}", f"{w.dels:,}", f"{w.ins:,}"
            wers.append(w.wer)
        lines.append(
            f"| {e.label} | {e.backend} | ${e.cost_usd:,.4f} ({cost}) | "
            f"{e.elapsed_s:,.1f}s | {rt:,.1f}× | {len(e.text):,} | {wer_cell} "
            f"| {sub_c} | {del_c} | {ins_c} |")

    accuracy_note = (
        "WER is measured against a supplied **human reference**, so these are "
        "true accuracy numbers." if ref_is_human else
        f"WER is measured against **{ref_label}** (no human transcript supplied), "
        "so it reflects *agreement*, not ground-truth accuracy. Pass "
        "`--reference <file>` to score against a corrected transcript.")
    lines += [
        "",
        f"_API costs are real (duration × per-minute rate). The local MLX cost is "
        f"an estimate from the GPU-rental model; its wall-clock time is measured. "
        f"Sub/Del/Ins are word-level substitutions, deletions, and insertions; "
        f"WER = (Sub+Del+Ins) / reference-words. {accuracy_note}_",
        "",
    ]
    if chart_filename:
        lines += [
            "## Metrics chart",
            "",
            f"![Benchmark metrics: cost, speed, and word errors per model]"
            f"({chart_filename})",
            "",
        ]

    # Winner per metric — one-liners.
    cheapest = min(entries, key=lambda e: e.cost_usd)
    fastest = max(entries, key=lambda e: (e.elapsed_s > 0, -e.elapsed_s))
    scored = [(e, w) for e, w in zip(entries, wers) if w is not None]
    lines += [
        "## Winners",
        "",
        f"- **Cheapest:** {cheapest.label} (${cheapest.cost_usd:,.4f}) ↓",
        f"- **Fastest:** {fastest.label} "
        f"({duration_s / fastest.elapsed_s:,.1f}× real-time) ↑",
    ]
    if scored:
        best_acc, best_wer = min(scored, key=lambda pair: pair[1])
        suffix = "" if ref_is_human else f" vs {ref_label}"
        lines.append(
            f"- **Most accurate{suffix}:** {best_acc.label} "
            f"({best_wer * 100:,.1f}% WER) ↓")
    lines += ["", "## Transcripts", ""]
    for e in entries:
        lines += [f"### {e.label} — {e.backend}", "", e.text.strip(), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare transcription cost scenarios for Teams recordings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", type=Path, default=None,
                   help="Path to a recording (.mp4/.m4a/.wav/.mkv). "
                        "Optional — sweep + plot run without it.")
    p.add_argument("--demucs", action="store_true",
                   help="Run Demucs voice separation (slow on CPU).")
    p.add_argument("--no-transcribe", action="store_true",
                   help="Cost-only: skip the benchmark and the report. By "
                        "default, supplying --input runs the 3-model benchmark "
                        "and writes a consolidated <name>.report.md.")
    p.add_argument("--no-local", action="store_true",
                   help="Skip the local MLX Whisper leg (API models only).")
    p.add_argument("--reference", type=Path, default=None,
                   help="Path to a human-corrected transcript (.txt). If given, "
                        "WER is scored against it (true accuracy) instead of "
                        "against gpt-4o-transcribe (agreement only).")
    p.add_argument("--token-mode", action="store_true",
                   help="Use token-based pricing instead of per-minute.")
    p.add_argument("--min-hours", type=float, default=DEFAULT_MIN_HOURS)
    p.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS)
    p.add_argument("--points", type=int, default=DEFAULT_POINTS)
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent,
                   help="Where to drop the chart PNG and intermediate audio.")
    p.add_argument("--no-plot", action="store_true",
                   help="Skip writing the PNG chart.")
    p.add_argument("--wpm", type=float, default=DEFAULT_WORDS_PER_MINUTE)
    p.add_argument("--tokens-per-word", type=float, default=DEFAULT_TOKENS_PER_WORD)
    p.add_argument("--local-model", type=str, default=DEFAULT_LOCAL_MODEL,
                   help="Trusted local model for the self-hosted GPU column. "
                        "Must be in the TRUSTED_LOCAL_MODELS allow-list.")
    args = p.parse_args(argv)

    # Hard-fail on unknown local-model. The allow-list exists for a reason —
    # in regulated environments the model's provenance matters as much as
    # the price tag, so we won't silently fall through to "well, it parsed".
    if args.local_model not in TRUSTED_LOCAL_MODELS:
        allowed = "\n".join(f"  - {k}  — {v}"
                            for k, v in TRUSTED_LOCAL_MODELS.items())
        p.error(
            f"--local-model {args.local_model!r} is not in the trusted "
            f"allow-list. Allowed:\n{allowed}\n\n"
            "Edit TRUSTED_LOCAL_MODELS at the top of the file to add one — "
            "but please add a provenance note while you're there."
        )
    return args


# Extensions we'll accept without warning.
_KNOWN_EXTS = {".mp4", ".m4a", ".wav", ".mkv", ".mp3", ".aac", ".flac"}


def _warn_extension(path: Path) -> None:
    ext = path.suffix.lower()
    # the user mentioned ".mop" — almost certainly ".mp4"; suggest the fix.
    if ext == ".mop":
        print(f"[warn] '{path.name}' has extension .mop — assuming .mp4 typo.",
              file=sys.stderr)
        return
    if ext not in _KNOWN_EXTS:
        print(f"[warn] unrecognised extension '{ext}' — ffmpeg will try anyway.",
              file=sys.stderr)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _load_env()  # pull OPENAI_API_KEY etc. from .env if present.

    # Per-recording flow only runs when an --input is given. Otherwise we go
    # straight to the sweep, which is the main analytical artefact.
    if args.input is not None:
        if not args.input.exists():
            print(f"[error] input file not found: {args.input}", file=sys.stderr)
            return 2
        _warn_extension(args.input)
        audio = extract_audio(args.input, args.output_dir)
        if args.demucs:
            audio = separate_speakers(audio, args.output_dir / "demucs")
        duration_s = measure_duration(audio)
        hours = duration_s / 3600.0
        print(f"[info] audio duration: {duration_s:.1f}s ({hours:.3f}h)")
        if args.token_mode:
            tokens = estimate_tokens(duration_s, args.wpm, args.tokens_per_word)
            print(f"[info] estimated tokens: {tokens:,.0f} "
                  f"@ {args.wpm} wpm * {args.tokens_per_word} tok/word")
        cf = cost_openai(hours, OPENAI_GPT4O_TRANSCRIBE_USD_PER_MIN)
        cm = cost_openai(hours, OPENAI_GPT4O_MINI_TRANSCRIBE_USD_PER_MIN)
        cg = cost_gpu(hours)
        print(f"[cost] this recording — gpt-4o: ${cf:.4f}  "
              f"mini: ${cm:.4f}  GPU: ${cg:.4f}")

        if not args.no_transcribe:
            entries = run_benchmark(
                audio, args.output_dir, duration_s,
                local_model=args.local_model,
                include_local=not args.no_local,
            )

            # Optional human reference for true-accuracy WER.
            reference_text = None
            if args.reference is not None:
                if not args.reference.exists():
                    print(f"[error] reference not found: {args.reference}",
                          file=sys.stderr)
                    return 2
                reference_text = args.reference.read_text(encoding="utf-8")
                print(f"[report] scoring WER against human reference "
                      f"{args.reference}")

            # Render the metrics chart (unless plotting is disabled).
            chart_filename = None
            if not args.no_plot:
                chart_name = f"{args.input.stem}.benchmark.png"
                chart_path = plot_benchmark(
                    entries, args.output_dir / chart_name, duration_s,
                    reference_text=reference_text)
                if chart_path is not None:
                    chart_filename = chart_name
                    print(f"[plot] wrote {chart_path}")

            # Consolidated benchmark report is the default artifact.
            report = build_report(args.input, duration_s, entries,
                                  reference_text=reference_text,
                                  chart_filename=chart_filename)
            report_path = args.output_dir / (args.input.stem + ".report.md")
            report_path.write_text(report, encoding="utf-8")
            print(f"[report] wrote {report_path} ({len(entries)} models)")

            # One raw transcript per model alongside the report.
            for e in entries:
                slug = e.label.split()[0].replace("/", "_")
                tp = args.output_dir / f"{args.input.stem}.{slug}.txt"
                tp.write_text(e.text, encoding="utf-8")
                print(f"[transcribe] wrote {tp} ({len(e.text):,} chars, "
                      f"{e.elapsed_s:.1f}s)")

    # Sweep is the always-on part.
    result = sweep(
        min_hours=args.min_hours,
        max_hours=args.max_hours,
        points=args.points,
        token_mode=args.token_mode,
        wpm=args.wpm,
        tokens_per_word=args.tokens_per_word,
    )

    print()
    print(summarise(result, local_model=args.local_model))
    print()

    if not args.no_plot:
        # Bake the model name into the filename so multiple runs don't clobber.
        slug = args.local_model.split("/")[-1].replace(":", "_")
        png_name = f"transcription_cost_compare__{slug}.png"
        png = plot(result, args.output_dir / png_name,
                   token_mode=args.token_mode,
                   local_model=args.local_model)
        print(f"[plot] wrote {png}")

    return 0


# ---------------------------------------------------------------------------
# Pros / cons — kept inline so the file is self-contained.
# ---------------------------------------------------------------------------

PROS_CONS = """
PROS AND CONS — hosted vs. self-hosted transcription
====================================================

Hosted APIs (gpt-4o-transcribe, gpt-4o-mini-transcribe):
  +  Zero ops. No GPUs to babysit, no model versioning, no autoscaling.
  +  Predictable, audited per-minute cost — easy to forecast and chargeback.
  +  No cold-starts that matter; OpenAI handles the warm pool.
  +  Quality is excellent out of the box across most accents and audio types.
  -  Rate-limited — bursty workloads hit 429s and you queue or retry.
  -  No fine-tune for your domain — accents, jargon, brand names, internal
     acronyms, call-centre handsets, conference-room reverb, the whole lot.
  -  Data residency / privacy review for regulated environments (health,
     legal, finance) can be a hard blocker even if the contract allows it.
  -  You pay per minute regardless of utilisation — even when traffic is zero
     you still pay nothing, but you can't claw back at the margin either.
  -  You inherit whatever the vendor decides to do with the model (deprecation,
     pricing changes, output format tweaks).

Self-hosted on rented GPU — TRUSTED MODELS ONLY (see TRUSTED_LOCAL_MODELS):
  Allowed today: OpenAI open-source Whisper (large-v2 / large-v3), Distil-
  Whisper, and the Microsoft Azure Speech-to-Text container. The disconnected
  Azure SKU specifically supports air-gapped / data-residency deployments
  where audio cannot leave the customer's environment. Arbitrary community
  forks are NOT allowed here — provenance and supportability matter in
  regulated workloads as much as the headline $/hour.
  +  Lower marginal cost at scale — once volume is steady, $/hour wins.
  +  Full model control — pick the architecture, fine-tune on domain audio,
     swap in a faster distilled variant when latency matters.
  +  No external rate limits — bottleneck is your own capacity planning.
  +  Audio never leaves your VPC if you don't want it to.
  -  You own the whole stack: autoscaling, queueing, k8s/ECS, idle GPU spend,
     cold starts, model updates, monitoring, the 2am pager when something
     OOM-loops in production.
  -  Real per-hour cost is NOT the rental headline — ops time, on-call,
     model evaluation, and CI infra all count. Triple the sticker for a
     small team running this as a side project.
  -  Quality is your problem too — Whisper hallucinates on silence, mis-IDs
     speakers, drops timestamps; you'll write or buy the eval harness.

Break-even sensitivity:
  The crossover hours-of-audio at which GPU beats the API is HIGHLY sensitive
  to utilisation. A GPU sitting idle 80% of the time effectively costs 5x
  its headline rate (set GPU_UTILISATION = 0.2 and rerun to see the curve
  shift right). The plot uses GPU_UTILISATION = 1.0 by default — a generous
  assumption. Tune it to your steady-state load before quoting a break-even
  to anyone with a budget.
"""

if __name__ == "__main__":
    raise SystemExit(main())
