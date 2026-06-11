# transcription_cost_compare

One-file Python tool that compares the cost of transcribing Teams meeting
recordings across three options:

1. **OpenAI `gpt-4o-transcribe`** — hosted API, billed per audio minute.
2. **OpenAI `gpt-4o-mini-transcribe`** — cheaper sibling.
3. **Self-hosted Whisper on a rented GPU** — billed per GPU-hour, scaled by a
   real-time factor (how many minutes of audio you get per minute of wall-clock).

The tool sweeps cost across 1h → 1000h of audio (log-spaced by default), plots
all three curves, annotates the break-even points, and prints a small markdown
table summarising costs at representative volumes. It can also cost a single
recording end-to-end (ffmpeg extract → optional Demucs voice separation →
duration → cost-per-scenario).

## Note on the model name

The original request mentioned **"O4"** — that's interpreted as
`gpt-4o-transcribe`, the audio-input model in the GPT-4o family. There is no
product called `o4-transcribe`. The model name is a clearly-labelled constant
at the top of the script (`OPENAI_GPT4O_TRANSCRIBE_MODEL`) so it's easy to
edit if OpenAI ships something new under that name.

## Install

```bash
# required for the cost sweep + plot
pip install matplotlib

# required when costing an actual recording (any one is fine for duration)
pip install mutagen
# ffmpeg + ffprobe must be on PATH
brew install ffmpeg          # macOS
sudo apt-get install ffmpeg  # Ubuntu

# optional: voice separation (heavy — GPU strongly recommended)
pip install demucs
```

The script degrades gracefully — if `ffmpeg` or `demucs` isn't installed it
prints the install command and exits cleanly rather than crashing on import.

## Usage

```bash
# 1. Sweep + plot, no audio file needed.
python transcription_cost_compare.py

# 2. Same, but with a custom range and a tighter grid.
python transcription_cost_compare.py --min-hours 0.5 --max-hours 5000 --points 400

# 3. Cost an actual Teams recording.
python transcription_cost_compare.py --input ~/Downloads/meeting.mp4

# 4. Same, with Demucs voice separation (slow on CPU).
python transcription_cost_compare.py --input meeting.mp4 --demucs

# 5. Token-based billing mode (newer gpt-4o-transcribe accounting).
python transcription_cost_compare.py --token-mode --wpm 160
```

CLI flags: `--input`, `--demucs`, `--token-mode`, `--min-hours`, `--max-hours`,
`--points`, `--output-dir`, `--no-plot`, `--wpm`, `--tokens-per-word`,
`--local-model`.

## Constants you'll want to tweak

All at the top of `transcription_cost_compare.py`:

| Constant | Default | Meaning |
|---|---|---|
| `OPENAI_GPT4O_TRANSCRIBE_USD_PER_MIN` | 0.006 | Hosted per-minute price (verify) |
| `OPENAI_GPT4O_MINI_TRANSCRIBE_USD_PER_MIN` | 0.003 | Cheaper sibling |
| `GPU_USD_PER_HOUR` | 1.0 | Rental rate for your chosen GPU |
| `GPU_REALTIME_FACTOR` | 10.0 | Audio-minutes per GPU-minute |
| `GPU_FIXED_OVERHEAD_USD` | 0.0 | Flat amortised cost (k8s, queue, cold-start) |
| `GPU_UTILISATION` | 1.0 | 0.2 means idle 80% of the time |
| `DEFAULT_WORDS_PER_MINUTE` | 150 | For token-mode estimate |
| `DEFAULT_TOKENS_PER_WORD` | 1.3 | BPE expansion factor |

> Pricing is as of mid-2025. Check the OpenAI pricing page before quoting
> these numbers in a real budget.

## Pros and cons

### Hosted APIs (`gpt-4o-transcribe`, `gpt-4o-mini-transcribe`)

| Pros | Cons |
|---|---|
| Zero ops — no GPUs to babysit | Rate-limited; bursts hit 429 |
| Predictable per-minute pricing | No fine-tune for your acoustics / accents / vocab |
| Excellent quality out of the box | Data-residency questions for regulated workloads |
| No cold starts | You pay per minute regardless of utilisation |
| | Vendor controls the deprecation calendar |

### Self-hosted on rented GPU — **trusted models only**

The GPU column is restricted to enterprise-grade models with clear provenance
and supportability — **not** arbitrary community checkpoints off HuggingFace.
In regulated environments the model's pedigree matters as much as the cost.

Allow-list (`TRUSTED_LOCAL_MODELS` at the top of the script):

| Model | Why trusted |
|---|---|
| `openai/whisper-large-v3` | OpenAI open-source Whisper, MIT-licensed |
| `openai/whisper-large-v2` | OpenAI open-source Whisper, MIT-licensed |
| `distil-whisper/distil-large-v3` | HF/OpenAI distillation — same provenance, faster |
| `mcr.microsoft.com/.../speech-to-text` | Azure STT container — **disconnected SKU available for air-gapped / data-residency cases** |

Pick one via `--local-model openai/whisper-large-v3` (the default). Unknown
values are refused with a clear error — the allow-list is a hard gate, not a
suggestion. To add a model, edit `TRUSTED_LOCAL_MODELS` and include a
provenance note.

> Azure's "Disconnected containers" SKU is the option when audio must not
> leave a customer's environment at all — billed up-front, runs offline,
> compatible with the regular Azure Speech-to-Text container image.

| Pros | Cons |
|---|---|
| Lower marginal cost at scale | You own autoscaling, queueing, k8s, monitoring |
| Full model control + fine-tuning (Whisper) | Idle GPUs still bill — utilisation matters |
| No external rate limits | Cold starts, model updates, the 2am pager |
| Audio never leaves your VPC | Quality is your problem (hallucinations, timestamps) |
| Provenance is auditable (allow-list) | Azure disconnected SKU has its own licensing process |

**Break-even is highly sensitive to GPU utilisation.** A GPU idle 80% of the
time effectively costs 5× its sticker rate. Set `GPU_UTILISATION = 0.2` and
re-run — the break-even moves significantly to the right.

## What's in the box

- `transcription_cost_compare.py` — the script.
- `README.md` — this file.
- `transcription_cost_compare.png` — sample plot produced by running the
  script with default constants.

## Limitations

- Token-mode is an estimate; real billing depends on the API response.
- Demucs path is best-effort — exact output layout depends on demucs version.
- The break-even between `gpt-4o-mini` and `gpt-4o-transcribe` is a **flat
  ratio** under the current pricing (both linear in minutes). The summary
  flags this so you don't think it's a real crossover.
