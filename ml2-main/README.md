# Empathy Engine

**Empathy Engine** is a small Python service that reads plain text, infers an emotional tone, and synthesizes speech whose **rate**, **pitch**, and **volume** are adjusted to match that tone. It adds **sentence pacing** (line breaks) and light **emphasis cues** in plain text, and scales adjustments with an **intensity** score from the classifier plus VADER. Under the hood, **edge-tts** wraps the utterance in real **SSML** (`mkssml`: `<speak>`, `<voice>`, `<prosody rate/pitch/volume>`); we do not pass raw outer SSML ourselves because the library would XML-escape it and break playback.

This project is intended for coursework / demo use: it is self-contained, documented, and easy to run locally.

## What you get (requirements checklist)

| Requirement | How it is met |
|-------------|----------------|
| Text input | CLI (`cli.py`) and HTTP API + web page (`app/main.py`) |
| Emotion detection (≥3 categories) | Seven-way model (**anger, disgust, fear, joy, neutral, sadness, surprise**) plus derived **inquisitive** (question-aware) and **concerned** (maps model *fear*) |
| ≥2 vocal parameters | **Rate**, **pitch**, and **volume** via Microsoft Edge neural voices (`edge-tts`) |
| Emotion → voice mapping | Explicit tables in `empathy_engine/mapper.py`, scaled by intensity |
| Audio file output | **MP3** written to disk (CLI path or `outputs/` via API) |

### Bonus / stretch items included

- **Granular emotions**: seven-way DistilRoBERTa model plus **inquisitive** (question-aware heuristic) and **concerned** (maps model *fear*).
- **Intensity scaling**: blends transformer **confidence** with **VADER** arousal; prosody deltas interpolate from neutral toward emotion targets (`empathy_engine/mapper.py`).
- **Web UI**: FastAPI serves a single-page demo with a **textarea** and **HTML5 audio** player.
- **SSML (engine-level)**: Microsoft’s pipeline applies SSML with prosody from our parameters; `empathy_engine/ssml.py` adds **plain-text pacing** (newlines between sentences) and a lead-in dash for emphasis, which survives edge-tts’s escaping step.

## Architecture (high level)

```mermaid
flowchart LR
  T[User text] --> E[Emotion model + VADER]
  E --> M[Prosody mapper]
  M --> S[Pacing + prosody params]
  S --> X[edge-tts Communicate]
  X --> A[MP3 file]
```

1. **`empathy_engine/emotion.py`** — Loads `j-hartmann/emotion-english-distilroberta-base` through Hugging Face `pipeline` (seven Ekman-style classes plus model **neutral**). If the top probability is below a threshold, the canonical label is treated as **neutral** (flat delivery). **VADER** supplies a secondary “how intense is the wording?” signal.
2. **`empathy_engine/mapper.py`** — Each canonical emotion has target deltas for rate (%), pitch (Hz), and volume (%). At intensity 0 the voice is neutral; at intensity 1 the blend reaches the emotion target. Values are **clamped** to conservative limits, then formatted as **integers** (`+0%`, `+7Hz`) because `edge-tts` validates strict patterns.
3. **`empathy_engine/ssml.py`** — Splits on sentence boundaries and joins with extra newlines (mapped from the emotion’s nominal break length). Optional “emphasis” prefixes the last sentence with an em dash so the neural voice still picks it up after escaping.
4. **`empathy_engine/tts_service.py`** — Calls `edge_tts.Communicate` with **plain text** plus `rate` / `pitch` / `volume`; the library builds the final SSML.

## Emotion → voice mapping (design rationale)

The mapping is deliberately **interpretable** rather than learned end-to-end:

- **Joy** — Slightly faster, brighter pitch, louder; shorter pauses; mild emphasis on the closing sentence to sound engaged.
- **Disgust** — Slightly slower, lower pitch, softer volume; avoids sounding “shouty” while still conveying disapproval.
- **Surprise** — Stronger pitch rise, moderate rate bump; longer breaks so exclamations do not blur together.
- **Inquisitive** — Small upward pitch tilt and slightly longer pauses; fits customer-service “checking understanding” moments.
- **Anger / frustration** — Faster, louder, slightly lower pitch (a “pressed” tone); tighter breaks.
- **Sadness** — Slower, lower pitch, softer volume; longer pauses between sentences.
- **Concerned (fear)** — Slightly subdued rate and volume; calmer pacing without mimicking sadness exactly.
- **Neutral** — Baseline prosody; only SSML uses modest default breaks.

**Intensity** scales how far you move from baseline toward these targets, so a lukewarm positive line moves less than an ecstatic one.

## Setup

You need **Python 3.9+** and network access the first time (model download + Edge TTS endpoint).

```bash
cd /path/to/this/repository   # project root (the folder that contains cli.py)
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### CPU-only PyTorch (optional)

If `pip install torch` is slow or fails on your platform, follow the official PyTorch install selector for a CPU wheel, then install the rest of `requirements.txt` without torch.

## Run

### Web UI + API

```bash
source .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` in a browser. The page posts to `POST /api/synthesize` and plays the returned MP3.

**JSON analyze-only endpoint** (no audio):

```bash
curl -s "http://127.0.0.1:8000/api/analyze?q=I%20love%20this%20news"
```

### CLI

```bash
source .venv/bin/activate
python cli.py "I am absolutely thrilled we fixed your account!" -o thrilled.mp3
python cli.py --analyze-only "This is fine. Everything is fine."
```

Flags:

- `-o` / `--output` — output path (default `output.mp3`)
- `--voice` — any `edge-tts` voice id (default `en-US-AvaNeural`); list voices with `edge-tts --list-voices`
- `--no-ssml` — plain text only (prosody kwargs still apply)
- `--analyze-only` — print emotion + planned prosody, no file
- `--json` — machine-readable summary after synthesis

## API contract

`POST /api/synthesize` with JSON body:

```json
{
  "text": "Your message here.",
  "voice": "en-US-AvaNeural",
  "use_ssml": true
}
```

Response includes `label`, `raw_label`, `confidence`, `intensity`, `scores`, `prosody` (`rate`, `pitch`, `volume` strings for edge-tts), and `audio_url` pointing at a freshly written MP3 under `/outputs/…`.

## Limitations & honesty

- **edge-tts** uses Microsoft’s Edge neural TTS service; availability depends on network and upstream policy. This is not an official Microsoft product.
- Emotion from text alone is **ambiguous**; the heuristic for **inquisitive** is simple and may misfire on rhetorical questions.
- The model is trained on **social media** English; other domains or languages may need a different checkpoint.

