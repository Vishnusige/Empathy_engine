"""FastAPI web UI and JSON API for the Empathy Engine."""

import logging
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from empathy_engine.emotion import analyze_text
from empathy_engine.mapper import emotion_to_prosody, format_edge_params
from empathy_engine.tts_service import DEFAULT_VOICE, synthesize_to_file_async

APP_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = APP_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("empathy_engine.api")

app = FastAPI(
    title="Empathy Engine",
    description="Emotion-conditioned TTS with SSML and prosody modulation.",
    version="1.0.0",
)


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    voice: Optional[str] = Field(default=None, description="edge-tts voice id, e.g. en-US-AvaNeural")
    use_ssml: bool = True


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Empathy Engine</title>
  <style>
    :root {
      --bg: #0f1419;
      --panel: #1a2332;
      --text: #e7ecf3;
      --muted: #8b9bb4;
      --accent: #5eead4;
      --accent2: #a78bfa;
      --border: #2d3a4f;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Segoe UI", system-ui, sans-serif;
      background: radial-gradient(1200px 600px at 20% -10%, #1e293b 0%, var(--bg) 55%);
      color: var(--text);
      line-height: 1.5;
    }
    main { max-width: 720px; margin: 0 auto; padding: 2.5rem 1.25rem 4rem; }
    h1 { font-size: 1.75rem; font-weight: 650; letter-spacing: -0.02em; margin: 0 0 0.35rem; }
    .sub { color: var(--muted); margin: 0 0 2rem; font-size: 0.95rem; }
    label { display: block; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 0.5rem; }
    textarea {
      width: 100%;
      min-height: 140px;
      padding: 1rem;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--text);
      font-size: 1rem;
      resize: vertical;
    }
    textarea:focus { outline: 2px solid var(--accent); outline-offset: 2px; }
    .row { display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; margin-top: 1rem; }
    button {
      appearance: none;
      border: none;
      border-radius: 999px;
      padding: 0.65rem 1.35rem;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      color: #0f1419;
    }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .panel {
      margin-top: 1.75rem;
      padding: 1.25rem;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: rgba(26, 35, 50, 0.85);
    }
    .meta { font-size: 0.9rem; color: var(--muted); }
    .meta strong { color: var(--text); }
    audio { width: 100%; margin-top: 1rem; }
    .err { color: #fca5a5; font-size: 0.9rem; margin-top: 0.75rem; }
    code { font-size: 0.85em; background: #0f1419; padding: 0.15rem 0.4rem; border-radius: 6px; }
  </style>
</head>
<body>
  <main>
    <h1>Empathy Engine</h1>
    <p class="sub">Text is classified for emotion, then spoken with tuned rate, pitch, volume, and SSML pacing.</p>
    <label for="t">What should we say?</label>
    <textarea id="t" placeholder="Try: I am thrilled we shipped today!"></textarea>
    <div class="row">
      <button type="button" id="go">Synthesize</button>
      <label style="display:flex;align-items:center;gap:0.4rem;text-transform:none;font-size:0.9rem;">
        <input type="checkbox" id="ssml" checked/> Extra pauses between sentences
      </label>
    </div>
    <div class="panel" id="out" hidden>
      <p class="meta" id="meta"></p>
      <audio id="player" controls preload="auto" playsinline></audio>
      <p class="meta" style="margin-top:0.75rem;">
        <a id="dl" href="#" download style="color:var(--accent);">Download MP3</a>
        <span id="audioHelp" style="display:block;margin-top:0.5rem;font-size:0.85rem;"></span>
      </p>
    </div>
    <p class="err" id="err" hidden></p>
  </main>
  <script>
    const go = document.getElementById("go");
    const t = document.getElementById("t");
    const out = document.getElementById("out");
    const meta = document.getElementById("meta");
    const player = document.getElementById("player");
    const err = document.getElementById("err");
    const ssml = document.getElementById("ssml");
    const dl = document.getElementById("dl");
    const audioHelp = document.getElementById("audioHelp");
    let lastBlobUrl = null;

    go.addEventListener("click", async () => {
      err.hidden = true;
      out.hidden = true;
      const text = t.value.trim();
      if (!text) { err.textContent = "Please enter some text."; err.hidden = false; return; }
      go.disabled = true;
      try {
        const r = await fetch("/api/synthesize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, use_ssml: ssml.checked })
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || r.statusText);
        meta.innerHTML =
          "Detected voice mood: <strong>" + data.label + "</strong> &middot; intensity "
          + (data.intensity * 100).toFixed(0) + "% &middot; model top: <code>"
          + data.raw_label + "</code> (" + (data.confidence * 100).toFixed(0)
          + "%) &middot; prosody: rate <code>" + data.prosody.rate + "</code>, pitch <code>"
          + data.prosody.pitch + "</code>, volume <code>" + data.prosody.volume + "</code>";
        const audioUrl = data.audio_url + "?cb=" + Date.now();
        /* Full-file fetch + blob URL avoids audio-element byte-range (206) quirks in some browsers. */
        const ar = await fetch(audioUrl, { cache: "no-store" });
        if (!ar.ok) throw new Error("Could not download audio (" + ar.status + ")");
        const blob = await ar.blob();
        if (!blob.size || blob.size < 400) throw new Error("Downloaded audio is empty or too small.");
        if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
        lastBlobUrl = URL.createObjectURL(blob);
        player.pause();
        player.muted = false;
        player.volume = 1;
        player.src = lastBlobUrl;
        dl.href = lastBlobUrl;
        dl.download = (data.audio_url.split("/").pop() || "speech.mp3").split("?")[0];
        audioHelp.textContent = "If you still hear nothing: use Chrome or Safari (not an embedded preview), check system volume, and press play on the bar above.";
        out.hidden = false;
        const tryPlay = function () {
          player.play().catch(function (e) {
            err.textContent = "Tap the play button on the player. (" + e.message + ")";
            err.hidden = false;
          });
        };
        player.addEventListener("canplay", tryPlay, { once: true });
        player.addEventListener("error", function () {
          err.textContent = "Decoder error on this browser. Try Download MP3 or open: " + audioUrl;
          err.hidden = false;
        }, { once: true });
        player.load();
      } catch (e) {
        err.textContent = e.message || String(e);
        err.hidden = false;
      } finally {
        go.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@app.post("/api/synthesize")
async def api_synthesize(body: SynthesizeRequest) -> JSONResponse:
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is empty")

    file_id = uuid.uuid4().hex
    out_path = OUTPUT_DIR / f"{file_id}.mp3"
    voice = body.voice or DEFAULT_VOICE

    try:
        result, params, used_ssml = await synthesize_to_file_async(
            text,
            out_path,
            voice=voice,
            use_ssml=body.use_ssml,
        )
    except Exception as exc:  # noqa: BLE001 — surface TTS/network errors to client
        logger.exception("TTS synthesis failed")
        raise HTTPException(status_code=502, detail=f"TTS failed: {exc}") from exc

    profile = emotion_to_prosody(result)
    return JSONResponse(
        {
            "label": result.label,
            "raw_label": result.raw_label,
            "confidence": result.confidence,
            "intensity": result.intensity,
            "scores": result.scores,
            "prosody": params,
            "ssml_used": used_ssml,
            "ssml_break_ms": profile.ssml_sentence_break_ms,
            "ssml_emphasis": profile.use_emphasis,
            "audio_url": f"/outputs/{out_path.name}",
        }
    )


@app.get("/api/analyze")
def api_analyze(q: str) -> dict:
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="query q is required")
    r = analyze_text(q)
    p = emotion_to_prosody(r)
    return {
        "label": r.label,
        "raw_label": r.raw_label,
        "confidence": r.confidence,
        "intensity": r.intensity,
        "scores": r.scores,
        "prosody": format_edge_params(p),
        "ssml_break_ms": p.ssml_sentence_break_ms,
        "ssml_emphasis": p.use_emphasis,
    }


@app.get("/outputs/{name}")
def serve_output(name: str) -> FileResponse:
    safe = Path(name).name
    path = OUTPUT_DIR / safe
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(
        path,
        media_type="audio/mpeg",
        filename=safe,
        content_disposition_type="inline",
    )
