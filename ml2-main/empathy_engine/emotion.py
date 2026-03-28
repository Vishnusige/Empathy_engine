"""Detect fine-grained emotion and an intensity score from text."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Seven-way English emotion + neutral (j-hartmann distil-RoBERTa).
_MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"

_LABEL_ALIASES = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "concerned",
    "joy": "joy",
    "neutral": "neutral",
    "sadness": "sadness",
    "surprise": "surprised",
}


@dataclass(frozen=True)
class EmotionResult:
    """Outcome of emotion analysis."""

    label: str
    """Canonical label used for voice mapping (e.g. joy, concerned)."""
    raw_label: str
    """Original classifier label from the model."""
    confidence: float
    """Softmax probability of the top class, in [0, 1]."""
    intensity: float
    """Blended strength in [0, 1] used to scale prosody deltas."""
    scores: dict[str, float]
    """All class probabilities keyed by raw model labels."""


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps] if s else [1.0 / len(logits)] * len(logits)


def _vader_intensity(text: str) -> float:
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        return 0.0
    analyzer = SentimentIntensityAnalyzer()
    scores = analyzer.polarity_scores(text)
    compound = abs(scores["compound"])
    return min(1.0, 0.55 * compound + 0.45 * max(scores["pos"], scores["neg"]))


def _heuristic_inquisitive(text: str, top_raw: str, probs: dict[str, float]) -> str:
    """Promote question-like text to an inquisitive voice profile."""
    t = text.strip()
    if not t:
        return "neutral"
    if "?" not in t:
        return _LABEL_ALIASES.get(top_raw, "neutral")

    # Uncertain neutral + question → curious, not flat.
    if top_raw == "neutral" and probs.get("neutral", 0) < 0.62:
        return "inquisitive"
    if top_raw == "surprise" and probs.get("surprise", 0) < 0.5:
        return "inquisitive"
    if max(probs.values()) < 0.42:
        return "inquisitive"
    if top_raw in {"fear", "neutral"} and "?" in t:
        return "inquisitive"
    return _LABEL_ALIASES.get(top_raw, "neutral")


class EmotionAnalyzer:
    """Lazy-loading transformer pipeline + VADER for intensity."""

    def __init__(self) -> None:
        self._pipe: Any = None

    def _ensure_pipe(self) -> Any:
        if self._pipe is not None:
            return self._pipe
        from transformers import pipeline

        self._pipe = pipeline(
            "text-classification",
            model=_MODEL_ID,
            top_k=None,
            truncation=True,
        )
        return self._pipe

    def analyze(self, text: str) -> EmotionResult:
        clean = (text or "").strip()
        if not clean:
            return EmotionResult(
                label="neutral",
                raw_label="neutral",
                confidence=1.0,
                intensity=0.0,
                scores={"neutral": 1.0},
            )

        pipe = self._ensure_pipe()
        raw_out = pipe(clean)
        outputs = raw_out[0] if raw_out and isinstance(raw_out[0], list) else raw_out
        labels = [str(o["label"]).lower() for o in outputs]
        raw_scores = [float(o["score"]) for o in outputs]
        if max(raw_scores) > 1.0 + 1e-6:
            probs = _softmax(raw_scores)
        else:
            total = sum(raw_scores) or 1.0
            probs = [s / total for s in raw_scores]
        ranked = sorted(zip(labels, probs), key=lambda x: -x[1])
        raw_top, conf = ranked[0]
        scores = dict(zip(labels, probs))

        if conf < 0.35:
            canonical = "neutral"
        else:
            canonical = _heuristic_inquisitive(clean, raw_top, scores)

        if canonical == "inquisitive":
            conf = min(1.0, conf + 0.06)

        vader = _vader_intensity(clean)
        intensity = min(1.0, 0.55 * conf + 0.45 * vader)

        return EmotionResult(
            label=canonical,
            raw_label=raw_top,
            confidence=float(conf),
            intensity=float(intensity),
            scores={k: float(v) for k, v in scores.items()},
        )


_DEFAULT_ANALYZER: EmotionAnalyzer | None = None


def get_default_analyzer() -> EmotionAnalyzer:
    global _DEFAULT_ANALYZER
    if _DEFAULT_ANALYZER is None:
        _DEFAULT_ANALYZER = EmotionAnalyzer()
    return _DEFAULT_ANALYZER


def analyze_text(text: str) -> EmotionResult:
    return get_default_analyzer().analyze(text)
