"""Map detected emotion + intensity to TTS prosody parameters."""

from __future__ import annotations

from dataclasses import dataclass

from empathy_engine.emotion import EmotionResult


@dataclass(frozen=True)
class ProsodyProfile:
    """Relative adjustments for edge-tts (rate/pitch/volume)."""

    rate_percent: float
    pitch_hz: float
    volume_percent: float
    ssml_sentence_break_ms: int
    use_emphasis: bool


# Baseline = neutral delivery. Deltas scale linearly with intensity in [0, 1].
_BASE = ProsodyProfile(
    rate_percent=0.0,
    pitch_hz=0.0,
    volume_percent=0.0,
    ssml_sentence_break_ms=80,
    use_emphasis=False,
)

# Per-emotion target deltas at intensity=1.0 (clamped in apply).
_EMOTION_TARGETS: dict[str, ProsodyProfile] = {
    "joy": ProsodyProfile(
        rate_percent=22.0,
        pitch_hz=8.0,
        volume_percent=12.0,
        ssml_sentence_break_ms=60,
        use_emphasis=True,
    ),
    "surprised": ProsodyProfile(
        rate_percent=12.0,
        pitch_hz=14.0,
        volume_percent=8.0,
        ssml_sentence_break_ms=120,
        use_emphasis=True,
    ),
    "inquisitive": ProsodyProfile(
        rate_percent=4.0,
        pitch_hz=6.0,
        volume_percent=2.0,
        ssml_sentence_break_ms=140,
        use_emphasis=False,
    ),
    "anger": ProsodyProfile(
        rate_percent=18.0,
        pitch_hz=-4.0,
        volume_percent=18.0,
        ssml_sentence_break_ms=40,
        use_emphasis=True,
    ),
    "disgust": ProsodyProfile(
        rate_percent=-8.0,
        pitch_hz=-6.0,
        volume_percent=-6.0,
        ssml_sentence_break_ms=100,
        use_emphasis=False,
    ),
    "sadness": ProsodyProfile(
        rate_percent=-18.0,
        pitch_hz=-10.0,
        volume_percent=-10.0,
        ssml_sentence_break_ms=200,
        use_emphasis=False,
    ),
    "concerned": ProsodyProfile(
        rate_percent=-6.0,
        pitch_hz=-3.0,
        volume_percent=-4.0,
        ssml_sentence_break_ms=160,
        use_emphasis=False,
    ),
    "neutral": ProsodyProfile(
        rate_percent=0.0,
        pitch_hz=0.0,
        volume_percent=0.0,
        ssml_sentence_break_ms=90,
        use_emphasis=False,
    ),
}


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _clamp_profile(p: ProsodyProfile) -> ProsodyProfile:
    """Keep edge-tts arguments within typical service limits."""
    return ProsodyProfile(
        rate_percent=max(-45.0, min(45.0, p.rate_percent)),
        pitch_hz=max(-18.0, min(18.0, p.pitch_hz)),
        # Edge volume below 0% can be effectively inaudible; keep "quieter" via rate/pitch.
        volume_percent=max(0.0, min(25.0, p.volume_percent)),
        ssml_sentence_break_ms=max(40, min(400, p.ssml_sentence_break_ms)),
        use_emphasis=p.use_emphasis,
    )


def emotion_to_prosody(result: EmotionResult) -> ProsodyProfile:
    """Blend neutral baseline with emotion targets using intensity."""
    target = _EMOTION_TARGETS.get(result.label, _EMOTION_TARGETS["neutral"])
    t = max(0.0, min(1.0, result.intensity))

    blended = ProsodyProfile(
        rate_percent=_lerp(_BASE.rate_percent, target.rate_percent, t),
        pitch_hz=_lerp(_BASE.pitch_hz, target.pitch_hz, t),
        volume_percent=_lerp(_BASE.volume_percent, target.volume_percent, t),
        ssml_sentence_break_ms=int(
            round(_lerp(_BASE.ssml_sentence_break_ms, target.ssml_sentence_break_ms, t))
        ),
        use_emphasis=target.use_emphasis and t >= 0.35,
    )
    return _clamp_profile(blended)


def format_edge_params(profile: ProsodyProfile) -> dict[str, str]:
    """Build edge-tts keyword arguments (+/- percent / Hz)."""

    def fmt_pct(x: float) -> str:
        v = int(round(x))
        sign = "+" if v >= 0 else "-"
        return f"{sign}{abs(v)}%"

    def fmt_hz(x: float) -> str:
        v = int(round(x))
        sign = "+" if v >= 0 else "-"
        return f"{sign}{abs(v)}Hz"

    return {
        "rate": fmt_pct(profile.rate_percent),
        "pitch": fmt_hz(profile.pitch_hz),
        "volume": fmt_pct(profile.volume_percent),
    }
