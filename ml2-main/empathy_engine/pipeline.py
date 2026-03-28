"""High-level API used by CLI and HTTP layer."""

from __future__ import annotations

from pathlib import Path

from empathy_engine.emotion import EmotionResult
from empathy_engine.tts_service import synthesize_to_file


def synthesize_empathic_speech(
    text: str,
    output_path: str | Path,
    *,
    voice: str | None = None,
    use_ssml: bool = True,
) -> tuple[EmotionResult, dict[str, str], bool]:
    from empathy_engine.tts_service import DEFAULT_VOICE

    return synthesize_to_file(
        text,
        output_path,
        voice=voice or DEFAULT_VOICE,
        use_ssml=use_ssml,
    )
