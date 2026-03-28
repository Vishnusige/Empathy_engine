"""Async TTS via edge-tts with emotion-tuned prosody."""

from __future__ import annotations

import asyncio
from pathlib import Path

import edge_tts
from edge_tts.communicate import remove_incompatible_characters

from empathy_engine.emotion import EmotionResult, analyze_text
from empathy_engine.mapper import emotion_to_prosody, format_edge_params
from empathy_engine.ssml import prepare_tts_plain_text

DEFAULT_VOICE = "en-US-AvaNeural"

_MIN_AUDIO_BYTES = 512


async def _synthesize_async(
    text: str,
    *,
    output_path: Path,
    emotion: EmotionResult | None = None,
    voice: str = DEFAULT_VOICE,
    use_ssml: bool = True,
) -> tuple[EmotionResult, dict[str, str], str]:
    """`text` is used for emotion analysis; TTS uses control-stripped text."""
    tts_text = remove_incompatible_characters(text)
    result = emotion or analyze_text(text)
    profile = emotion_to_prosody(result)
    params = format_edge_params(profile)

    if use_ssml:
        payload = prepare_tts_plain_text(
            tts_text,
            break_ms=profile.ssml_sentence_break_ms,
            emphasize_last=profile.use_emphasis,
        )
    else:
        payload = tts_text
    comm = edge_tts.Communicate(payload, voice, **params)

    await comm.save(str(output_path))
    return result, params, payload


async def _synthesize_with_fallback(
    text: str,
    output_path: Path,
    *,
    voice: str,
    use_ssml: bool,
) -> tuple[EmotionResult, dict[str, str], bool]:
    """
    Synthesize to file; retry without SSML if Edge rejects the SSML payload.
    Returns (result, prosody_params, used_ssml).
    """
    last_exc: BaseException | None = None
    for attempt_ssml in ([True, False] if use_ssml else [False]):
        try:
            res, params, _ = await _synthesize_async(
                text,
                output_path=output_path,
                voice=voice,
                use_ssml=attempt_ssml,
            )
            size = output_path.stat().st_size
            if size < _MIN_AUDIO_BYTES:
                raise RuntimeError(
                    f"TTS wrote only {size} bytes; Edge may have rejected the request."
                )
            return res, params, attempt_ssml
        except BaseException as exc:
            last_exc = exc
            if not use_ssml or not attempt_ssml:
                raise
            # SSML failed — fall back to plain text once.
            continue
    assert last_exc is not None
    raise last_exc


async def synthesize_to_file_async(
    text: str,
    output_path: str | Path,
    *,
    voice: str = DEFAULT_VOICE,
    use_ssml: bool = True,
) -> tuple[EmotionResult, dict[str, str], bool]:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return await _synthesize_with_fallback(
        text, path, voice=voice, use_ssml=use_ssml
    )


def synthesize_to_file(
    text: str,
    output_path: str | Path,
    *,
    voice: str = DEFAULT_VOICE,
    use_ssml: bool = True,
) -> tuple[EmotionResult, dict[str, str], bool]:
    """
    Run async TTS in a fresh event loop (CLI / sync callers).

    Returns (emotion_result, edge_prosody_kwargs_used, used_ssml).
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    async def _run() -> tuple[EmotionResult, dict[str, str], bool]:
        return await _synthesize_with_fallback(
            text, path, voice=voice, use_ssml=use_ssml
        )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_run())
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_run())
    finally:
        loop.close()
