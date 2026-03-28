"""Pacing and emphasis cues compatible with edge-tts."""

from __future__ import annotations

import re

# edge-tts always runs input through xml.sax.saxutils.escape() and wraps it in mkssml()
# (see edge_tts.communicate). Passing our own <speak> / <break> SSML therefore turns tags
# into literal text ("&lt;speak&gt;…"), which often yields silence or noise. We approximate
# SSML-style pauses using plain text; Microsoft still applies real SSML internally via mkssml
# using the rate / pitch / volume we pass to Communicate.


def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p for p in parts if p]


def prepare_tts_plain_text(
    text: str,
    *,
    break_ms: int,
    emphasize_last: bool,
) -> str:
    """
    Add line gaps between sentences (longer gaps when break_ms is large).
    Optional light emphasis on the last sentence using a lead-in dash.
    """
    t = text.strip()
    if not t:
        return t

    chunks = _split_sentences(t) or [t]
    pieces = list(chunks)

    if emphasize_last and pieces and len(pieces[-1]) > 3:
        pieces[-1] = "— " + pieces[-1]

    if len(pieces) <= 1:
        return pieces[0]

    if break_ms >= 170:
        gap = "\n\n\n"
    elif break_ms >= 110:
        gap = "\n\n"
    else:
        gap = "\n"

    return gap.join(pieces)
