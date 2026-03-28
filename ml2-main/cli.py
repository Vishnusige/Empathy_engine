#!/usr/bin/env python3
"""Command-line interface for empathic TTS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from empathy_engine.emotion import analyze_text
from empathy_engine.mapper import emotion_to_prosody, format_edge_params
from empathy_engine.pipeline import synthesize_empathic_speech
from empathy_engine.tts_service import DEFAULT_VOICE


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Empathy Engine — emotion-aware TTS (edge-tts + transformers + VADER).",
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to speak. If omitted, you are prompted interactively.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output.mp3",
        help="Output audio path (.mp3). Default: output.mp3",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_VOICE,
        help=f"edge-tts voice id. Default: {DEFAULT_VOICE}",
    )
    parser.add_argument(
        "--no-ssml",
        action="store_true",
        help="Disable SSML sentence breaks and emphasis.",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Print emotion JSON only; do not synthesize audio.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON (with --analyze-only or after synthesis).",
    )
    args = parser.parse_args()

    text = (args.text or "").strip()
    if not text:
        try:
            text = input("Enter text to synthesize: ").strip()
        except EOFError:
            print("No text provided.", file=sys.stderr)
            return 1

    if not text:
        print("No text provided.", file=sys.stderr)
        return 1

    result = analyze_text(text)
    profile = emotion_to_prosody(result)
    params = format_edge_params(profile)

    if args.analyze_only:
        payload = {
            "label": result.label,
            "raw_label": result.raw_label,
            "confidence": result.confidence,
            "intensity": result.intensity,
            "scores": result.scores,
            "prosody": params,
            "ssml_break_ms": profile.ssml_sentence_break_ms,
            "ssml_emphasis": profile.use_emphasis,
        }
        print(json.dumps(payload, indent=2 if sys.stdout.isatty() else None))
        return 0

    out = Path(args.output)
    syn, used, _ssml_flag = synthesize_empathic_speech(
        text,
        out,
        voice=args.voice,
        use_ssml=not args.no_ssml,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "written": str(out.resolve()),
                    "label": syn.label,
                    "raw_label": syn.raw_label,
                    "confidence": syn.confidence,
                    "intensity": syn.intensity,
                    "prosody": used,
                },
                indent=2 if sys.stdout.isatty() else None,
            )
        )
    else:
        print(f"Wrote {out.resolve()}")
        print(
            f"Emotion: {syn.label} (model: {syn.raw_label}, "
            f"confidence={syn.confidence:.2f}, intensity={syn.intensity:.2f})"
        )
        print(f"Prosody: rate={used['rate']}, pitch={used['pitch']}, volume={used['volume']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
