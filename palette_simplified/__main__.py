"""
palette_simplified entry point.

Usage:
    python -m palette_simplified song.mp3
    python -m palette_simplified song.mp3 --pen 15 --sr 44100 --width 1440
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Palette Simplified — granular segment explorer"
    )
    parser.add_argument("audio", help="Path to audio file (mp3, wav, flac, …)")
    parser.add_argument(
        "--pen", type=float, default=10.0,
        help="Segmentation penalty — higher → fewer segments (default: 10)"
    )
    parser.add_argument(
        "--sr", type=int, default=44100,
        help="Sample rate (default: 44100)"
    )
    parser.add_argument(
        "--width", type=int, default=1280,
        help="Window width in pixels (default: 1280)"
    )
    args = parser.parse_args()

    from .segment import load_audio, segment_audio
    from .app import PaletteApp
    from . import cache

    print(f"Loading {args.audio}…")
    audio, sr = load_audio(args.audio, sr=args.sr)
    print(f"  {len(audio) / sr:.1f}s at {sr}Hz")

    segments = cache.load(args.audio, args.pen)
    if segments is not None:
        print(f"Loaded {len(segments)} segment(s) from cache.")
    else:
        print(f"Segmenting (pen={args.pen})…")
        segments = segment_audio(audio, sr, pen=args.pen)
        cache.save(args.audio, args.pen, segments)
        print(f"  Found {len(segments)} segment(s) — cached.")

    for seg in segments:
        dur = (seg.end - seg.start) / sr
        print(f"  {seg.label}  {seg.start / sr:.2f}s – {seg.end / sr:.2f}s  ({dur:.2f}s)")

    app = PaletteApp(audio, sr, segments, audio_path=args.audio, width=args.width, pen=args.pen)
    app.run()


if __name__ == "__main__":
    main()
