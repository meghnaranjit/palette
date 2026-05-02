#!/usr/bin/env python3
"""
palette CLI

Usage:
    python -m palette.cli build --songs a.wav b.wav --out corpus.pkl
    python -m palette.cli run   --corpus corpus.pkl
    python -m palette.cli show  --corpus corpus.pkl
    python -m palette.cli synth --corpus corpus.pkl --x 2.3 --y -1.1 --out grain.wav
"""

import argparse
import numpy as np
import soundfile as sf

from .corpus import Corpus
from .grain import synthesize_texture
from .viz import show_palette


def cmd_build(args):
    corpus = Corpus(n_components=args.components)
    print(f"Loading {len(args.songs)} song(s)...")
    corpus.add_songs(args.songs)
    corpus.build()
    corpus.save(args.out)
    print(f"Saved corpus to {args.out}")


def cmd_run(args):
    from .app import PaletteApp
    corpus = Corpus.load(args.corpus)
    PaletteApp(corpus, k=args.k).run()


def cmd_show(args):
    corpus = Corpus.load(args.corpus)
    show_palette(corpus, output=args.out)


def cmd_synth(args):
    corpus = Corpus.load(args.corpus)
    point = np.array([args.x, args.y])
    log_spectrum = corpus.interpolated_spectrum(point, k=args.k)
    audio = synthesize_texture(
        log_spectrum,
        fft_size=corpus.fft_size,
        duration_sec=args.duration,
        sr=44100,
        scatter=args.scatter,
    )
    sf.write(args.out, audio, 44100)
    print(f"Wrote {args.out}")


def main():
    parser = argparse.ArgumentParser(prog="palette")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build")
    p_build.add_argument("--songs", nargs="+", required=True)
    p_build.add_argument("--out", default="corpus.pkl")
    p_build.add_argument("--components", type=int, default=32)

    p_run = sub.add_parser("run")
    p_run.add_argument("--corpus", default="corpus.pkl")
    p_run.add_argument("--k", type=int, default=8)

    p_show = sub.add_parser("show")
    p_show.add_argument("--corpus", default="corpus.pkl")
    p_show.add_argument("--out", default="palette.html")

    p_synth = sub.add_parser("synth")
    p_synth.add_argument("--corpus", default="corpus.pkl")
    p_synth.add_argument("--x", type=float, required=True)
    p_synth.add_argument("--y", type=float, required=True)
    p_synth.add_argument("--k", type=int, default=8)
    p_synth.add_argument("--duration", type=float, default=2.0)
    p_synth.add_argument("--scatter", type=float, default=0.1)
    p_synth.add_argument("--out", default="grain.wav")

    args = parser.parse_args()
    {"build": cmd_build, "run": cmd_run, "show": cmd_show, "synth": cmd_synth}[args.cmd](args)


if __name__ == "__main__":
    main()
