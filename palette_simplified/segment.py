"""
Audio loading and segmentation via MFCC-based changepoint detection (ruptures).
Also computes perceptually-meaningful colors: similar timbres → similar hues.
"""

from __future__ import annotations

import numpy as np
import librosa
import ruptures as rpt
from dataclasses import dataclass
from pathlib import Path
from sklearn.decomposition import PCA


@dataclass
class Segment:
    start: int          # sample index
    end: int            # sample index
    label: str
    color: tuple        # RGB uint8 tuple, derived from timbral similarity


def load_audio(path: str | Path, sr: int = 44100) -> tuple[np.ndarray, int]:
    audio, sr_out = librosa.load(str(path), sr=sr, mono=True)
    return audio, int(sr_out)


_PALETTE = [
    (0x7a, 0x15, 0x00),   # 7a1500  deep red
    (0x3d, 0x00, 0x66),   # 3d0066  deep purple
    (0x0a, 0x16, 0x28),   # 0a1628  midnight blue
    (0xe8, 0x6a, 0x00),   # e86a00  amber
    (0xd6, 0x3a, 0xf9),   # d63af9  magenta
    (0x3d, 0x52, 0xd5),   # 3d52d5  indigo
    (0xff, 0xd7, 0x00),   # ffd700  gold
    (0xff, 0x9e, 0xb5),   # ff9eb5  rose gold
    (0xc3, 0xb1, 0xe1),   # c3b1e1  pale violet
]


# 3×3 colour grid for bilinear timbral mapping — "Deep Field" palette.
# Rows = PC2 (bottom → top), Columns = PC1 (left → right).
# Moving along either PCA axis produces genuine hue change, not just brightness.
#
#           t1=0           t1=0.5          t1=1
# t2=1   gold(6)       rose gold(7)    pale violet(8)
# t2=0.5 amber(3)      magenta(4)      indigo(5)
# t2=0   deep red(0)   deep purple(1)  midnight blue(2)
_PALETTE_GRID = [
    [_PALETTE[0], _PALETTE[1], _PALETTE[2]],  # t2=0  dark row
    [_PALETTE[3], _PALETTE[4], _PALETTE[5]],  # t2=0.5 mid row
    [_PALETTE[6], _PALETTE[7], _PALETTE[8]],  # t2=1  bright row
]


def _bilinear_color(t1: float, t2: float) -> tuple:
    """Bilinear interpolation through the 3×3 palette grid."""
    grid = _PALETTE_GRID
    rows, cols = len(grid) - 1, len(grid[0]) - 1   # both = 2
    r = t2 * rows
    c = t1 * cols
    r0, c0 = int(r), int(c)
    r1, c1 = min(r0 + 1, rows), min(c0 + 1, cols)
    fr, fc = r - r0, c - c0
    result = []
    for j in range(3):
        v = (grid[r0][c0][j] * (1 - fr) * (1 - fc) +
             grid[r1][c0][j] * fr       * (1 - fc) +
             grid[r0][c1][j] * (1 - fr) * fc       +
             grid[r1][c1][j] * fr       * fc)
        result.append(min(255, max(0, int(v))))
    return tuple(result)


def _timbral_colors(mean_mfccs: np.ndarray) -> list[tuple]:
    """
    Map (n_segments, n_mfcc) → list of RGB tuples.

    PCA to 2D: PC1 and PC2 both drive distinct hue dimensions via bilinear
    interpolation through a 3×3 palette grid.  Similar timbres → similar
    colours; colour varies genuinely across both scatter-plot axes.
    """
    n = len(mean_mfccs)
    if n == 1:
        return [_bilinear_color(0.5, 0.5)]

    n_components = 1 if n == 2 else 2
    coords = PCA(n_components=n_components).fit_transform(mean_mfccs)

    def _norm(v: np.ndarray) -> np.ndarray:
        lo, hi = v.min(), v.max()
        return (v - lo) / (hi - lo + 1e-8)

    t1 = _norm(coords[:, 0])
    t2 = _norm(coords[:, 1]) if n_components == 2 else np.full(n, 0.5)

    return [_bilinear_color(t1[i], t2[i]) for i in range(n)]


def segment_audio(
    audio: np.ndarray,
    sr: int,
    pen: float = 10.0,
    hop_length: int = 512,
    n_mfcc: int = 13,
) -> list[Segment]:
    """
    Detect structural boundaries using MFCC changepoint detection.
    pen controls granularity: higher → fewer segments.
    """
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)

    algo = rpt.Pelt(model="rbf").fit(mfcc.T)
    breakpoints = algo.predict(pen=pen)   # last entry is always len(mfcc.T)

    # Convert frame indices → sample indices; clamp to audio length
    bp_samples = [0]
    for bp in breakpoints[:-1]:
        bp_samples.append(min(int(bp * hop_length), len(audio)))
    bp_samples.append(len(audio))

    # Compute mean MFCC per segment for coloring
    mean_mfccs = []
    for start_s, end_s in zip(bp_samples[:-1], bp_samples[1:]):
        f0 = start_s // hop_length
        f1 = end_s // hop_length
        f1 = max(f0 + 1, min(f1, mfcc.shape[1]))
        mean_mfccs.append(mfcc[:, f0:f1].mean(axis=1))

    colors = _timbral_colors(np.array(mean_mfccs))

    segments = []
    for i, (start_s, end_s) in enumerate(zip(bp_samples[:-1], bp_samples[1:])):
        segments.append(Segment(
            start=start_s,
            end=end_s,
            label=f"seg {i + 1}",
            color=colors[i],
        ))

    return segments
