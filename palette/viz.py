"""
Interactive 2D palette visualization using Bokeh.
Color encodes timbral properties: hue = spectral centroid, brightness = loudness.
"""

import numpy as np
import librosa
from bokeh.plotting import figure, show
from bokeh.models import ColumnDataSource, HoverTool, ColorBar
from bokeh.transform import linear_cmap
from bokeh.palettes import Turbo256
from bokeh.io import output_notebook, output_file

from .corpus import Corpus


def _timbral_colors(corpus: Corpus) -> np.ndarray:
    """
    Compute per-frame spectral centroid (normalized 0–1) for color mapping.
    Uses the log-magnitude frames directly.
    """
    freqs = np.fft.rfftfreq(corpus.fft_size, d=1.0 / 44100)
    mag = np.expm1(corpus.log_frames)  # back to linear magnitude
    # spectral centroid per frame
    centroid = np.sum(freqs[np.newaxis, :] * mag, axis=1) / (np.sum(mag, axis=1) + 1e-8)
    # normalise to 0–1
    centroid_norm = (centroid - centroid.min()) / (centroid.max() - centroid.min() + 1e-8)
    return centroid_norm


def build_palette_plot(corpus: Corpus, output: str = "palette.html") -> figure:
    """
    Build an interactive Bokeh scatter plot of the corpus embedding.

    Parameters
    ----------
    output : str
        HTML file path for standalone output.
    """
    assert corpus.embedding is not None, "Corpus not built yet."

    centroid_norm = _timbral_colors(corpus)
    song_names = [corpus.song_labels[i] for i in corpus.frame_song_ids]

    source = ColumnDataSource(dict(
        x=corpus.embedding[:, 0],
        y=corpus.embedding[:, 1],
        centroid=centroid_norm,
        song=song_names,
        frame_idx=np.arange(len(corpus.embedding)),
    ))

    mapper = linear_cmap(
        field_name="centroid",
        palette=Turbo256,
        low=0.0,
        high=1.0,
    )

    p = figure(
        title="Sound Palette",
        width=900,
        height=700,
        tools="pan,wheel_zoom,box_zoom,reset,tap",
        tooltips=[("song", "@song"), ("frame", "@frame_idx"), ("centroid", "@centroid{0.3f}")],
    )

    p.scatter(
        "x", "y",
        source=source,
        color=mapper,
        size=4,
        alpha=0.7,
        line_color=None,
    )

    p.xaxis.axis_label = "UMAP 1"
    p.yaxis.axis_label = "UMAP 2"
    p.background_fill_color = "#111111"
    p.grid.grid_line_color = "#222222"

    output_file(output)
    return p


def show_palette(corpus: Corpus, output: str = "palette.html") -> None:
    p = build_palette_plot(corpus, output)
    show(p)
