"""
Corpus: manages a collection of songs, their frames, NMF activations,
and 2D embedding coordinates. Provides nearest-neighbour lookup.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from scipy.spatial import KDTree

from .analysis import extract_frames, load_audio, FFT_SIZE, HOP_SIZE
from .decompose import fit_nmf, transform_nmf, reconstruct_spectrum, NMF
from .embed import fit_umap, UMAP


@dataclass
class Corpus:
    fft_size: int = FFT_SIZE
    hop_size: int = HOP_SIZE
    n_components: int = 32

    # populated after add_songs()
    song_labels: list[str] = field(default_factory=list)
    song_frame_offsets: list[int] = field(default_factory=list)  # global frame idx where each song starts
    audios: list[np.ndarray] = field(default_factory=list)       # raw audio per song
    frame_song_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    frame_rms: np.ndarray = field(default_factory=lambda: np.array([]))  # RMS amplitude per frame

    # populated after build()
    log_frames: np.ndarray | None = None
    activations: np.ndarray | None = None
    embedding: np.ndarray | None = None
    nmf: NMF | None = None
    umap: UMAP | None = None
    _kdtree: KDTree | None = None

    def add_songs(self, paths: list[str | Path], sr: int = 44100) -> None:
        all_frames = []
        all_rms = []
        song_ids = []

        for path in paths:
            label = Path(path).stem
            self.song_labels.append(label)
            idx = len(self.song_labels) - 1
            self.song_frame_offsets.append(sum(len(f) for f in all_frames))

            audio, _ = load_audio(str(path), sr=sr)
            self.audios.append(audio)

            frames = extract_frames(audio, sr, self.fft_size, self.hop_size)
            all_frames.append(frames)
            song_ids.append(np.full(len(frames), idx, dtype=int))

            # RMS per frame from log-magnitude (expm1 back to linear)
            mag = np.expm1(frames)
            rms = np.sqrt((mag ** 2).mean(axis=1))
            all_rms.append(rms)

            print(f"  loaded {label}: {len(frames)} frames")

        self.log_frames = np.vstack(all_frames)
        self.frame_song_ids = np.concatenate(song_ids)
        self.frame_rms = np.concatenate(all_rms)

    def build(self) -> None:
        assert self.log_frames is not None, "Call add_songs() first."
        print(f"Fitting NMF (k={self.n_components}) on {len(self.log_frames)} frames...")
        self.nmf, self.activations = fit_nmf(self.log_frames, self.n_components)
        print("Fitting UMAP...")
        self.umap, self.embedding = fit_umap(self.activations)
        self._kdtree = KDTree(self.embedding)
        print("Corpus ready.")

    def query(self, point: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
        assert self._kdtree is not None, "Call build() first."
        return self._kdtree.query(point, k=k)

    def interpolated_spectrum(self, point: np.ndarray, k: int = 8) -> np.ndarray:
        distances, indices = self.query(point, k=k)
        weights = 1.0 / np.maximum(distances, 1e-6)
        weights /= weights.sum()
        activation = (weights[:, np.newaxis] * self.activations[indices]).sum(axis=0)
        return reconstruct_spectrum(self.nmf, activation)

    def frame_to_sample(self, global_frame_idx: int) -> tuple[np.ndarray, int]:
        """Return (audio_array, sample_offset) for a given global frame index."""
        song_id = int(self.frame_song_ids[global_frame_idx])
        local_frame = global_frame_idx - self.song_frame_offsets[song_id]
        sample = local_frame * self.hop_size
        return self.audios[song_id], sample

    def save(self, path: str | Path) -> None:
        import pickle
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "Corpus":
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)
