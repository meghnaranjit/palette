"""
NMF decomposition across a corpus of songs.
Fits a shared spectral basis (W) so cross-song interpolation is meaningful.
"""

import numpy as np
from sklearn.decomposition import NMF, IncrementalPCA


def fit_nmf(
    frames: np.ndarray,
    n_components: int = 32,
    **nmf_kwargs,
) -> tuple[NMF, np.ndarray]:
    """
    Fit NMF on log-magnitude frames.

    Parameters
    ----------
    frames : np.ndarray, shape (n_frames, n_bins)
    n_components : int
        Number of spectral basis vectors (shared "primaries").

    Returns
    -------
    model : fitted sklearn NMF
    H : np.ndarray, shape (n_frames, n_components)
        Activations (coordinates in basis space).
    """
    model = NMF(n_components=n_components, init="nndsvda", max_iter=2000, **nmf_kwargs)
    H = model.fit_transform(frames)
    return model, H


def transform_nmf(model: NMF, frames: np.ndarray) -> np.ndarray:
    """Project new frames onto a fitted NMF basis."""
    return model.transform(frames)


def reconstruct_spectrum(model: NMF, activation: np.ndarray) -> np.ndarray:
    """
    Reconstruct a log-magnitude spectrum from an NMF activation vector.

    Parameters
    ----------
    activation : np.ndarray, shape (n_components,)

    Returns
    -------
    log_spectrum : np.ndarray, shape (n_bins,)
    """
    return activation @ model.components_
