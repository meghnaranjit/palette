"""
2D embedding of NMF activations via UMAP.
"""

import numpy as np
from umap import UMAP


def fit_umap(
    activations: np.ndarray,
    n_neighbors: int = 30,
    min_dist: float = 0.05,
    metric: str = "cosine",
) -> tuple[UMAP, np.ndarray]:
    """
    Fit UMAP on NMF activation matrix.

    Returns
    -------
    model : fitted UMAP
    embedding : np.ndarray, shape (n_frames, 2)
    """
    model = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
    )
    embedding = model.fit_transform(activations)
    return model, embedding


def transform_umap(model: UMAP, activations: np.ndarray) -> np.ndarray:
    return model.transform(activations)
