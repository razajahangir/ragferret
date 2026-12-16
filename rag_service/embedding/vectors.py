"""Small numpy helpers shared by the embedders."""

from __future__ import annotations

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def cls_pool(hidden: np.ndarray) -> np.ndarray:
    """BGE-M3 dense vectors are the [CLS] (first) token of the last hidden state.

    A model that already returns pooled (batch, dim) vectors is passed through unchanged.
    """
    return hidden if hidden.ndim == 2 else hidden[:, 0, :]
