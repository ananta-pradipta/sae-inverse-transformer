"""Representation baselines for comparison with the sparse autoencoder.

Raw neurons need no fitting. Principal component analysis (PCA) is fitted on
training activation rows only. The dense autoencoder control reuses
``TopKSAE`` with ``k=None`` and is trained in ``train_sae``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PCA:
    """Training-centred PCA.

    Attributes:
        mean: Training mean, shape [d].
        components: Principal axes as rows, shape [d, d], by decreasing variance.
        explained: Variance explained by each component on the training rows.
    """

    mean: np.ndarray
    components: np.ndarray
    explained: np.ndarray

    @classmethod
    def fit(cls, rows: np.ndarray) -> "PCA":
        """Fit on training activation rows of shape [n, d]."""
        mean = rows.mean(axis=0)
        cov = np.cov((rows - mean).astype(np.float64), rowvar=False)
        values, vectors = np.linalg.eigh(cov)
        order = np.argsort(values)[::-1]
        vectors = vectors[:, order]
        # Fix the sign of each axis deterministically (largest loading positive).
        signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(vectors.shape[1])])
        signs[signs == 0] = 1.0
        return cls(mean=mean.astype(np.float32),
                   components=(vectors * signs).T.astype(np.float32),
                   explained=values[order].astype(np.float64))

    def transform(self, h: np.ndarray) -> np.ndarray:
        """Project activations [..., d] onto all components."""
        return (h - self.mean) @ self.components.T

    def reconstruct(self, h: np.ndarray, q: int) -> np.ndarray:
        """Reconstruct activations from the first ``q`` components."""
        scores = (h - self.mean) @ self.components[:q].T
        return scores @ self.components[:q] + self.mean


def reconstruction_r2(h: np.ndarray, h_hat: np.ndarray, train_mean: np.ndarray) -> float:
    """Reconstruction R^2 relative to the training mean of the site.

    1 - sum((h - h_hat)^2) / sum((h - mu_train)^2), with the same denominator
    for every representation at a site. Negative values are reported as is.
    """
    num = float(((h - h_hat) ** 2).sum())
    den = float(((h - train_mean) ** 2).sum())
    return 1.0 - num / den
