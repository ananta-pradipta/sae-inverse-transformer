"""Artifact paths and the held-out test lock.

Every read of a test-split artifact goes through :class:`Store`, which refuses
unless the store was explicitly unlocked. Selection code always receives a
locked store, so no selection path can read test data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data import Prepared


class TestLockedError(RuntimeError):
    """Raised when locked code requests held-out test data."""

    __test__ = False  # not a pytest test class


class Store:
    """Resolve artifact paths for one run and guard the test split.

    Args:
        run_dir: Run output directory (``outputs/<run_name>``).
        processed_dir: Directory holding the prepared dataset.
        unlocked: Whether test-split access is permitted.
        artefact_dir: Directory holding forecaster checkpoints, activations,
            and autoencoders; defaults to ``run_dir``. A run that reuses the
            frozen models of an earlier run points here to that run.
    """

    def __init__(self, run_dir: str | Path, processed_dir: str | Path, unlocked: bool = False,
                 artefact_dir: str | Path | None = None) -> None:
        self.run_dir, self.processed_dir = Path(run_dir), Path(processed_dir)
        self.artefact_dir = Path(artefact_dir) if artefact_dir else self.run_dir
        self.unlocked = unlocked

    def _guard(self, split: str) -> None:
        if split == "test" and not self.unlocked:
            raise TestLockedError("Held-out test data are locked; run the test stage with --unlock-test.")

    def origins(self, prep: Prepared, split: str) -> np.ndarray:
        """Return forecast-origin indices for a split (guarded)."""
        self._guard(split)
        return prep.origins[split]

    def ckpt(self, kind: str, seed: int) -> Path:
        """Forecaster checkpoint path."""
        return self.artefact_dir / "checkpoints" / f"forecaster_{kind}_seed{seed}.pt"

    def act_path(self, kind: str, seed: int, site: str, split: str) -> Path:
        """Activation cache path (guarded for the test split)."""
        self._guard(split)
        return self.artefact_dir / "activations" / f"{kind}_seed{seed}" / f"{site}__{split}.npy"

    def load_act(self, kind: str, seed: int, site: str, split: str) -> np.ndarray:
        """Load cached activations of shape [T_split, N, d] (guarded)."""
        return np.load(self.act_path(kind, seed, site, split))

    def sae_path(self, kind: str, seed: int, site: str, tag: str) -> Path:
        """Sparse or dense autoencoder checkpoint path; ``tag`` is ``k8`` or ``dense``."""
        return self.artefact_dir / "checkpoints" / "sae" / f"{kind}_seed{seed}" / f"{site}__{tag}.pt"

    def pca_path(self, kind: str, seed: int, site: str) -> Path:
        """PCA parameter path."""
        return self.artefact_dir / "checkpoints" / "sae" / f"{kind}_seed{seed}" / f"{site}__pca.npz"

    def table(self, name: str) -> Path:
        """Path of a CSV table under ``tables/``."""
        path = self.run_dir / "tables" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def selection_dir(self) -> Path:
        """Directory holding the feature-selection manifest and frozen controls."""
        path = self.run_dir / "selection"
        path.mkdir(parents=True, exist_ok=True)
        return path
