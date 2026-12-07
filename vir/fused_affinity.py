"""Persist the SNF fused affinity matrix of a run.

Spectral clustering is the only random step after fusion, so keeping the fused
matrix lets the partition be re-cut (other seeds, other K) without recomputing the
views or the fusion.
"""

from pathlib import Path

import numpy as np


def fused_affinity_path(directory: Path, *, run_id: int) -> Path:
    return directory / f"run_{run_id}_fused_affinity.npz"


def save_fused_affinity(path: Path, *, affinity: np.ndarray, terminology_ids: list[int]) -> None:
    """Write ``affinity`` with the terminology id of each row, in row order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, affinity=affinity, terminology_ids=np.asarray(terminology_ids))


def load_fused_affinity(path: Path) -> tuple[np.ndarray, list[int]]:
    with np.load(path) as stored:
        return stored["affinity"], stored["terminology_ids"].tolist()
