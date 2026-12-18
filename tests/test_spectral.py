from pathlib import Path

import numpy as np
from sklearn import cluster

from vir.config import SPECTRAL_CLUSTERING_SEED
from vir.spectral import spectral_labels

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HELPER_MODULE = PROJECT_ROOT / "vir" / "spectral.py"


def _block_affinity(block_count: int, block_size: int, noise_seed: int) -> np.ndarray:
    generator = np.random.default_rng(noise_seed)
    size = block_count * block_size
    affinity = generator.uniform(0.0, 0.1, size=(size, size))
    for block in range(block_count):
        start = block * block_size
        affinity[start : start + block_size, start : start + block_size] += 0.9
    affinity = (affinity + affinity.T) / 2
    np.fill_diagonal(affinity, 0.0)
    return affinity


def test_seed_is_fixed():
    assert SPECTRAL_CLUSTERING_SEED == 42


def test_repeated_calls_return_identical_labels():
    affinity = _block_affinity(block_count=12, block_size=8, noise_seed=0)

    labels = [spectral_labels(affinity, n_clusters=20) for _ in range(5)]

    for repeated in labels[1:]:
        assert repeated.tolist() == labels[0].tolist()


def test_returns_one_label_per_code_within_requested_clusters():
    affinity = _block_affinity(block_count=4, block_size=5, noise_seed=1)

    labels = spectral_labels(affinity, n_clusters=4)

    assert labels.shape == (20,)
    assert set(labels.tolist()) == {0, 1, 2, 3}


def test_no_code_calls_spectral_clustering_without_the_seeded_helper():
    offenders = [
        f"{path.relative_to(PROJECT_ROOT)}:{line_number}"
        for directory in ("vir", "notebooks", "bin")
        for path in sorted((PROJECT_ROOT / directory).rglob("*.py"))
        if path != HELPER_MODULE
        for line_number, line in enumerate(path.read_text().splitlines(), start=1)
        if "spectral_clustering(" in line
    ]

    assert offenders == []


def test_explicit_seed_is_passed_to_spectral_clustering():
    affinity = _block_affinity(block_count=12, block_size=8, noise_seed=2)

    labels = spectral_labels(affinity, n_clusters=20, seed=7)

    expected = cluster.spectral_clustering(affinity, n_clusters=20, random_state=7)
    assert labels.tolist() == expected.tolist()
