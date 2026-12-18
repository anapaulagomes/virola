"""Seeded spectral clustering shared by the pipeline and the validation notebooks.

``sklearn.cluster.spectral_clustering`` draws random numbers for the ARPACK start
vector and for the k-means label assignment, so an unseeded call returns a
different partition on every run. Every caller goes through ``spectral_labels`` so
that a re-run reproduces the stored cluster assignments.
"""

import numpy as np
from sklearn import cluster

from vir.config import SPECTRAL_CLUSTERING_SEED


def spectral_labels(
    affinity: np.ndarray, *, n_clusters: int, seed: int = SPECTRAL_CLUSTERING_SEED
) -> np.ndarray:
    """Partition a precomputed affinity matrix into ``n_clusters`` clusters.

    ``seed`` is only overridden by seed-stability analyses; the pipeline uses the default.
    """
    return cluster.spectral_clustering(affinity, n_clusters=n_clusters, random_state=seed)
