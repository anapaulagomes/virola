import numpy as np

from vir.fused_affinity import (
    fused_affinity_path,
    load_fused_affinity,
    save_fused_affinity,
)


def test_path_is_named_after_the_run(tmp_path):
    assert fused_affinity_path(tmp_path, run_id=7) == tmp_path / "run_7_fused_affinity.npz"


def test_round_trip_keeps_matrix_and_code_order(tmp_path):
    affinity = np.random.default_rng(0).uniform(size=(4, 4))
    terminology_ids = [40, 10, 30, 20]
    path = fused_affinity_path(tmp_path, run_id=3)

    save_fused_affinity(path, affinity=affinity, terminology_ids=terminology_ids)
    loaded_affinity, loaded_ids = load_fused_affinity(path)

    assert loaded_affinity.dtype == affinity.dtype
    assert np.array_equal(loaded_affinity, affinity)
    assert loaded_ids == terminology_ids


def test_save_creates_missing_directory(tmp_path):
    path = fused_affinity_path(tmp_path / "clustering", run_id=1)

    save_fused_affinity(path, affinity=np.eye(2), terminology_ids=[1, 2])

    assert path.exists()
