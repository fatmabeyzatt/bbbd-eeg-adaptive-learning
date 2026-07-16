"""RBF subset dengesi ve resource guard testleri."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bbbd_eeg.rbf_benchmark import run_rbf_scaling_benchmark, time_spread_subset_indices


def _metadata(participants: int = 6, windows_per_condition: int = 20) -> pd.DataFrame:
    rows = []
    for participant_index in range(participants):
        participant = f"p{participant_index}"
        for condition in ("attentive", "distracted_dual_task"):
            for index in range(windows_per_condition):
                rows.append({
                    "participant_key": participant, "condition": condition,
                    "start_sample": index * 256, "window_id": f"{participant}|{condition}|{index}",
                })
    return pd.DataFrame(rows)


def test_time_spread_subset_is_deterministic_balanced_and_not_first_n() -> None:
    metadata = _metadata(participants=2, windows_per_condition=25)
    first = time_spread_subset_indices(metadata, 20, 77)
    second = time_spread_subset_indices(metadata, 20, 77)
    assert np.array_equal(first, second)
    selected = metadata.iloc[first]
    assert selected.groupby(["participant_key", "condition"]).size().nunique() == 1
    assert selected.start_sample.max() == metadata.start_sample.max()
    assert set(first) != set(range(20))


def test_rbf_train_validation_participants_are_disjoint_and_guard_is_reported() -> None:
    metadata = _metadata()
    rng = np.random.default_rng(2)
    x = rng.normal(size=(len(metadata), 4))
    y = (metadata.condition == "distracted_dual_task").astype(np.int8).to_numpy()
    assignments = pd.DataFrame({
        "outer_fold": [0] * 6, "participant_key": [f"p{i}" for i in range(6)],
        "inner_fold": [0, 0, 1, 1, 2, 2],
    })
    settings = {
        "outer_fold": 0, "inner_fold": 0, "train_sizes": [40, 80],
        "validation_max_rows": 30, "C": 1.0, "gamma": "scale", "probability": False,
        "class_weight": None, "cache_size_mb": 64, "max_fit_seconds": -1,
        "max_rss_bytes": 2**63 - 1, "subset_seed": 9,
    }
    result = run_rbf_scaling_benchmark(x, y, metadata, assignments, settings, 42)
    assert result.iloc[0].status == "COMPLETED"
    assert result.iloc[0].participant_overlap_count == 0
    assert result.iloc[1].status == "RESOURCE_GUARD"
    assert result.iloc[1].resource_guard_reason == "fit_time_exceeded"
