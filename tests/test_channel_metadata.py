from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from bbbd_eeg.channel_metadata import (
    assign_channel_region,
    build_channel_regions,
    find_inherited_sidecar,
    read_channels_metadata,
    validate_channel_sequences,
    write_report,
)


@pytest.mark.parametrize(
    ("channel", "region"),
    [
        ("Fp1", "frontal"),
        ("AFz", "frontal"),
        ("F3", "frontal"),
        ("FCz", "central"),
        ("C4", "central"),
        ("FT8", "temporal"),
        ("T7", "temporal"),
        ("TP8", "temporal"),
        ("CPz", "parietal"),
        ("P4", "parietal"),
        ("POz", "occipital"),
        ("O2", "occipital"),
        ("Iz", "occipital"),
    ],
)
def test_channel_prefix_region_assignment_and_midline(channel: str, region: str) -> None:
    assert assign_channel_region(channel) == region
    assert assign_channel_region(channel.swapcase()) == region


def test_overlapping_prefixes_use_specific_precedence() -> None:
    assert assign_channel_region("FC1") == "central"
    assert assign_channel_region("FT7") == "temporal"
    assert assign_channel_region("CP1") == "parietal"
    assert assign_channel_region("TP7") == "temporal"
    assert assign_channel_region("PO3") == "occipital"


def test_unassignable_channel_is_rejected() -> None:
    with pytest.raises(ValueError, match="Atanamayan"):
        assign_channel_region("EXG1")


def test_regions_contain_each_channel_exactly_once() -> None:
    names = [f"F{index}" for index in range(1, 65)]
    regions = build_channel_regions(names)
    assigned = [name for values in regions.values() for name in values]
    assert assigned == names
    assert len(set(assigned)) == 64


def test_duplicate_channel_is_rejected() -> None:
    names = [f"F{index}" for index in range(1, 64)] + ["f1"]
    with pytest.raises(ValueError, match="Tekrarlanan"):
        build_channel_regions(names)


def test_validate_64_unique_channels_and_detect_order_change() -> None:
    names = [f"F{index}" for index in range(1, 65)]
    assert validate_channel_sequences([names, list(names)]) == names
    changed = list(names)
    changed[0], changed[1] = changed[1], changed[0]
    with pytest.raises(ValueError, match="farklı kanal adı veya sırasına"):
        validate_channel_sequences([names, changed])


def test_bad_channel_metadata(tmp_path: Path) -> None:
    path = tmp_path / "sub-01_task-test_channels.tsv"
    path.write_text(
        "name\ttype\tunits\tstatus\nFz\tEEG\tuV\tgood\nCz\tEEG\tuV\tbad\n",
        encoding="utf-8",
    )
    metadata = read_channels_metadata(path)
    assert metadata["bad_channels"] == ["Cz"]
    assert metadata["status_column_present"] is True


def test_bids_inheritance_selects_closest_specific_sidecar(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    eeg = root / "sub-01" / "ses-01" / "eeg"
    eeg.mkdir(parents=True)
    (root / "task-test_eeg.json").write_text("{}", encoding="utf-8")
    closest = eeg / "sub-01_ses-01_task-test_eeg.json"
    closest.write_text("{}", encoding="utf-8")
    found = find_inherited_sidecar(
        root, "sub-01/ses-01/eeg/sub-01_ses-01_task-test_eeg.bdf", "eeg", ".json"
    )
    assert found == closest


def test_report_has_no_absolute_path_leak(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    report = {
        "recording": "experiment2/sub-01/ses-01/eeg/file.bdf",
        "missing": [],
    }
    write_report(report, report_path)
    text = report_path.read_text(encoding="utf-8")
    windows_user_root = "C:" + "\\Users\\"
    assert windows_user_root not in text
    assert str(tmp_path) not in text
    assert json.loads(text) == report


def test_verified_channel_region_config_has_expected_schema() -> None:
    payload = yaml.safe_load(Path("configs/channel_regions.yaml").read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert payload["status"] == "verified"
    assert payload["montage"] == "biosemi64"
    assert payload["mapping_method"] == "prefix_based_scalp_regions"
    channels = [name for values in payload["regions"].values() for name in values]
    assert len(channels) == 64
    assert len({name.casefold() for name in channels}) == 64
    assert payload["all_channels_assigned_exactly_once"] is True
