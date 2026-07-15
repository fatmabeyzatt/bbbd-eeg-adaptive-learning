"""EEG kayıt manifestinin BIDS eşleştirme ve uygunluk kurallarını sınar."""

from __future__ import annotations

from pathlib import Path

import pytest

from bbbd_eeg.manifest import (
    DuplicateRecordingError,
    build_eeg_manifest,
    discover_subject_ids,
    parse_bids_entities,
    summarize_manifest,
    write_manifest_csv,
)


def _write_bdf(root: Path, relative: str, content: bytes = b"metadata-only") -> Path:
    """Sinyal olarak okunmayacak küçük bir BDF yer tutucusu oluşturur."""
    path = root / Path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _raw_name(subject: str, session: str, task: str) -> str:
    """Test için standart ham BIDS EEG göreli yolu üretir."""
    return f"sub-{subject}/ses-{session}/eeg/sub-{subject}_ses-{session}_task-{task}_eeg.bdf"


def _processed_name(subject: str, session: str, task: str) -> str:
    """Test için standart derivatives EEG göreli yolu üretir."""
    return (
        f"derivatives/sub-{subject}/ses-{session}/eeg/"
        f"sub-{subject}_ses-{session}_task-{task}_desc-eeg.bdf"
    )


def test_bids_entities_are_parsed_independent_of_token_order() -> None:
    """Varlıkları dosya adındaki sıralarına veya sabit konumlara güvenmeden ayrıştırır."""
    entities = parse_bids_entities(
        "task-memory_sub-07_run-02_ses-01_desc-clean_eeg.bdf"
    )
    assert entities == {
        "task": "memory",
        "sub": "07",
        "run": "02",
        "ses": "01",
        "desc": "clean",
    }


def test_raw_and_processed_recordings_are_matched(tmp_path: Path) -> None:
    """Türev desc varlığını eşleştirme anahtarına katmadan ham ve işlenmiş kaydı birleştirir."""
    _write_bdf(tmp_path, _raw_name("01", "01", "stim01"), b"raw")
    _write_bdf(tmp_path, _processed_name("01", "01", "stim01"), b"processed")
    rows = build_eeg_manifest({2: tmp_path})
    assert len(rows) == 1
    assert rows[0]["has_raw"] is True
    assert rows[0]["has_processed"] is True
    assert rows[0]["raw_size_bytes"] == 3
    assert rows[0]["processed_size_bytes"] == 9


def test_missing_processed_recording_is_explicitly_excluded(tmp_path: Path) -> None:
    """Ham olup işlenmiş karşılığı bulunmayan kayda missing_processed nedeni ekler."""
    _write_bdf(tmp_path, _raw_name("01", "01", "stim01"))
    row = build_eeg_manifest({2: tmp_path})[0]
    assert row["has_processed"] is False
    assert "missing_processed" in row["exclusion_reason"].split(";")
    assert row["usable_for_primary_analysis"] is False


def test_session_condition_mapping_is_applied(tmp_path: Path) -> None:
    """İki hedef oturumu dikkat koşulu adlarına eşler."""
    for session in ("01", "02"):
        _write_bdf(tmp_path, _raw_name("01", session, "stim01"))
        _write_bdf(tmp_path, _processed_name("01", session, "stim01"))
    rows = build_eeg_manifest({2: tmp_path})
    conditions = {row["session"]: row["condition"] for row in rows}
    assert conditions == {
        "ses-01": "attentive",
        "ses-02": "distracted_dual_task",
    }


def test_complete_processed_condition_pair_is_detected(tmp_path: Path) -> None:
    """Aynı deney, katılımcı ve görev için iki işlenmiş oturum varsa çifti tamamlar."""
    for session in ("01", "02"):
        _write_bdf(tmp_path, _raw_name("01", session, "stim01"))
        _write_bdf(tmp_path, _processed_name("01", session, "stim01"))
    rows = build_eeg_manifest({2: tmp_path})
    assert all(row["has_processed_condition_pair"] for row in rows)
    assert all(row["usable_for_primary_analysis"] for row in rows)


def test_missing_condition_pair_is_excluded(tmp_path: Path) -> None:
    """Tek işlenmiş oturumlu subject/task grubunu ana analizden dışlar."""
    _write_bdf(tmp_path, _raw_name("01", "01", "stim01"))
    _write_bdf(tmp_path, _processed_name("01", "01", "stim01"))
    row = build_eeg_manifest({2: tmp_path})[0]
    assert row["has_processed_condition_pair"] is False
    assert row["exclusion_reason"] == "missing_condition_pair"


def test_duplicate_recording_key_is_rejected(tmp_path: Path) -> None:
    """Aynı taraftaki duplicate anahtarı sessizce birleştirmek yerine hata verir."""
    filename = "sub-01_ses-01_task-stim01_eeg.bdf"
    _write_bdf(tmp_path, f"copy-a/{filename}")
    _write_bdf(tmp_path, f"copy-b/{filename}")
    with pytest.raises(DuplicateRecordingError, match="Duplicate kayıt anahtarı"):
        build_eeg_manifest({2: tmp_path})


def test_manifest_contains_only_relative_posix_paths(tmp_path: Path) -> None:
    """CSV yollarında deney kökü veya mutlak Windows yolu bulunmasını engeller."""
    root = tmp_path / "experiment2"
    _write_bdf(root, _raw_name("01", "01", "stim01"))
    rows = build_eeg_manifest({2: root})
    output = tmp_path / "eeg_manifest.csv"
    write_manifest_csv(rows, output)
    content = output.read_text(encoding="utf-8")
    assert str(root) not in content
    assert "\\" not in rows[0]["raw_bdf_relative_path"]
    assert rows[0]["raw_bdf_relative_path"].startswith("sub-01/")


def test_manifest_sorting_is_deterministic(tmp_path: Path) -> None:
    """Kayıtları deney, katılımcı, görev ve oturum sırasına deterministik dizer."""
    _write_bdf(tmp_path / "exp3", _raw_name("02", "02", "stim02"))
    _write_bdf(tmp_path / "exp2", _raw_name("02", "01", "stim02"))
    _write_bdf(tmp_path / "exp2", _raw_name("01", "02", "stim01"))
    rows = build_eeg_manifest({3: tmp_path / "exp3", 2: tmp_path / "exp2"})
    sort_keys = [
        (row["experiment"], row["subject_id"], row["task"], row["session"])
        for row in rows
    ]
    assert sort_keys == sorted(sort_keys)


def test_participant_without_bdf_is_counted_as_unusable(tmp_path: Path) -> None:
    """Deney kökündeki BDF'siz katılımcıyı demografi okumadan kullanılamayan sayar."""
    for session in ("01", "02"):
        _write_bdf(tmp_path, _raw_name("01", session, "stim01"))
        _write_bdf(tmp_path, _processed_name("01", session, "stim01"))
    (tmp_path / "sub-02").mkdir()
    rows = build_eeg_manifest({2: tmp_path})
    summary = summarize_manifest(rows, {2: discover_subject_ids(tmp_path)})
    assert summary["experiments"]["2"]["total_participants"] == 2
    assert summary["experiments"]["2"]["usable_participants"] == 1
    assert summary["experiments"]["2"]["unusable_participants"] == 1


def test_same_subject_id_has_distinct_participant_key_across_experiments(
    tmp_path: Path,
) -> None:
    """Aynı BIDS subject_id değerini deney numarasıyla farklı gruplara ayırır."""
    for experiment in (2, 3):
        root = tmp_path / f"experiment{experiment}"
        for session in ("01", "02"):
            _write_bdf(root, _raw_name("01", session, "stim01"))
            _write_bdf(root, _processed_name("01", session, "stim01"))
    rows = build_eeg_manifest(
        {2: tmp_path / "experiment2", 3: tmp_path / "experiment3"}
    )
    assert {row["subject_id"] for row in rows} == {"sub-01"}
    assert {row["participant_key"] for row in rows} == {
        "exp2_sub-01",
        "exp3_sub-01",
    }
