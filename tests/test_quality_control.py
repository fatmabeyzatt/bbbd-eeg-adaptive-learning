"""MNE header kalite kontrolünün FAIL ve warning kararlarını sınar."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from bbbd_eeg.quality_control import (
    channel_signature,
    evaluate_qc_metadata,
    write_qc_csv,
)


def _thresholds() -> dict[str, float | int | bool]:
    """Testlerde kullanılan geçici QC eşiklerini döndürür."""
    return {
        "thresholds_provisional": True,
        "expected_sfreq": 128,
        "expected_eeg_channels": 64,
        "minimum_duration_seconds": 4,
        "sample_duration_seconds": 4,
        "flat_peak_to_peak_threshold_volts": 1.0e-12,
        "amplitude_warning_threshold_volts": 1.0e-3,
    }


def _metadata() -> dict[str, object]:
    """Geçerli bir 64 kanallı kayıt için saf header/örnek metadata'sı üretir."""
    names = [f"EEG{index:02d}" for index in range(64)]
    return {
        "manifest": {
            "recording_key": "experiment-2|sub-01|task-stim01|ses-01",
            "participant_key": "exp2_sub-01",
            "experiment": "2",
            "session": "ses-01",
            "condition": "attentive",
            "task": "stim01",
            "processed_bdf_relative_path": (
                "derivatives/sub-01/ses-01/eeg/"
                "sub-01_ses-01_task-stim01_desc-eeg.bdf"
            ),
        },
        "file_exists": True,
        "file_size_matches": True,
        "readable": True,
        "sfreq": 128.0,
        "total_channel_count": 64,
        "eeg_channel_count": 64,
        "channel_names": names,
        "eeg_channel_names": names,
        "n_times": 1280,
        "duration_seconds": 10.0,
        "channel_signature": channel_signature(names),
        "sampling_completed": True,
        "sampled_sections": [
            {"label": "first", "start_sample": 0, "stop_sample": 512}
        ],
        "sampled_values_finite": True,
        "channel_peak_to_peak_volts": [1.0e-5] * 64,
        "flat_channel_count": 0,
        "zero_variance_channel_count": 0,
        "max_absolute_amplitude": 1.0e-4,
        "read_error": "",
    }


def _evaluate(metadata: dict[str, object]) -> dict[str, object]:
    """Metadata'yı kendi geçerli modal kanal imzasına karşı değerlendirir."""
    return evaluate_qc_metadata(
        metadata, str(_metadata()["channel_signature"]), _thresholds()
    )


def test_valid_header_metadata_passes() -> None:
    """Beklenen sfreq, kanal, süre ve sonlu örneklerin PASS verdiğini doğrular."""
    row = _evaluate(_metadata())
    assert row["header_qc_pass"] is True
    assert row["qc_failure_reasons"] == ""


def test_wrong_sampling_frequency_fails() -> None:
    """128 Hz dışındaki örnekleme frekansını header FAIL yapar."""
    metadata = _metadata()
    metadata["sfreq"] = 256.0
    row = _evaluate(metadata)
    assert "unexpected_sfreq" in row["qc_failure_reasons"]


def test_wrong_eeg_channel_count_fails() -> None:
    """64 dışındaki EEG kanal sayısını header FAIL yapar."""
    metadata = _metadata()
    metadata["eeg_channel_count"] = 63
    row = _evaluate(metadata)
    assert "unexpected_eeg_channel_count" in row["qc_failure_reasons"]


def test_short_recording_fails() -> None:
    """Dört saniyeden kısa kaydı header FAIL yapar."""
    metadata = _metadata()
    metadata["duration_seconds"] = 3.99
    metadata["sampling_completed"] = False
    row = _evaluate(metadata)
    assert "recording_too_short" in row["qc_failure_reasons"]


def test_modal_channel_signature_mismatch_fails() -> None:
    """Modal kanal adı+sırasından farklı imzayı header FAIL yapar."""
    metadata = _metadata()
    row = evaluate_qc_metadata(metadata, "different-signature", _thresholds())
    assert "channel_signature_mismatch" in row["qc_failure_reasons"]


def test_non_finite_sample_fails() -> None:
    """Örneklenen bölümdeki NaN/Inf bulgusunu header FAIL yapar."""
    metadata = _metadata()
    metadata["sampled_values_finite"] = False
    row = _evaluate(metadata)
    assert "non_finite_samples" in row["qc_failure_reasons"]


def test_flat_channel_is_warning_not_failure() -> None:
    """Düz kanalı raporlar ancak tek başına header FAIL üretmez."""
    metadata = _metadata()
    metadata["flat_channel_count"] = 1
    metadata["zero_variance_channel_count"] = 1
    row = _evaluate(metadata)
    assert row["header_qc_pass"] is True
    assert "flat_channels:1" in row["qc_warnings"]
    assert "zero_variance_channels:1" in row["qc_warnings"]


def test_qc_csv_does_not_leak_absolute_path(tmp_path: Path) -> None:
    """QC çıktısında çalışma kökü veya mutlak Windows yolu bulunmasını engeller."""
    row = _evaluate(_metadata())
    output = tmp_path / "qc.csv"
    write_qc_csv([row], output)
    content = output.read_text(encoding="utf-8")
    assert str(tmp_path) not in content
    assert "C:\\Users\\" not in content
    assert row["processed_bdf_relative_path"].startswith("derivatives/")


def test_qc_csv_is_deterministic(tmp_path: Path) -> None:
    """Aynı QC satırının iki yazımda aynı içerik hash'ini ürettiğini doğrular."""
    row = _evaluate(_metadata())
    output = tmp_path / "qc.csv"
    write_qc_csv([row], output)
    first = sha256(output.read_bytes()).hexdigest()
    write_qc_csv([row], output)
    second = sha256(output.read_bytes()).hexdigest()
    assert first == second
