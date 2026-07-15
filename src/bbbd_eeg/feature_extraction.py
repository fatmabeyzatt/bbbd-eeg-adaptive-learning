"""Kanal başına Welch PSD ve PSD-sonrası bölgesel EEG özellikleri."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch
import yaml


REGION_ORDER = ("frontal", "central", "temporal", "parietal", "occipital")
BAND_ORDER = ("theta", "alpha", "beta")
REGION_FEATURE_NAMES = (
    "theta_power",
    "alpha_power",
    "beta_power",
    "theta_log10_power",
    "alpha_log10_power",
    "beta_log10_power",
    "theta_relative_power",
    "alpha_relative_power",
    "beta_relative_power",
    "theta_alpha_ratio",
    "theta_beta_ratio",
    "beta_alpha_ratio",
    "spectral_entropy_4_30",
)


@dataclass(frozen=True)
class WelchPSD:
    """Kanal başına Welch spektrumu ve fiziksel birimi."""

    frequencies_hz: np.ndarray
    values: np.ndarray
    unit: str = "V^2/Hz"


@dataclass(frozen=True)
class RegionalFeatureResult:
    """Geçerli özellikler veya açık invalid-window nedeni ile ara bölgesel PSD."""

    valid: bool
    invalid_reason: str
    features: dict[str, float]
    frequencies_hz: np.ndarray
    regional_psd: dict[str, np.ndarray]
    psd_unit: str = "V^2/Hz"
    absolute_power_unit: str = "V^2"


def feature_names() -> list[str]:
    """65 bölgesel özellik adını sabit bölge ve özellik sırasıyla döndürür."""
    return [
        f"{region}_{feature}"
        for region in REGION_ORDER
        for feature in REGION_FEATURE_NAMES
    ]


def load_channel_regions(path: str | Path) -> dict[str, list[str]]:
    """Doğrulanmış biosemi64 bölge YAML'ını yükler ve 64 tekil kanalı denetler."""
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict) or payload.get("status") != "verified":
        raise ValueError("Kanal bölge config'i verified olmalıdır.")
    if payload.get("montage") != "biosemi64":
        raise ValueError("Kanal bölge config'i biosemi64 montajını kullanmalıdır.")
    regions = payload.get("regions")
    if not isinstance(regions, dict) or tuple(regions) != REGION_ORDER:
        raise ValueError("Bölge config'i beklenen beş bölgeyi deterministik sırada içermelidir.")
    names = [name for region in REGION_ORDER for name in regions[region]]
    if len(names) != 64 or len({name.casefold() for name in names}) != 64:
        raise ValueError("Bölge config'inde 64 kanal tam bir kez bulunmalıdır.")
    return {region: list(regions[region]) for region in REGION_ORDER}


def _validate_window(window: np.ndarray, sampling_rate: float) -> np.ndarray:
    array = np.asarray(window)
    if array.ndim != 2:
        raise ValueError("EEG penceresi channels × samples biçiminde iki boyutlu olmalıdır.")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("EEG penceresi sayısal olmalıdır.")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("EEG penceresinin kanal ve örnek boyutları boş olamaz.")
    if not np.isfinite(array).all():
        raise ValueError("EEG penceresi NaN veya Inf içeremez.")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Örnekleme hızı pozitif ve sonlu olmalıdır.")
    return array


def compute_channel_welch_psd(
    window: np.ndarray,
    sampling_rate: float,
    settings: dict[str, Any],
) -> WelchPSD:
    """Zaman serilerini birleştirmeden her kanal için ayrı Welch PSD hesaplar."""
    array = _validate_window(window, sampling_rate)
    nperseg = int(settings["nperseg"])
    noverlap = int(settings["noverlap"])
    nfft = int(settings["nfft"])
    if array.shape[1] < nperseg:
        raise ValueError("EEG penceresi Welch nperseg değerinden kısa.")
    if not 0 <= noverlap < nperseg:
        raise ValueError("Welch noverlap, 0 <= noverlap < nperseg koşulunu sağlamalıdır.")
    if nfft < nperseg:
        raise ValueError("Welch nfft, nperseg değerinden küçük olamaz.")
    frequencies, psd = welch(
        array,
        fs=float(sampling_rate),
        window=str(settings["window"]),
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=str(settings["detrend"]),
        scaling=str(settings["scaling"]),
        average=str(settings["average"]),
        axis=-1,
    )
    if psd.shape != (array.shape[0], nfft // 2 + 1):
        raise RuntimeError("Beklenmeyen Welch PSD şekli.")
    if not np.isfinite(psd).all() or np.any(psd < 0):
        raise ValueError("Welch PSD sonlu olmayan veya negatif değer içeriyor.")
    return WelchPSD(frequencies_hz=frequencies, values=psd)


def aggregate_region_psd(
    channel_psd: np.ndarray,
    channel_names: list[str],
    regions: dict[str, list[str]],
) -> dict[str, np.ndarray]:
    """Açık kanal adlarıyla eşleyip kanal PSD'lerini bölge içinde ortalar."""
    psd = np.asarray(channel_psd)
    if psd.ndim != 2 or psd.shape[0] != len(channel_names):
        raise ValueError("Kanal PSD şekli kanal adı listesiyle uyuşmuyor.")
    folded = [name.casefold() for name in channel_names]
    if len(set(folded)) != len(folded):
        raise ValueError("Girdi kanal adları benzersiz olmalıdır.")
    index_by_name = {name: index for index, name in enumerate(folded)}
    aggregated: dict[str, np.ndarray] = {}
    for region in REGION_ORDER:
        if region not in regions or not regions[region]:
            raise ValueError(f"Eksik veya boş bölge kanal listesi: {region}")
        missing = [name for name in regions[region] if name.casefold() not in index_by_name]
        if missing:
            raise ValueError(f"Bölge kanalları girdide eksik ({region}): {', '.join(missing)}")
        indices = [index_by_name[name.casefold()] for name in regions[region]]
        # Bilimsel karar: önce kanal PSD'leri, sonra PSD uzayında aritmetik ortalama.
        aggregated[region] = psd[indices].mean(axis=0)
    return aggregated


def _integrate_interval(
    frequencies: np.ndarray, psd: np.ndarray, low: float, high: float
) -> float:
    """Ortak sınırları sıfır-ölçülü uç noktalar olarak kullanıp PSD'yi integre eder."""
    mask = (frequencies >= low) & (frequencies <= high)
    if np.count_nonzero(mask) < 2:
        raise ValueError(f"{low}–{high} Hz integrali için yetersiz frekans noktası.")
    return float(trapezoid(psd[mask], frequencies[mask]))


def _spectral_entropy(
    frequencies: np.ndarray, psd: np.ndarray, low: float, high: float, epsilon: float
) -> float:
    mask = (frequencies >= low) & (frequencies <= high)
    values = np.asarray(psd[mask], dtype=float)
    mass = float(values.sum())
    if mass <= epsilon:
        raise ValueError("Spektral entropi için 4–30 Hz PSD kütlesi yetersiz.")
    probabilities = values / mass
    nonzero = probabilities > 0
    entropy = -float(np.sum(probabilities[nonzero] * np.log(probabilities[nonzero])))
    return entropy / float(np.log(values.size))


def extract_regional_features(
    window: np.ndarray,
    channel_names: list[str],
    regions: dict[str, list[str]],
    sampling_rate: float,
    settings: dict[str, Any],
    bands: dict[str, list[float]],
) -> RegionalFeatureResult:
    """Kanal PSD'lerinden 5 × 13 deterministik bölgesel özellik çıkarır."""
    array = _validate_window(window, sampling_rate)
    if array.shape[0] != len(channel_names):
        raise ValueError("Pencere kanal sayısı kanal adı listesiyle uyuşmuyor.")
    original = array.copy()
    channel_welch = compute_channel_welch_psd(array, sampling_rate, settings)
    regional_psd = aggregate_region_psd(channel_welch.values, channel_names, regions)
    epsilon = float(settings["epsilon"])
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("feature_extraction epsilon pozitif ve sonlu olmalıdır.")
    total_low, total_high = map(float, settings["total_power_band"])

    region_powers: dict[str, dict[str, float]] = {}
    invalid_regions: list[str] = []
    for region in REGION_ORDER:
        spectrum = regional_psd[region]
        total_power = _integrate_interval(
            channel_welch.frequencies_hz, spectrum, total_low, total_high
        )
        if total_power <= epsilon:
            invalid_regions.append(region)
            continue
        powers = {
            band: _integrate_interval(
                channel_welch.frequencies_hz,
                spectrum,
                float(bands[band][0]),
                float(bands[band][1]),
            )
            for band in BAND_ORDER
        }
        powers["total"] = total_power
        region_powers[region] = powers

    if invalid_regions:
        return RegionalFeatureResult(
            valid=False,
            invalid_reason="total_4_30_power_below_epsilon:" + ",".join(invalid_regions),
            features={},
            frequencies_hz=channel_welch.frequencies_hz,
            regional_psd=regional_psd,
        )

    features: dict[str, float] = {}
    for region in REGION_ORDER:
        powers = region_powers[region]
        theta, alpha, beta, total = (
            powers["theta"], powers["alpha"], powers["beta"], powers["total"]
        )
        values = {
            "theta_power": theta,
            "alpha_power": alpha,
            "beta_power": beta,
            "theta_log10_power": float(np.log10(theta + epsilon)),
            "alpha_log10_power": float(np.log10(alpha + epsilon)),
            "beta_log10_power": float(np.log10(beta + epsilon)),
            "theta_relative_power": theta / total,
            "alpha_relative_power": alpha / total,
            "beta_relative_power": beta / total,
            "theta_alpha_ratio": theta / (alpha + epsilon),
            "theta_beta_ratio": theta / (beta + epsilon),
            "beta_alpha_ratio": beta / (alpha + epsilon),
            "spectral_entropy_4_30": _spectral_entropy(
                channel_welch.frequencies_hz, regional_psd[region],
                total_low, total_high, epsilon
            ),
        }
        for feature in REGION_FEATURE_NAMES:
            features[f"{region}_{feature}"] = float(values[feature])

    if list(features) != feature_names():
        raise RuntimeError("Özellik adları deterministik şemayla uyuşmuyor.")
    if len(features) != 65 or not np.isfinite(list(features.values())).all():
        raise ValueError("Bölgesel özelliklerin tamamı sonlu 65 değer olmalıdır.")
    if not np.array_equal(array, original):
        raise RuntimeError("Özellik çıkarımı giriş dizisini değiştirdi.")
    return RegionalFeatureResult(
        valid=True,
        invalid_reason="",
        features=features,
        frequencies_hz=channel_welch.frequencies_hz,
        regional_psd=regional_psd,
    )


def extract_band_features(
    window: np.ndarray,
    sampling_rate: float,
    bands: dict[str, list[float]],
    *,
    channel_names: list[str],
    regions: dict[str, list[str]],
    settings: dict[str, Any],
) -> RegionalFeatureResult:
    """Geriye uyumlu ad üzerinden doğrulanmış bölgesel özellik çıkarımını çağırır."""
    return extract_regional_features(
        window, channel_names, regions, sampling_rate, settings, bands
    )
