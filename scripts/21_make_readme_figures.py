"""README için sonuç grafiklerini mevcut metrik dosyalarından üretir.

Yalnız `outputs/metrics/` altındaki tamamlanmış sonuçları okur ve yalnız
`docs/images/` altına PNG yazar. Model fit etmez, tahmin üretmez ve
`outputs/` ya da `data/` içindeki hiçbir dosyayı değiştirmez.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METRICS = Path("outputs/metrics")
OUTPUT = Path("docs/images")
MODEL_LABELS = {
    "logistic_regression": "Logistic\nRegression",
    "linear_svm": "Linear SVM",
    "random_forest": "Random\nForest",
    "selected_soft_voting": "Soft voting\n(kalibre)",
}
TEMPORAL_LABELS = {
    "instantaneous_lr": "Anlık LR\n(her pencere)",
    "simple_persistence": "Basit\npersistence",
    "selected_temporal": "Seçilen\ntemporal kural",
}
BLUE = "#2F6690"
GREY = "#9AA5B1"
CHANCE = "#B42318"


def _bootstrap_mean_ci(values: np.ndarray, *, iterations: int, seed: int) -> tuple[float, float]:
    """Katılımcı ortalaması için percentile bootstrap (full LOSO özetiyle aynı yöntem)."""
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(iterations, len(values)))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.8)
    ax.set_axisbelow(True)


def model_comparison(output: Path) -> Path:
    summary = json.loads((METRICS / "full_loso_summary.json").read_text(encoding="utf-8"))
    rows = []
    for model in ("logistic_regression", "linear_svm", "random_forest"):
        primary = summary["models"][model]["participant_primary"]
        rows.append((model, primary["mean_balanced_accuracy"],
                     primary["bootstrap_ci_low"], primary["bootstrap_ci_high"]))
    soft = pd.read_csv(METRICS / "full_soft_voting_metrics.csv")
    soft = soft.loc[soft["comparison_id"] == "selected_soft_voting", "balanced_accuracy"]
    values = soft.to_numpy(float)
    low, high = _bootstrap_mean_ci(values, iterations=5000, seed=20261216)
    rows.append(("selected_soft_voting", float(values.mean()), low, high))

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=110)
    labels = [MODEL_LABELS[name] for name, *_ in rows]
    means = np.array([row[1] for row in rows])
    errors = np.array([[m - lo for _, m, lo, _ in rows], [hi - m for _, m, _, hi in rows]])
    ax.bar(labels, means, color=BLUE, width=0.6, yerr=errors, capsize=6,
           error_kw={"ecolor": "#1F2933", "linewidth": 1.2})
    ax.axhline(0.5, color=CHANCE, linestyle="--", linewidth=1.3, label="Şans düzeyi (0,50)")
    for index, mean in enumerate(means):
        ax.text(index, rows[index][3] + 0.006, f"{mean:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0.45, 0.65)
    ax.set_ylabel("Balanced accuracy (katılımcı ortalaması)")
    ax.set_title("Görülmemiş katılımcıda pencere düzeyi ayrım (58 katılımcı, LOSO)", fontsize=11)
    ax.legend(loc="upper right", frameon=False)
    _style(ax)
    fig.text(0.01, 0.01, "Hata çubukları: katılımcı bootstrap %95 güven aralığı",
             fontsize=8, color="#52606D")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = output / "model_comparison.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def participant_distribution(output: Path) -> Path:
    frame = pd.read_csv(METRICS / "full_loso_participant_metrics.csv")
    lr = frame.loc[frame["model_name"] == "logistic_regression"].sort_values("balanced_accuracy")
    values = lr["balanced_accuracy"].to_numpy(float)
    colors = [BLUE if exp == 2 else "#D9822B" for exp in lr["experiment"]]

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=110)
    ax.scatter(np.arange(1, len(values) + 1), values, c=colors, s=26, zorder=3)
    ax.axhline(0.5, color=CHANCE, linestyle="--", linewidth=1.3)
    ax.axhline(values.mean(), color="#1F2933", linewidth=1.0)
    ax.text(len(values) + 1, 0.5 + 0.004, "şans", va="bottom", fontsize=9, color=CHANCE)
    ax.text(len(values) + 1, values.mean() + 0.004, f"ort. {values.mean():.3f}",
            va="bottom", fontsize=9)
    ax.scatter([], [], c=BLUE, s=26, label="Deney 2")
    ax.scatter([], [], c="#D9822B", s=26, label="Deney 3")
    ax.set_xlim(0, len(values) + 8)
    ax.set_xlabel("Katılımcılar (balanced accuracy'ye göre sıralı)")
    ax.set_ylabel("Balanced accuracy")
    below = int((values < 0.5).sum())
    ax.set_title(
        f"Logistic Regression: katılımcı bazında sonuçlar ({below}/{len(values)} katılımcı şansın altında)",
        fontsize=11,
    )
    ax.legend(loc="upper left", frameon=False)
    _style(ax)
    fig.tight_layout()
    path = output / "participant_distribution.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def temporal_comparison(output: Path) -> Path:
    summary = json.loads((METRICS / "full_temporal_summary.json").read_text(encoding="utf-8"))
    macro = summary["participant_macro"]
    names = list(TEMPORAL_LABELS)
    ba = [macro[name]["participant_macro_recording_balanced_accuracy"] for name in names]
    false_alert = [macro[name]["participant_macro_attentive_false_alert_rate"] for name in names]
    miss = [macro[name]["participant_macro_distracted_miss_rate"] for name in names]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), dpi=110,
                             gridspec_kw={"width_ratios": [1, 1.25]})
    labels = [TEMPORAL_LABELS[name] for name in names]
    axes[0].bar(labels, ba, color=[GREY, GREY, BLUE], width=0.6)
    axes[0].axhline(0.5, color=CHANCE, linestyle="--", linewidth=1.3)
    for index, value in enumerate(ba):
        axes[0].text(index, value + 0.008, f"{value:.3f}", ha="center", fontsize=10)
    axes[0].set_ylim(0.4, 0.7)
    axes[0].set_ylabel("Kayıt düzeyi BA (katılımcı ort.)")
    axes[0].set_title("Kayıt düzeyi ayrım", fontsize=11)

    positions = np.arange(len(names))
    width = 0.38
    axes[1].bar(positions - width / 2, false_alert, width, color="#D9822B",
                label="Attentive kayıtta yanlış alarm")
    axes[1].bar(positions + width / 2, miss, width, color="#52606D",
                label="Distracted kayıtta kaçırma")
    axes[1].set_xticks(positions, labels)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Oran (katılımcı ort.)")
    axes[1].set_title("Takas: yanlış alarm ve kaçırma", fontsize=11)
    axes[1].legend(loc="upper right", frameon=False, fontsize=8.5)
    for ax in axes:
        _style(ax)
    fig.suptitle("Zamansal katman (58 katılımcı); temporal kural ile persistence farkı sonuçsuz",
                 fontsize=11)
    fig.tight_layout()
    path = output / "temporal_comparison.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for path in (model_comparison(output), participant_distribution(output),
                 temporal_comparison(output)):
        print(f"{path.as_posix()} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
