"""YAML proje yapılandırmasını yükleme ve temel tutarlılık kontrolleri."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def load_yaml_mapping(path: str | Path, description: str = "Yapılandırma") -> dict[str, Any]:
    """Bir YAML dosyasını kökü eşleme olacak şekilde güvenle yükler."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"{description} dosyası bulunamadı: {config_path}")

    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    if not isinstance(config, dict):
        raise ValueError(f"{description} kök değeri bir eşleme olmalıdır.")
    return config


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """YAML proje yapılandırmasını yükler ve bilimsel korumaları doğrular."""
    config = load_yaml_mapping(path)
    validate_config(config)
    return config


def load_local_config(path: str | Path) -> dict[str, Any]:
    """Git dışında tutulan bilgisayara özel YAML ayarlarını yükler."""
    return load_yaml_mapping(path, description="Yerel yapılandırma")


def resolve_archive_definitions(
    project_config: dict[str, Any],
    local_config: dict[str, Any],
    experiments: list[int] | tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Takip edilen arşiv metadata'sı ile bilgisayara özel yolları birleştirir."""
    project_archives = project_config.get("dataset_archives")
    local_archives = local_config.get("dataset_archives")
    if not isinstance(project_archives, dict) or not isinstance(local_archives, dict):
        raise ValueError("Her iki yapılandırmada dataset_archives eşlemesi bulunmalıdır.")

    selected = set(experiments) if experiments is not None else None
    definitions: list[dict[str, Any]] = []
    for name, metadata in project_archives.items():
        local_metadata = local_archives.get(name)
        if not isinstance(metadata, dict) or not isinstance(local_metadata, dict):
            raise ValueError(f"Eksik veya geçersiz arşiv yapılandırması: {name}")
        experiment = int(metadata["experiment"])
        if selected is not None and experiment not in selected:
            continue
        if "path" not in local_metadata:
            raise ValueError(f"Yerel arşiv yolu eksik: {name}")
        definitions.append(
            {
                "name": name,
                "experiment": experiment,
                "expected_md5": str(metadata["expected_md5"]),
                "path": Path(local_metadata["path"]),
            }
        )

    found = {definition["experiment"] for definition in definitions}
    if selected is not None and found != selected:
        missing = ", ".join(str(value) for value in sorted(selected - found))
        raise ValueError(f"Yapılandırılmamış deneyler istendi: {missing}")
    return sorted(definitions, key=lambda item: item["experiment"])


def validate_offline_replay_config(settings: dict[str, Any]) -> None:
    """Validate the frozen, read-only offline replay contract."""
    required = {
        "enabled", "protocol_version", "schema_version", "primary_model",
        "positive_class", "classification_threshold", "window_seconds",
        "stride_seconds", "pilot_outer_folds", "analysis_mode_default",
        "full_calibration_predictions", "full_calibration_predictions_sha256",
        "full_calibration_complete", "full_calibration_complete_sha256",
        "full_calibration_run_signature", "uncertainty_predictions",
        "uncertainty_predictions_sha256", "uncertainty_complete",
        "uncertainty_complete_sha256", "uncertainty_run_signature",
        "temporal_predictions", "temporal_predictions_sha256",
        "temporal_selected_configs", "temporal_selected_configs_sha256",
        "full_temporal_summary", "full_temporal_summary_sha256",
        "full_temporal_complete", "full_temporal_complete_sha256",
        "full_temporal_run_signature", "temporal_config_sha256",
        "temporal_bootstrap_complete", "temporal_bootstrap_complete_sha256",
        "temporal_bootstrap_run_signature", "output_manifest", "output_recordings",
        "output_summary", "completion_marker",
    }
    missing = sorted(required.difference(settings))
    if missing:
        raise ValueError("Offline replay config alanları eksik: " + ", ".join(missing))
    if settings["enabled"] is not True:
        raise ValueError("Offline replay etkin olmalıdır.")
    if settings["protocol_version"] != "offline_attention_replay_pilot_v1" or settings["schema_version"] != 1:
        raise ValueError("Offline replay protokol/şema sürümü geçersiz.")
    if settings["primary_model"] != "calibrated_logistic_regression":
        raise ValueError("Offline replay primary model calibrated Logistic Regression olmalıdır.")
    if settings["positive_class"] != "distracted_dual_task":
        raise ValueError("Offline replay pozitif sınıfı geçersiz.")
    threshold = float(settings["classification_threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Offline replay classification threshold [0,1] aralığında olmalıdır.")
    if threshold != 0.5:
        raise ValueError("Offline replay classification threshold sabit 0.5 olmalıdır.")
    window = float(settings["window_seconds"])
    stride = float(settings["stride_seconds"])
    if window <= 0 or stride <= 0 or stride > window:
        raise ValueError("Offline replay window/stride pozitif olmalı ve stride window'u aşmamalıdır.")
    if window != 4.0 or stride != 2.0:
        raise ValueError("Offline replay window/stride sabit 4.0/2.0 saniye olmalıdır.")
    folds = settings["pilot_outer_folds"]
    if not isinstance(folds, list) or len(folds) != len(set(folds)) or any(
        not isinstance(value, int) or value < 0 or value >= 58 for value in folds
    ):
        raise ValueError("Offline replay pilot fold değerleri benzersiz ve 0..57 aralığında olmalıdır.")
    if folds != [0, 30]:
        raise ValueError("Offline replay sabit pilot fold kapsamı [0, 30] olmalıdır.")
    if settings["analysis_mode_default"] is not False:
        raise ValueError("Offline replay analysis mode varsayılanı false olmalıdır.")
    binding_keys = [
        key for key in required
        if key.endswith(("_sha256", "_signature")) or key in {
            "full_calibration_predictions", "full_calibration_complete",
            "uncertainty_predictions", "uncertainty_complete", "temporal_predictions",
            "temporal_selected_configs", "full_temporal_summary", "full_temporal_complete",
            "temporal_bootstrap_complete", "output_manifest", "output_recordings",
            "output_summary", "completion_marker",
        }
    ]
    if any(not isinstance(settings[key], str) or not settings[key].strip() for key in binding_keys):
        raise ValueError("Offline replay source/output binding değerleri boş olamaz.")

    expected_identities = {
        "full_calibration_predictions_sha256": "a1b5db2ace784f7db8a8e635fd3fb014256f994466286ae4102d86c3190eaebc",
        "full_calibration_complete_sha256": "edbfb77534d0cd2a6cecfb1dc9651c59770e5c4fa881cdaaf213a0c81c2c7860",
        "full_calibration_run_signature": "c6678e5b6ab78dd8e45126d2a4479e8b295603c6f56dc43e53453977e7cc6422",
        "uncertainty_predictions_sha256": "6d65d7e9b189842d2e9536a84442b5b48fbfd9bb960de6404ca01e1c8ebda338",
        "uncertainty_complete_sha256": "c05951265e3cec3bae14e4cba508a6ff1240db34c02e5d9ee2aa2cd4fa044641",
        "uncertainty_run_signature": "82b3b7b2589a6b8c41a7ffd2acacb834c8d78c9fd129be63c468e3a448ae24c1",
        "temporal_predictions_sha256": "98e28bc2e424257f00d6fc8a1d307162a1fa2addb251c598854e01c7ec524c27",
        "temporal_selected_configs_sha256": "e7a41d8af47a9fa994d1528297bf15647fd4844cf54f2a419bcf027f9110877b",
        "full_temporal_summary_sha256": "bc084ea1a4a63864a0637159bb0367ac6bf94234043a733ebf5450f571a62825",
        "full_temporal_complete_sha256": "c784f00f0766adc3721ce7d2c89526563de05cf15640f634e8704d74ecef5f7d",
        "full_temporal_run_signature": "a9cde9e09015d757609c7b4588adeb2bbb2f1d4e8930a86a57de6676a7de6824",
        "temporal_config_sha256": "7373b76db3c71acd642c037920bd3c7094611677fe89c659101dff59743808ca",
        "temporal_bootstrap_complete_sha256": "e24373b5ab8c041a6da558408a5c68904e8f094fea4a67d3b465a3faec976226",
        "temporal_bootstrap_run_signature": "7c8fb91991ae260afc2f9e0259501c0b2faeea5e136ebc2d79ddd682efa26e3d",
    }
    if any(settings[key] != value for key, value in expected_identities.items()):
        raise ValueError("Offline replay doğrulanmış source identity binding değerleri değiştirilemez.")


def validate_config(config: dict[str, Any]) -> None:
    """Başlangıç yapılandırmasının kritik bilimsel korumalarını doğrular."""
    required = {
        "random_seed",
        "sampling_rate",
        "experiments",
        "attentive_session",
        "distracted_session",
        "window_length_seconds",
        "window_step_seconds",
        "windowing",
        "frequency_bands",
        "feature_extraction",
        "window_exclusions",
        "eda",
        "preprocessing",
        "quality_control",
        "evaluation",
        "evaluation_protocol",
        "model_pilot",
        "nested_benchmark",
        "full_loso",
        "calibration_pilot",
        "temporal_bootstrap",
        "offline_replay",
        "decision_support",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Eksik yapılandırma alanları: {', '.join(missing)}")

    if config["sampling_rate"] <= 0:
        raise ValueError("sampling_rate pozitif olmalıdır.")
    if config["window_length_seconds"] <= 0 or config["window_step_seconds"] <= 0:
        raise ValueError("Pencere uzunluğu ve adımı pozitif olmalıdır.")
    if config["window_step_seconds"] > config["window_length_seconds"]:
        raise ValueError("Pencere adımı pencere uzunluğunu aşmamalıdır.")

    windowing = config["windowing"]
    expected_windowing = {
        "sampling_rate": config["sampling_rate"],
        "window_length_seconds": config["window_length_seconds"],
        "window_step_seconds": config["window_step_seconds"],
        "window_length_samples": 512,
        "window_step_samples": 256,
        "allow_partial_windows": False,
        "reference_mode": config["preprocessing"]["reference_mode"],
        "expected_channels": config["preprocessing"]["expected_channels"],
    }
    mismatched_windowing = sorted(
        field
        for field, expected in expected_windowing.items()
        if windowing.get(field) != expected
    )
    if mismatched_windowing:
        raise ValueError(
            "Pencereleme politikasıyla uyuşmayan alanlar: "
            + ", ".join(mismatched_windowing)
        )
    edge_trim_seconds = windowing.get("edge_trim_seconds")
    if (
        not isinstance(edge_trim_seconds, (int, float))
        or not isfinite(edge_trim_seconds)
        or edge_trim_seconds < 0
    ):
        raise ValueError("edge_trim_seconds negatif olmayan sonlu sayı olmalıdır.")

    feature_extraction = config["feature_extraction"]
    expected_feature_extraction = {
        "feature_schema_version": 1,
        "method": "welch",
        "nperseg": 256,
        "noverlap": 128,
        "nfft": 256,
        "window": "hann",
        "detrend": "constant",
        "scaling": "density",
        "average": "mean",
        "total_power_band": [4, 30],
        "region_psd_aggregation": "mean_after_channel_psd",
        "extreme_ratio_absolute_threshold": 100.0,
    }
    mismatched_features = sorted(
        field for field, expected in expected_feature_extraction.items()
        if feature_extraction.get(field) != expected
    )
    if mismatched_features:
        raise ValueError(
            "Welch özellik politikasıyla uyuşmayan alanlar: "
            + ", ".join(mismatched_features)
        )
    epsilon = feature_extraction.get("epsilon")
    if not isinstance(epsilon, (int, float)) or not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("feature_extraction epsilon pozitif ve sonlu olmalıdır.")
    if config["evaluation"].get("group_column") != "participant_key":
        raise ValueError(
            "Deneyler arası güvenli denek ayrımı için group_column "
            "'participant_key' olmalıdır."
        )
    if config["evaluation"].get("primary_metric") != "participant_macro_balanced_accuracy":
        raise ValueError("Ana metrik participant-macro balanced accuracy olmalıdır.")

    evaluation_protocol = config["evaluation_protocol"]
    expected_protocol = {
        "protocol_version": "participant_group_nested_cv_v1",
        "source_features": "outputs/features/features.csv",
        "source_sha256": "1176733660c797fa2ee601121779c5cc7af5f24c19320f9e6ef42662f5ce6f32",
        "outer_strategy": "leave_one_participant_out",
        "inner_strategy": "deterministic_balanced_participant_group_kfold",
        "inner_folds": 5,
        "assignment_seed": 20250716,
        "primary_metric": "participant_macro_balanced_accuracy",
        "bootstrap_unit": "participant_key",
        "bootstrap_iterations": 5000,
        "bootstrap_seed": 20250716,
        "confidence_level": 0.95,
    }
    if evaluation_protocol != expected_protocol:
        raise ValueError("Katılımcı-temelli değerlendirme protokolü v1 ile uyuşmuyor.")

    model_pilot = config["model_pilot"]
    expected_model_pilot = {
        "protocol_version": "engineering_model_pilot_v1",
        "source_features": "outputs/features/features.csv",
        "source_features_sha256": "1176733660c797fa2ee601121779c5cc7af5f24c19320f9e6ef42662f5ce6f32",
        "outer_manifest": "data/metadata/outer_loso_folds.csv",
        "outer_manifest_sha256": "791f3f6fc1ae6808cef8d15e306099fd0eae63c5e7c42bff445d6fccea53e59f",
        "inner_manifest": "data/metadata/inner_group_folds.csv",
        "inner_manifest_sha256": "bd93688d5ca80fa8202ea81c02e0a6dc692ed36bcefd31b61c51eb102c2aa2ee",
        "pilot_fold_selection": "first_outer_fold_per_experiment",
        "pilot_experiments": [2, 3],
        "label_mapping": {"attentive": 0, "distracted_dual_task": 1},
        "feature_count": 65,
        "sample_weight_policy": "equal_participant_condition_total_mean_one",
        "random_seed": 42,
        "logistic_regression": {
            "C": 1.0, "solver": "lbfgs", "max_iter": 5000, "class_weight": None,
        },
        "linear_svm": {
            "C": 1.0, "dual": "auto", "max_iter": 10000, "class_weight": None,
        },
        "random_forest": {
            "n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1,
            "class_weight": None, "n_jobs": -1,
        },
    }
    if model_pilot != expected_model_pilot:
        raise ValueError("Temel model mühendislik pilotu sabit v1 ayarlarıyla uyuşmuyor.")

    nested = config["nested_benchmark"]
    if nested.get("protocol_version") != "nested_engineering_benchmark_v1":
        raise ValueError("Nested benchmark protokol sürümü geçersiz.")
    if nested.get("outer_folds") != [0, 30] or nested.get("inner_folds") != 5:
        raise ValueError("Nested benchmark yalnızca outer 0/30 ve beş inner fold kullanmalıdır.")
    if nested.get("feature_count") != 65 or nested.get("label_mapping") != {
        "attentive": 0, "distracted_dual_task": 1,
    }:
        raise ValueError("Nested benchmark özellik/etiket politikası geçersiz.")
    expected_candidate_ids = {
        "logistic_regression": ["LR01", "LR02", "LR03", "LR04"],
        "linear_svm": ["SVM01", "SVM02", "SVM03", "SVM04"],
        "random_forest": ["RF01", "RF02", "RF03", "RF04"],
    }
    actual_ids = {
        model: [candidate.get("candidate_id") for candidate in nested["models"][model]["candidates"]]
        for model in expected_candidate_ids
    }
    if actual_ids != expected_candidate_ids:
        raise ValueError("Nested benchmark candidate grid kimlikleri değiştirilemez.")
    if nested.get("selection_metric") != "participant_macro_balanced_accuracy":
        raise ValueError("Nested seçim metriği participant-macro balanced accuracy olmalıdır.")
    rbf = nested["rbf_scaling"]
    if rbf.get("train_sizes") != [5000, 10000, 20000] or rbf.get("probability") is not False:
        raise ValueError("RBF ölçeklenebilirlik benchmark kapsamı geçersiz.")

    full_loso = config["full_loso"]
    expected_full_loso = {
        "protocol_version": "full_nested_loso_v1",
        "source_features": "outputs/features/features.csv",
        "source_features_sha256": "1176733660c797fa2ee601121779c5cc7af5f24c19320f9e6ef42662f5ce6f32",
        "outer_manifest": "data/metadata/outer_loso_folds.csv",
        "outer_manifest_sha256": "791f3f6fc1ae6808cef8d15e306099fd0eae63c5e7c42bff445d6fccea53e59f",
        "inner_manifest": "data/metadata/inner_group_folds.csv",
        "inner_manifest_sha256": "bd93688d5ca80fa8202ea81c02e0a6dc692ed36bcefd31b61c51eb102c2aa2ee",
        "outer_fold_count": 58, "inner_fold_count": 5, "feature_count": 65,
        "label_mapping": {"attentive": 0, "distracted_dual_task": 1},
        "random_seed": 42,
        "sample_weight_policy": "equal_participant_condition_total_mean_one",
        "scaler_policy": "fit_on_current_training_fold_only",
        "selection_policy": "participant_macro_ba_then_std_complexity_candidate_id",
        "probability_threshold": 0.5, "decision_threshold": 0.0,
        "checkpoint_root": "outputs/checkpoints/full_loso", "disk_safety_factor": 1.5,
    }
    if full_loso != expected_full_loso:
        raise ValueError("Tam nested LOSO çalıştırıcı config'i sabit v1 protokolüyle uyuşmuyor.")

    calibration = config["calibration_pilot"]
    expected_calibration = {
        "protocol_version": "group_disjoint_calibration_pilot_v1",
        "source_features": "outputs/features/features.csv",
        "source_features_sha256": "1176733660c797fa2ee601121779c5cc7af5f24c19320f9e6ef42662f5ce6f32",
        "inner_manifest": "data/metadata/inner_group_folds.csv",
        "inner_manifest_sha256": "bd93688d5ca80fa8202ea81c02e0a6dc692ed36bcefd31b61c51eb102c2aa2ee",
        "full_loso_predictions": "outputs/predictions/full_loso_predictions.csv",
        "full_loso_predictions_sha256": "2ac480c4bb4fd2062fdea5ca5de093fb02dd55a2b598ca74ac0b29ec5f353c88",
        "full_loso_complete": "outputs/checkpoints/full_loso_complete.json",
        "full_loso_complete_sha256": "c4a57b49b3a50c95526a8142e6a89b86dbe22329e5eb1433f1701a88a4ad9807",
        "full_loso_run_signature": "30cd12dae6311edebd08d5c15b1743c47c014e9ea0843bb91534764312776cbd",
        "full_loso_checkpoint_root": "outputs/checkpoints/full_loso",
        "checkpoint_root": "outputs/checkpoints/calibration_pilot",
        "pilot_outer_folds": [0, 30],
        "inner_folds": 5,
        "model_methods": {
            "logistic_regression": ["IDENTITY", "SIGMOID", "ISOTONIC"],
            "linear_svm": ["SIGMOID", "ISOTONIC"],
            "random_forest": ["IDENTITY", "SIGMOID", "ISOTONIC"],
        },
        "primary_selection_metric": "participant_macro_brier",
        "selection_tolerance": 1.0e-6,
        "method_complexity": {"IDENTITY": 0, "SIGMOID": 1, "ISOTONIC": 2},
        "metric_clipping_epsilon": 1.0e-6,
        "ece_bins": 10,
        "sample_weight_policy": "equal_participant_condition_total_mean_one",
        "sigmoid": {
            "C": 1.0, "solver": "lbfgs", "max_iter": 5000,
            "class_weight": None, "random_state": 42,
        },
    }
    if calibration != expected_calibration:
        raise ValueError("Group-disjoint kalibrasyon pilotu sabit v1 ayarlarıyla uyuşmuyor.")

    soft_voting = config["soft_voting_pilot"]
    expected_soft_voting = {
        "protocol_version": "group_disjoint_soft_voting_pilot_v1",
        "pilot_outer_folds": [0, 30],
        "inner_folds": 5,
        "model_order": ["logistic_regression", "linear_svm", "random_forest"],
        "weight_grid_denominator": 10,
        "include_exact_uniform": True,
        "primary_selection_metric": "participant_macro_brier",
        "selection_tolerance": 1.0e-6,
        "metric_clipping_epsilon": 1.0e-6,
        "ece_bins": 10,
        "base_loso_run_signature": "30cd12dae6311edebd08d5c15b1743c47c014e9ea0843bb91534764312776cbd",
        "calibration_run_signature": "bbc375275a8f0d31bf41b57e3fde19ea53a6e07b0c438a494cefb7828a8b4946",
        "calibration_config_sha256": "11ed67b02836aaea32d99b684104f10fca83a088257c54fd22384ac63c7a7b88",
        "full_calibration_run_signature": "c6678e5b6ab78dd8e45126d2a4479e8b295603c6f56dc43e53453977e7cc6422",
        "inner_manifest": "data/metadata/inner_group_folds.csv",
        "inner_manifest_sha256": "bd93688d5ca80fa8202ea81c02e0a6dc692ed36bcefd31b61c51eb102c2aa2ee",
        "full_loso_predictions": "outputs/predictions/full_loso_predictions.csv",
        "full_loso_predictions_sha256": "2ac480c4bb4fd2062fdea5ca5de093fb02dd55a2b598ca74ac0b29ec5f353c88",
        "full_loso_complete": "outputs/checkpoints/full_loso_complete.json",
        "full_loso_complete_sha256": "c4a57b49b3a50c95526a8142e6a89b86dbe22329e5eb1433f1701a88a4ad9807",
        "full_loso_checkpoint_root": "outputs/checkpoints/full_loso",
        "full_calibration_selected_methods": "outputs/metrics/full_calibration_selected_methods.csv",
        "full_calibration_selected_methods_sha256": "1e435f18c812b7d925c5253d943dd4267d709fca66097120f03b83dbcf0b8dc9",
        "full_calibration_predictions": "outputs/predictions/full_calibration_predictions.csv",
        "full_calibration_predictions_sha256": "a1b5db2ace784f7db8a8e635fd3fb014256f994466286ae4102d86c3190eaebc",
        "full_calibration_summary": "outputs/metrics/full_calibration_summary.json",
        "full_calibration_summary_sha256": "37df13e7927dca614326585b48077e8983a1b7871d5bd931e0c4b05cf53f4f25",
        "full_calibration_complete": "outputs/checkpoints/full_calibration_complete.json",
        "full_calibration_complete_sha256": "edbfb77534d0cd2a6cecfb1dc9651c59770e5c4fa881cdaaf213a0c81c2c7860",
        "full_calibration_checkpoint_root": "outputs/checkpoints/full_calibration",
        "checkpoint_root": "outputs/checkpoints/soft_voting_pilot",
    }
    if soft_voting != expected_soft_voting:
        raise ValueError("Soft-voting pilot config'i sabit v1 protokolüyle uyuşmuyor.")

    bootstrap = config["soft_voting_bootstrap"]
    expected_bootstrap = {
        "protocol_version": "paired_participant_soft_voting_bootstrap_v1",
        "analysis_schema_version": 1,
        "source_mode": "VERIFIED_FOLD_CHECKPOINT_METRICS",
        "full_soft_voting_checkpoint_root": "outputs/checkpoints/full_soft_voting",
        "full_soft_voting_complete": "outputs/checkpoints/full_soft_voting_complete.json",
        "full_soft_voting_complete_sha256": "037dcca7a16932f768772c7f5f71e8c44cbf91c4b56933a1bdfc0a521e171f49",
        "full_soft_voting_run_signature": "e92991a81e5de3424e34a8345e12fc3d28b30dc159f9698c6c62354cb9edaf9a",
        "fold_marker_map_sha256": "3447587ac5afce348cf8ea54ec7d575f85ce06e654a7200e3eb0f92cb0167537",
        "selected_metrics_crosscheck": "outputs/metrics/full_soft_voting_metrics.csv",
        "selected_metrics_crosscheck_sha256": "4dd55808a895eeae3a33618b11c415bb356405a3da0e307d76f133d94569401b",
        "full_soft_voting_summary": "outputs/metrics/full_soft_voting_summary.json",
        "full_soft_voting_summary_sha256": "40d7bd30ef4d374be819a9d10eb215634b7519ece70e5f4cf3b03f86043325bc",
        "bootstrap_resamples": 20_000,
        "confidence_level": 0.95,
        "seed": 20_261_022,
        "ci_method": "percentile",
        "tie_tolerance": 1.0e-12,
        "float_validation_tolerance": 1.0e-14,
    }
    if bootstrap != expected_bootstrap:
        raise ValueError("Soft-voting bootstrap config'i sabit v1 protokolüyle uyuşmuyor.")

    audit = config["uncertainty_audit"]
    if (
        audit.get("protocol_version") != "calibrated_lr_uncertainty_audit_v1"
        or audit.get("primary_model") != "calibrated_logistic_regression"
        or audit.get("positive_class") != "distracted_dual_task"
        or audit.get("classification_threshold") != 0.5
        or audit.get("entropy_epsilon") != 1.0e-12
        or audit.get("uncertainty_signals") != [
            "lr_normalized_entropy", "lr_margin_uncertainty",
            "model_probability_std", "model_probability_range",
        ]
        or audit.get("coverage_levels") != [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        or audit.get("bin_count") != 10
        or audit.get("bin_closure") != "left_closed_right_open_last_closed"
    ):
        raise ValueError("Uncertainty audit sabit betimleyici v1 protokolüyle uyuşmuyor.")

    temporal = config["temporal_pilot"]
    temporal_expected = {
        "protocol_version": "group_disjoint_temporal_attention_pilot_v1",
        "state_transition_schema_version": 1,
        "primary_probability": "calibrated_logistic_regression",
        "positive_class": "distracted_dual_task",
        "pilot_outer_folds": [0, 30],
        "sampling_rate": 128,
        "ewma_alphas": [0.20, 0.35, 0.50],
        "distraction_thresholds": [0.55, 0.60, 0.65, 0.70],
        "required_consecutive_windows": [3, 5, 8],
        "uncertainty_policies": ["NONE", "SUPPRESS_ON_VOTE_DISAGREEMENT"],
        "recovery_threshold": 0.45,
        "required_recovery_windows": 3,
        "selection_tolerance": 1.0e-6,
        "base_loso_run_signature": "30cd12dae6311edebd08d5c15b1743c47c014e9ea0843bb91534764312776cbd",
        "full_calibration_run_signature": "c6678e5b6ab78dd8e45126d2a4479e8b295603c6f56dc43e53453977e7cc6422",
        "uncertainty_audit_run_signature": "82b3b7b2589a6b8c41a7ffd2acacb834c8d78c9fd129be63c468e3a448ae24c1",
        "inner_manifest": "data/metadata/inner_group_folds.csv",
        "inner_manifest_sha256": "bd93688d5ca80fa8202ea81c02e0a6dc692ed36bcefd31b61c51eb102c2aa2ee",
        "full_loso_checkpoint_root": "outputs/checkpoints/full_loso",
        "full_calibration_checkpoint_root": "outputs/checkpoints/full_calibration",
        "full_calibration_complete": "outputs/checkpoints/full_calibration_complete.json",
        "full_calibration_complete_sha256": "edbfb77534d0cd2a6cecfb1dc9651c59770e5c4fa881cdaaf213a0c81c2c7860",
        "uncertainty_predictions": "outputs/predictions/uncertainty_audit_predictions.csv",
        "uncertainty_predictions_sha256": "6d65d7e9b189842d2e9536a84442b5b48fbfd9bb960de6404ca01e1c8ebda338",
        "uncertainty_summary": "outputs/metrics/uncertainty_audit_summary.json",
        "uncertainty_summary_sha256": "0bd8c59ca5a2f620bb160c875f4f64202f3787dd75937575a893c716bd0c71ad",
        "uncertainty_complete": "outputs/checkpoints/uncertainty_audit_complete.json",
        "uncertainty_complete_sha256": "c05951265e3cec3bae14e4cba508a6ff1240db34c02e5d9ee2aa2cd4fa044641",
        "checkpoint_root": "outputs/checkpoints/temporal_pilot",
    }
    if temporal != temporal_expected:
        raise ValueError("Temporal pilot config'i sabit group-disjoint v1 protokolüyle uyuşmuyor.")

    temporal_bootstrap = config["temporal_bootstrap"]
    temporal_bootstrap_expected = {
        "protocol_version": "paired_participant_temporal_bootstrap_v1",
        "analysis_schema_version": 1,
        "participant_metrics": "outputs/metrics/full_temporal_participant_metrics.csv",
        "participant_metrics_sha256": "7d08845f5e481911c8b9c83bd129dc404de2522f2ad4a247588410ed90ea8106",
        "full_temporal_summary": "outputs/metrics/full_temporal_summary.json",
        "full_temporal_summary_sha256": "bc084ea1a4a63864a0637159bb0367ac6bf94234043a733ebf5450f571a62825",
        "full_temporal_complete": "outputs/checkpoints/full_temporal_complete.json",
        "full_temporal_complete_sha256": "c784f00f0766adc3721ce7d2c89526563de05cf15640f634e8704d74ecef5f7d",
        "recording_metrics": "outputs/metrics/full_temporal_recording_metrics.csv",
        "recording_metrics_sha256": "0092fd4865c5ee5ae8c32fbce5cdca541bc59204062e7320410b71347a14d73f",
        "full_temporal_run_signature": "a9cde9e09015d757609c7b4588adeb2bbb2f1d4e8930a86a57de6676a7de6824",
        "temporal_config_sha256": "7373b76db3c71acd642c037920bd3c7094611677fe89c659101dff59743808ca",
        "bootstrap_resamples": 20_000,
        "confidence_level": 0.95,
        "seed": 20_261_023,
        "ci_method": "percentile",
        "tie_tolerance": 1.0e-12,
        "validation_tolerance": 1.0e-12,
    }
    if temporal_bootstrap != temporal_bootstrap_expected:
        raise ValueError("Temporal bootstrap config'i sabit participant-paired v1 protokolüyle uyuşmuyor.")

    validate_offline_replay_config(config["offline_replay"])

    exclusions = config["window_exclusions"]
    expected_exclusions = {
        "enabled": True,
        "policy": "paired_overlap_safe_near_zero_exclusion_v1",
        "manifest": "data/metadata/window_exclusions.csv",
        "source_invalid_count": 154,
        "total_excluded_window_count": 380,
        "expected_final_window_count": 81_152,
    }
    if exclusions != expected_exclusions:
        raise ValueError("Pencere dışlama politikası doğrulanmış v1 ayarlarıyla uyuşmuyor.")

    eda = config["eda"]
    expected_eda = {
        "source_features": "outputs/features/features.csv",
        "source_sha256": "1176733660c797fa2ee601121779c5cc7af5f24c19320f9e6ef42662f5ce6f32",
        "difference_direction": "distracted_dual_task_minus_attentive",
        "bootstrap_iterations": 5000,
        "bootstrap_seed": 20250715,
        "confidence_level": 0.95,
        "wilcoxon_zero_method": "wilcox",
        "fdr_alpha": 0.05,
        "high_correlation_threshold": 0.90,
        "low_variance_relative_threshold": 1.0e-12,
        "outlier_iqr_multiplier": 1.5,
    }
    if eda != expected_eda:
        raise ValueError("Katılımcı-temelli EDA ayarları doğrulanmış yapılandırmayla uyuşmuyor.")

    preprocessing = config["preprocessing"]
    expected_preprocessing = {
        "input_data": "dataset_preprocessed",
        "reference_mode": "common_average_reference",
        "sensitivity_reference_modes": ["none"],
        "additional_filtering": False,
        "signal_unit_after_mne": "V",
        "expected_channels": 64,
        "expected_sampling_rate": 128,
    }
    mismatched = sorted(
        field
        for field, expected in expected_preprocessing.items()
        if preprocessing.get(field) != expected
    )
    if mismatched:
        raise ValueError(
            "Ön işleme politikasıyla uyuşmayan alanlar: " + ", ".join(mismatched)
        )
    if config["decision_support"].get("thresholds_provisional") is not True:
        raise ValueError("Doğrulanmamış karar eşikleri geçici olarak işaretlenmelidir.")

    quality_control = config["quality_control"]
    if quality_control.get("thresholds_provisional") is not True:
        raise ValueError("QC eşikleri geçici olarak işaretlenmelidir.")
    positive_qc_fields = (
        "expected_sfreq",
        "expected_eeg_channels",
        "minimum_duration_seconds",
        "sample_duration_seconds",
        "flat_peak_to_peak_threshold_volts",
        "amplitude_warning_threshold_volts",
    )
    if any(float(quality_control.get(field, 0)) <= 0 for field in positive_qc_fields):
        raise ValueError("Bütün QC eşikleri pozitif olmalıdır.")

    nyquist = config["sampling_rate"] / 2
    for name, limits in config["frequency_bands"].items():
        if not isinstance(limits, list) or len(limits) != 2:
            raise ValueError(f"{name} bandı [alt, üst] biçiminde olmalıdır.")
        low, high = limits
        if not 0 < low < high < nyquist:
            raise ValueError(f"{name} bandı Nyquist sınırları içinde değildir.")
