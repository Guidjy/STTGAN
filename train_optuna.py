#!/usr/bin/env python

import argparse
import gc
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault(
    "TF_XLA_FLAGS",
    "--tf_xla_enable_xla_devices=false --tf_xla_auto_jit=0",
)

import numpy as np
import optuna
import pandas as pd
import tensorflow as tf
from optuna.samplers import TPESampler
from catboost import CatBoostClassifier
from rich.live import Live
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedShuffleSplit,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from tgan.model import TGANModel


logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
logging.getLogger().setLevel(logging.WARNING)
for handler in logging.getLogger().handlers:
    handler.setLevel(logging.WARNING)
logger.setLevel(logging.WARNING)
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("tgan.model").setLevel(logging.ERROR)

# Set via --seed; passed to the per-scenario child processes through this env var.
SEED_ENV_VAR = "STTGAN_SEED"
SEED = int(os.getenv(SEED_ENV_VAR, "42"))
np.random.seed(SEED)
tf.random.set_seed(SEED)

ACTIVE_DATASET = "ckd"

DATASET_CONFIGS = {
    "ckd": {
        "data_subdir": "ckd",
        "file_prefix": "ckd",
        "label_column": "CKD progression",
        "continuous_columns": ["BMI", "Hb", "Alb", "Cr", "UPCR"],
        "preprocess_script": "preprocess/pre_ckd.py",
        "results_subdir": None,
    },
    "diabetes": {
        "data_subdir": "diabetes",
        "file_prefix": "diabetes",
        "label_column": "Outcome",
        "continuous_columns": [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ],
        "preprocess_script": "preprocess/pre_diabetes.py",
        "results_subdir": "diabetes",
    },
    "cardiovascular": {
        "data_subdir": "cardiovascular",
        "file_prefix": "cardiovascular",
        "label_column": "target",
        "continuous_columns": [
            "age",
            "restingBP",
            "serumcholestrol",
        ],
        "preprocess_script": "preprocess/pre_cardiovascular.py",
        "results_subdir": "cardiovascular",
    },
    "heart": {
        "data_subdir": "heart",
        "file_prefix": "heart",
        "label_column": "HeartDisease",
        "continuous_columns": [
            "Age",
            "RestingBP",
            "Cholesterol",
            "MaxHR",
            "Oldpeak",
        ],
        "preprocess_script": "preprocess/pre_heart.py",
        "results_subdir": "heart",
    },
}

if ACTIVE_DATASET not in DATASET_CONFIGS:
    raise ValueError(
        f"Dataset ativo desconhecido: {ACTIVE_DATASET}. "
        f"Opcoes: {sorted(DATASET_CONFIGS)}"
    )

DATASET_CONFIG = DATASET_CONFIGS[ACTIVE_DATASET]
DATASET_NAME = ACTIVE_DATASET
DATASET_FILE_PREFIX = DATASET_CONFIG["file_prefix"]
LABEL_COLUMN = DATASET_CONFIG["label_column"]
CONTINUOUS_COLUMNS = list(DATASET_CONFIG["continuous_columns"])
LABEL_PERCENTAGES = list(range(100, 0, -10))
METHODS = ["pseudo_labeling", "fixmatch", "flexmatch", "c3_match"]
BASIC_METHODS = ["pseudo_labeling", "fixmatch", "flexmatch"]
BASIC_LABEL_PERCENTAGES = list(range(10, 101, 10))

DATA_DIR = PROJECT_ROOT / "data" / DATASET_CONFIG["data_subdir"]
VALIDATION_PATH = DATA_DIR / f"{DATASET_FILE_PREFIX}_validation.csv"
TEST_PATH = DATA_DIR / f"{DATASET_FILE_PREFIX}_test.csv"
# Set via --output-dir; passed to the per-scenario child processes through this env var.
OUTPUT_DIR_ENV_VAR = "STTGAN_OUTPUT_DIR"
OUTPUT_DIR_OVERRIDE = os.getenv(OUTPUT_DIR_ENV_VAR) or None
if OUTPUT_DIR_OVERRIDE:
    RESULTS_ROOT = Path(OUTPUT_DIR_OVERRIDE).resolve()
    OPTUNA_ROOT = RESULTS_ROOT / "optuna_work"
else:
    OPTUNA_ROOT = PROJECT_ROOT / f"output_optuna_{DATASET_NAME}"
    RESULTS_ROOT = PROJECT_ROOT / "output" / "results"
    if DATASET_CONFIG["results_subdir"]:
        RESULTS_ROOT = RESULTS_ROOT / DATASET_CONFIG["results_subdir"]

N_TRIALS = 50
N_JOBS = 1
TIMEOUT = None
SHOW_PROGRESS_BAR = False

FIXED_CONFIG = {
    "continuous_columns": CONTINUOUS_COLUMNS,
    "label_column": LABEL_COLUMN,
    "max_epoch": 80,
    "steps_per_epoch": None,
    "save_checkpoints": False,
    "save_diagnostics": False,
    "log_interval": 10,
    "optimizer": "Adam",
    "gen_steps": 1,
    "abort_on_instability": True,
}


@dataclass
class ExperimentContext:
    method: str
    labeled_percentage: int
    train_path: Path
    validation_path: Path
    experiment_dir: Path
    train_df: pd.DataFrame
    validation_df: pd.DataFrame
    feature_columns: list[str]
    y_validation: np.ndarray
    baseline_validation_f1: float | None = None
    baseline_validation_auc: float | None = None
    v8_baseline_validation_f1: float | None = None
    v8_baseline_validation_auc: float | None = None
    baseline_primary_validation_f1: float | None = None
    v9_baseline_validation_f1: float | None = None
    v9_baseline_validation_auc: float | None = None
    v9_baseline_validation_f1_q25: float | None = None
    c3_baseline_metrics: dict | None = None
    baseline_primary_validation_auc: float | None = None
    best_score: float = float('-inf')
    best_trial_number: int | None = None
    best_synthetic_data: pd.DataFrame | None = None
    closest_candidate_violation: float = float("inf")
    closest_candidate_score: float = float("-inf")
    closest_candidate_trial_number: int | None = None
    closest_candidate_synthetic_data: pd.DataFrame | None = None


def load_context(method: str, labeled_percentage: int) -> ExperimentContext:
    train_path = DATA_DIR / (
        f"{DATASET_FILE_PREFIX}_train_{labeled_percentage}.csv"
    )
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}. "
            f"Run {DATASET_CONFIG['preprocess_script']} first."
        )
    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {VALIDATION_PATH}. "
            f"Run {DATASET_CONFIG['preprocess_script']} first."
        )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(VALIDATION_PATH)

    if LABEL_COLUMN not in train_df.columns or LABEL_COLUMN not in validation_df.columns:
        raise ValueError(f"Target column not found: {LABEL_COLUMN}")

    validation_df = validation_df.loc[
        validation_df[LABEL_COLUMN].isin([0, 1])
    ].copy()
    if validation_df.empty:
        raise ValueError("Validation data has no samples labeled 0 or 1.")

    feature_columns = [column for column in train_df.columns if column != LABEL_COLUMN]
    missing_columns = set(feature_columns) - set(validation_df.columns)
    if missing_columns:
        raise ValueError(
            "Validation is missing feature columns: "
            f"{sorted(missing_columns)}"
        )

    experiment_dir = OPTUNA_ROOT / method / f"labels_{labeled_percentage}"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 100)
    logger.info(
        "METHOD=%s | LABELED=%s%% | TRAIN=%s | VALIDATION=%s",
        method,
        labeled_percentage,
        train_df.shape,
        validation_df.shape,
    )
    logger.info("Test set reserved for final evaluation: %s", TEST_PATH)
    logger.info(
        "Training labels: %s known, %s unlabeled",
        int(train_df[LABEL_COLUMN].isin([0, 1]).sum()),
        int((train_df[LABEL_COLUMN] == -1).sum()),
    )
    logger.info(
        "Validation label distribution: %s",
        np.bincount(validation_df[LABEL_COLUMN].astype(int).to_numpy()),
    )

    return ExperimentContext(
        method=method,
        labeled_percentage=labeled_percentage,
        train_path=train_path,
        validation_path=VALIDATION_PATH,
        experiment_dir=experiment_dir,
        train_df=train_df,
        validation_df=validation_df,
        feature_columns=feature_columns,
        y_validation=validation_df[LABEL_COLUMN].astype(int).to_numpy(),
    )


def suggest_semi_supervised_parameters(
    trial: optuna.trial.Trial, method: str
) -> dict:
    if method == "pseudo_labeling":
        return {
            "pseudo_label_confidence": trial.suggest_float(
                "pseudo_label_confidence", 0.6, 0.99
            ),
            "pseudo_label_interval": trial.suggest_int(
                "pseudo_label_interval", 1, 10
            ),
            "pseudo_label_start_epoch": trial.suggest_int(
                "pseudo_label_start_epoch", 0, 10
            ),
            "fixmatch_weak_strength": 0.5,
            "fixmatch_strong_strength": 1.0,
        }

    if method == "fixmatch":
        return {
            "pseudo_label_confidence": 0.85,
            "pseudo_label_interval": 5,
            "pseudo_label_start_epoch": 5,
            "fixmatch_weak_strength": trial.suggest_float(
                "fixmatch_weak_strength", 0.0, 1.0
            ),
            "fixmatch_strong_strength": None,
            "flexmatch_base_threshold": 0.95,
            "flexmatch_warmup_epochs": 5,
            "flexmatch_min_threshold_scale": 0.5,
            "flexmatch_ema_momentum": 0.99,
            "flexmatch_unsup_weight": 1.0,
        }

    if method == "flexmatch":
        return {
            "pseudo_label_confidence": 0.85,
            "pseudo_label_interval": 5,
            "pseudo_label_start_epoch": 5,
            "fixmatch_weak_strength": trial.suggest_float(
                "fixmatch_weak_strength", 0.0, 1.0
            ),
            "fixmatch_strong_strength": None,
            "flexmatch_base_threshold": trial.suggest_categorical(
                "flexmatch_base_threshold", [0.85, 0.9, 0.95]
            ),
            "flexmatch_warmup_epochs": trial.suggest_categorical(
                "flexmatch_warmup_epochs", [3, 5, 10]
            ),
            "flexmatch_min_threshold_scale": trial.suggest_categorical(
                "flexmatch_min_threshold_scale", [0.4, 0.5, 0.6]
            ),
            "flexmatch_ema_momentum": trial.suggest_categorical(
                "flexmatch_ema_momentum", [0.9, 0.99, 0.995]
            ),
            "flexmatch_unsup_weight": trial.suggest_categorical(
                "flexmatch_unsup_weight", [0.25, 0.5, 1.0]
            ),
        }

    if method == "c3_match":
        return {
            "pseudo_label_confidence": 0.85,
            "pseudo_label_interval": 5,
            "pseudo_label_start_epoch": 5,
            "fixmatch_weak_strength": trial.suggest_float(
                "fixmatch_weak_strength", 0.1, 0.6
            ),
            "fixmatch_strong_strength": None,
            "c3_ema_momentum": trial.suggest_categorical(
                "c3_ema_momentum", [0.99, 0.995, 0.999]
            ),
            "c3_teacher_blend": trial.suggest_categorical(
                "c3_teacher_blend", [0.35, 0.5, 0.65]
            ),
            "c3_unsup_weight": trial.suggest_categorical(
                "c3_unsup_weight", [0.5, 1.0, 2.0]
            ),
            "c3_confidence_center": trial.suggest_categorical(
                "c3_confidence_center", [0.70, 0.75, 0.80, 0.85]
            ),
            "c3_auc_weight": trial.suggest_categorical(
                "c3_auc_weight", [0.10, 0.25, 0.50]
            ),
            "c3_f1_weight": trial.suggest_categorical(
                "c3_f1_weight", [0.10, 0.25, 0.50]
            ),
            "c3_mmd_weight": trial.suggest_categorical(
                "c3_mmd_weight", [0.25, 0.5, 1.0, 2.0]
            ),
            "c3_generator_utility_weight": trial.suggest_categorical(
                "c3_generator_utility_weight", [0.25, 0.5, 1.0]
            ),
            "c3_step_budget_ratio": trial.suggest_categorical(
                "c3_step_budget_ratio", [0.1, 0.25, 0.5, 0.75, 1.0]
            ),
        }


def _normalized_quantile_distance(real_values, synthetic_values) -> float:
    real_values = pd.to_numeric(real_values, errors="coerce").dropna().to_numpy()
    synthetic_values = pd.to_numeric(synthetic_values, errors="coerce").dropna().to_numpy()
    if len(real_values) == 0 or len(synthetic_values) == 0:
        return 1.0
    quantiles = np.linspace(0.01, 0.99, 99)
    real_quantiles = np.quantile(real_values, quantiles)
    synthetic_quantiles = np.quantile(synthetic_values, quantiles)
    scale = np.subtract(*np.quantile(real_values, [0.75, 0.25]))
    if scale <= 1e-8:
        scale = np.std(real_values)
    if scale <= 1e-8:
        scale = 1.0
    return float(np.mean(np.abs(real_quantiles - synthetic_quantiles)) / scale)


def compute_c3_fidelity_metrics(
    real_df: pd.DataFrame, synthetic_df: pd.DataFrame, feature_columns: list[str]
) -> dict:
    marginal_distances = [
        _normalized_quantile_distance(real_df[column], synthetic_df[column])
        for column in feature_columns
    ]
    conditional_distances = []
    for class_id in (0, 1):
        real_class = real_df.loc[real_df[LABEL_COLUMN] == class_id]
        synthetic_class = synthetic_df.loc[synthetic_df[LABEL_COLUMN] == class_id]
        if len(real_class) == 0 or len(synthetic_class) == 0:
            conditional_distances.append(1.0)
            continue
        conditional_distances.extend(
            _normalized_quantile_distance(real_class[column], synthetic_class[column])
            for column in feature_columns
        )

    real_numeric = real_df[feature_columns].apply(pd.to_numeric, errors="coerce")
    synthetic_numeric = synthetic_df[feature_columns].apply(pd.to_numeric, errors="coerce")
    real_corr = np.nan_to_num(real_numeric.corr().to_numpy(), nan=0.0)
    synthetic_corr = np.nan_to_num(synthetic_numeric.corr().to_numpy(), nan=0.0)
    correlation_error = float(np.mean(np.abs(real_corr - synthetic_corr)))
    marginal_distance = float(np.mean(marginal_distances))
    conditional_distance = float(np.mean(conditional_distances))
    fidelity_score = float(
        np.exp(-0.5 * marginal_distance - 0.5 * conditional_distance - correlation_error)
    )
    return {
        "fidelity_score": fidelity_score,
        "marginal_quantile_distance": marginal_distance,
        "conditional_quantile_distance": conditional_distance,
        "correlation_error": correlation_error,
    }


def _v8_empirical_ks_distance(real_values, synthetic_values) -> float:
    real = pd.to_numeric(real_values, errors="coerce").dropna().to_numpy()
    synthetic = pd.to_numeric(
        synthetic_values, errors="coerce"
    ).dropna().to_numpy()
    if not len(real) or not len(synthetic):
        return 1.0
    support = np.sort(np.unique(np.concatenate([real, synthetic])))
    real_cdf = np.searchsorted(np.sort(real), support, side="right") / len(real)
    synthetic_cdf = (
        np.searchsorted(np.sort(synthetic), support, side="right")
        / len(synthetic)
    )
    return float(np.max(np.abs(real_cdf - synthetic_cdf)))


def compute_v8_fidelity_metrics(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    feature_columns: list[str],
) -> dict:
    legacy = compute_c3_fidelity_metrics(
        real_df, synthetic_df, feature_columns
    )
    real_numeric = real_df[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    synthetic_numeric = synthetic_df[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    medians = real_numeric.median().fillna(0.0)
    real_numeric = real_numeric.fillna(medians)
    synthetic_numeric = synthetic_numeric.fillna(medians)
    first_quartile = real_numeric.quantile(0.25)
    third_quartile = real_numeric.quantile(0.75)
    scale = (third_quartile - first_quartile).abs()
    fallback = real_numeric.std().replace(0.0, 1.0).fillna(1.0)
    scale = scale.where(scale > 1e-8, fallback).replace(0.0, 1.0)
    scaled_real = np.clip(
        ((real_numeric - medians) / scale).to_numpy(np.float64),
        -12.0,
        12.0,
    )
    scaled_synthetic = np.clip(
        ((synthetic_numeric - medians) / scale).to_numpy(np.float64),
        -12.0,
        12.0,
    )

    ks_distance = float(np.mean([
        _v8_empirical_ks_distance(
            real_df[column], synthetic_df[column]
        )
        for column in feature_columns
    ]))
    synthetic_to_real = _v7_min_reference_distance(
        scaled_synthetic, scaled_real
    )
    real_to_synthetic = _v7_min_reference_distance(
        scaled_real, scaled_synthetic
    )
    bidirectional_nn_distance = float(
        0.5 * np.mean(synthetic_to_real)
        + 0.5 * np.mean(real_to_synthetic)
    )
    synthetic_nn_distance_p05 = float(
        np.percentile(synthetic_to_real, 5)
    )
    coverage_score = float(np.exp(-bidirectional_nn_distance))

    balanced_size = min(len(scaled_real), len(scaled_synthetic))
    rng = np.random.default_rng(SEED)
    real_indices = rng.choice(
        len(scaled_real), size=balanced_size, replace=False
    )
    synthetic_indices = rng.choice(
        len(scaled_synthetic), size=balanced_size, replace=False
    )
    origin_features = np.concatenate(
        [scaled_real[real_indices], scaled_synthetic[synthetic_indices]],
        axis=0,
    )
    origin_targets = np.concatenate(
        [np.zeros(balanced_size), np.ones(balanced_size)]
    ).astype(np.int32)
    try:
        X_origin_train, X_origin_test, y_origin_train, y_origin_test = (
            train_test_split(
                origin_features,
                origin_targets,
                test_size=0.30,
                random_state=SEED,
                stratify=origin_targets,
            )
        )
        detector = LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED
        )
        detector.fit(X_origin_train, y_origin_train)
        detector_auc = float(roc_auc_score(
            y_origin_test, detector.predict_proba(X_origin_test)[:, 1]
        ))
        detectability = float(
            np.clip(2.0 * abs(detector_auc - 0.5), 0.0, 1.0)
        )
    except ValueError:
        detector_auc = 1.0
        detectability = 1.0

    ks_score = 1.0 - np.clip(ks_distance, 0.0, 1.0)
    propensity_score = 1.0 - detectability
    expanded_fidelity = float(
        0.40 * legacy["fidelity_score"]
        + 0.20 * ks_score
        + 0.20 * propensity_score
        + 0.20 * coverage_score
    )
    return {
        **legacy,
        "legacy_fidelity_score": legacy["fidelity_score"],
        "fidelity_score": expanded_fidelity,
        "mean_ks_distance": ks_distance,
        "bidirectional_nn_distance": bidirectional_nn_distance,
        "synthetic_nn_distance_p05": synthetic_nn_distance_p05,
        "coverage_score": coverage_score,
        "real_synthetic_detector_auc": detector_auc,
        "real_synthetic_detectability": detectability,
    }


V3_SYNTHETIC_RATIOS = (20, 50, 80)


def _fit_v3_self_training_classifier(
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    random_seed: int = SEED,
) -> CatBoostClassifier:
    labeled_features = np.asarray(X_labeled)
    labeled_targets = np.asarray(y_labeled, dtype=np.int32)
    unlabeled_features = np.asarray(X_unlabeled)
    classifier = None
    for _ in range(6):
        classifier = CatBoostClassifier(
            iterations=100,
            verbose=0,
            random_seed=random_seed,
            allow_writing_files=False,
        )
        classifier.fit(labeled_features, labeled_targets)
        if len(unlabeled_features) == 0:
            break
        probabilities = classifier.predict_proba(unlabeled_features)
        confidence = np.max(probabilities, axis=1)
        confident_mask = confidence >= 0.75
        if not np.any(confident_mask):
            break
        pseudo_targets = np.argmax(
            probabilities[confident_mask], axis=1
        ).astype(np.int32)
        labeled_features = np.concatenate(
            [labeled_features, unlabeled_features[confident_mask]], axis=0
        )
        labeled_targets = np.concatenate(
            [labeled_targets, pseudo_targets], axis=0
        )
        unlabeled_features = unlabeled_features[~confident_mask]
    return classifier


V7_TEACHER_SEEDS = (42, 52, 62)
V7_POOL_MULTIPLIERS = (2, 3, 4)
V7_RELABEL_THRESHOLDS = (0.70, 0.80, 0.90)
V7_QUALITY_WEIGHTS = (0.55, 0.70, 0.85)


V8_PSEUDO_CONFIDENCE = 0.85
V8_MAX_DISAGREEMENT = 0.12
V8_CURATOR_MODEL_NAMES = ("logistic", "random_forest", "extra_trees")
V8_VALIDATION_MODEL_NAMES = ("logistic", "random_forest", "hist_gradient_boosting")


def _build_v8_models(random_seed: int) -> list:
    return [
        make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_seed,
            ),
        ),
        RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_seed + 101,
            n_jobs=1,
        ),
        ExtraTreesClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_seed + 202,
            n_jobs=1,
        ),
    ]


def _fit_v8_teacher_ensemble(
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    random_seed: int = SEED,
) -> list:
    labeled_features = np.asarray(X_labeled, dtype=np.float32)
    labeled_targets = np.asarray(y_labeled, dtype=np.int32)
    unlabeled_features = np.asarray(X_unlabeled, dtype=np.float32)
    models = _build_v8_models(random_seed)
    for model in models:
        model.fit(labeled_features, labeled_targets)

    if len(unlabeled_features):
        probabilities = np.asarray(
            [model.predict_proba(unlabeled_features)[:, 1] for model in models],
            dtype=np.float64,
        )
        mean_probability = np.mean(probabilities, axis=0)
        confidence = np.maximum(mean_probability, 1.0 - mean_probability)
        disagreement = np.std(probabilities, axis=0)
        accepted = (
            (confidence >= V8_PSEUDO_CONFIDENCE)
            & (disagreement <= V8_MAX_DISAGREEMENT)
        )
        if np.any(accepted):
            pseudo_targets = (mean_probability[accepted] >= 0.5).astype(np.int32)
            augmented_features = np.concatenate(
                [labeled_features, unlabeled_features[accepted]], axis=0
            )
            augmented_targets = np.concatenate(
                [labeled_targets, pseudo_targets], axis=0
            )
            models = _build_v8_models(random_seed)
            for model in models:
                model.fit(augmented_features, augmented_targets)
    return models


def _v8_committee_probabilities(
    models: list, features: np.ndarray
) -> np.ndarray:
    return np.asarray(
        [model.predict_proba(features)[:, 1] for model in models],
        dtype=np.float64,
    )


def _v7_min_reference_distance(
    candidates: np.ndarray,
    reference: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:
    if len(reference) == 0:
        return np.ones(len(candidates), dtype=np.float64)
    distances = np.empty(len(candidates), dtype=np.float64)
    for start in range(0, len(candidates), chunk_size):
        stop = min(start + chunk_size, len(candidates))
        delta = candidates[start:stop, None, :] - reference[None, :, :]
        squared = np.mean(np.square(delta), axis=2)
        distances[start:stop] = np.sqrt(np.min(squared, axis=1))
    return distances


def _v7_diverse_subset(
    candidate_indices: np.ndarray,
    quality_scores: np.ndarray,
    scaled_features: np.ndarray,
    quota: int,
    quality_weight: float,
) -> np.ndarray:
    indices = np.asarray(candidate_indices, dtype=np.int64)
    if quota <= 0 or len(indices) == 0:
        return np.empty(0, dtype=np.int64)
    if len(indices) <= quota:
        return indices

    shortlist_size = min(len(indices), max(quota, quota * 2))
    shortlist_order = np.argsort(quality_scores[indices], kind="stable")
    shortlist = indices[shortlist_order[-shortlist_size:]]
    shortlist_quality = quality_scores[shortlist]
    quality_span = np.ptp(shortlist_quality)
    if quality_span <= 1e-12:
        normalized_quality = np.ones(len(shortlist), dtype=np.float64)
    else:
        normalized_quality = (
            shortlist_quality - np.min(shortlist_quality)
        ) / quality_span

    selected_mask = np.zeros(len(shortlist), dtype=bool)
    first = int(np.argmax(shortlist_quality))
    selected_mask[first] = True
    selected_local = [first]
    minimum_distance = np.full(len(shortlist), np.inf, dtype=np.float64)

    while len(selected_local) < quota:
        last_features = scaled_features[shortlist[selected_local[-1]]]
        distance = np.sqrt(
            np.mean(
                np.square(scaled_features[shortlist] - last_features), axis=1
            )
        )
        minimum_distance = np.minimum(minimum_distance, distance)
        finite_distance = minimum_distance[~selected_mask]
        distance_scale = (
            float(np.percentile(finite_distance, 90))
            if len(finite_distance)
            else 1.0
        )
        distance_scale = max(distance_scale, 1e-8)
        normalized_diversity = np.clip(
            minimum_distance / distance_scale, 0.0, 1.0
        )
        combined = (
            quality_weight * normalized_quality
            + (1.0 - quality_weight) * normalized_diversity
        )
        combined[selected_mask] = -np.inf
        next_local = int(np.argmax(combined))
        selected_mask[next_local] = True
        selected_local.append(next_local)

    return shortlist[np.asarray(selected_local, dtype=np.int64)]


def postprocess_v7_synthetic_pool(
    context: ExperimentContext,
    synthetic_pool: pd.DataFrame,
    target_size: int,
    relabel_confidence: float,
    quality_weight: float,
    teacher_backend: str = "catboost",
) -> tuple[pd.DataFrame, dict]:
    aligned_features = sorted(context.feature_columns)
    candidates = synthetic_pool.copy()
    candidates[LABEL_COLUMN] = pd.to_numeric(
        candidates[LABEL_COLUMN], errors="coerce"
    )
    candidates = candidates.loc[
        candidates[LABEL_COLUMN].isin([0, 1])
    ].copy()
    candidates = candidates.drop_duplicates(
        subset=[*aligned_features, LABEL_COLUMN]
    ).reset_index(drop=True)
    removed_exact_matches = 0
    if teacher_backend == "heterogeneous":
        real_signatures = pd.util.hash_pandas_object(
            context.train_df[aligned_features]
            .apply(pd.to_numeric, errors="coerce")
            .round(8)
            .fillna(-999),
            index=False,
        ).to_numpy()
        candidate_signatures = pd.util.hash_pandas_object(
            candidates[aligned_features]
            .apply(pd.to_numeric, errors="coerce")
            .round(8)
            .fillna(-999),
            index=False,
        ).to_numpy()
        novel_mask = ~np.isin(candidate_signatures, real_signatures)
        removed_exact_matches = int(np.sum(~novel_mask))
        candidates = candidates.loc[novel_mask].reset_index(drop=True)
    if len(candidates) < target_size:
        raise ValueError(
            f"V7 candidate pool has {len(candidates)} usable rows; "
            f"at least {target_size} are required."
        )

    real_labeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN].isin([0, 1])
    ]
    real_unlabeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN] == -1
    ]
    X_labeled = (
        real_labeled[aligned_features]
        .fillna(-999)
        .astype(np.float32)
        .to_numpy()
    )
    y_labeled = real_labeled[LABEL_COLUMN].astype(int).to_numpy()
    X_unlabeled = (
        real_unlabeled[aligned_features]
        .fillna(-999)
        .astype(np.float32)
        .to_numpy()
    )
    X_candidates = (
        candidates[aligned_features]
        .fillna(-999)
        .astype(np.float32)
        .to_numpy()
    )
    X_real_all = (
        context.train_df[aligned_features]
        .fillna(-999)
        .astype(np.float32)
        .to_numpy()
    )

    if teacher_backend == "heterogeneous":
        teacher_models = _fit_v8_teacher_ensemble(
            X_labeled, y_labeled, X_unlabeled, random_seed=SEED
        )
        pool_probabilities = _v8_committee_probabilities(
            teacher_models, X_candidates
        )
        real_probabilities = _v8_committee_probabilities(
            teacher_models, X_real_all
        )
    else:
        pool_probabilities = []
        real_probabilities = []
        for teacher_seed in V7_TEACHER_SEEDS:
            teacher = _fit_v3_self_training_classifier(
                X_labeled,
                y_labeled,
                X_unlabeled,
                random_seed=teacher_seed,
            )
            pool_probabilities.append(
                teacher.predict_proba(X_candidates)[:, 1]
            )
            real_probabilities.append(
                teacher.predict_proba(X_real_all)[:, 1]
            )
        pool_probabilities = np.asarray(
            pool_probabilities, dtype=np.float64
        )
        real_probabilities = np.asarray(
            real_probabilities, dtype=np.float64
        )
    mean_probability = np.mean(pool_probabilities, axis=0)
    mean_real_probability = np.mean(real_probabilities, axis=0)
    teacher_label = (mean_probability >= 0.5).astype(np.int32)
    teacher_confidence = np.maximum(mean_probability, 1.0 - mean_probability)
    generated_label = candidates[LABEL_COLUMN].astype(int).to_numpy()
    relabel_mask = teacher_confidence >= relabel_confidence
    curated_label = generated_label.copy()
    curated_label[relabel_mask] = teacher_label[relabel_mask]
    candidates[LABEL_COLUMN] = curated_label

    numeric_real = context.train_df[aligned_features].apply(
        pd.to_numeric, errors="coerce"
    )
    medians = numeric_real.median().fillna(0.0)
    numeric_real = numeric_real.fillna(medians)
    numeric_candidates = candidates[aligned_features].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(medians)
    first_quartile = numeric_real.quantile(0.25)
    third_quartile = numeric_real.quantile(0.75)
    scale = (third_quartile - first_quartile).abs()
    fallback_scale = numeric_real.std().replace(0.0, 1.0).fillna(1.0)
    scale = scale.where(scale > 1e-8, fallback_scale).replace(0.0, 1.0)
    scaled_real = np.clip(
        ((numeric_real - medians) / scale).to_numpy(dtype=np.float64),
        -12.0,
        12.0,
    )
    scaled_candidates = np.clip(
        ((numeric_candidates - medians) / scale).to_numpy(dtype=np.float64),
        -12.0,
        12.0,
    )

    real_reference_label = (mean_real_probability >= 0.5).astype(np.int32)
    known_mask = context.train_df[LABEL_COLUMN].isin([0, 1]).to_numpy()
    real_reference_label[known_mask] = context.train_df.loc[
        known_mask, LABEL_COLUMN
    ].astype(int).to_numpy()
    reference_distance = np.empty(len(candidates), dtype=np.float64)
    for class_id in (0, 1):
        class_mask = curated_label == class_id
        reference = scaled_real[real_reference_label == class_id]
        reference_distance[class_mask] = _v7_min_reference_distance(
            scaled_candidates[class_mask], reference
        )
    density_score = np.exp(-reference_distance)
    consensus_score = 1.0 - np.clip(
        np.std(pool_probabilities, axis=0) / 0.25, 0.0, 1.0
    )
    label_probability = np.where(
        curated_label == 1, mean_probability, 1.0 - mean_probability
    )
    quality_score = (
        0.55 * label_probability
        + 0.20 * consensus_score
        + 0.25 * density_score
    )

    labeled_positive_rate = float(np.mean(y_labeled))
    inferred_positive_rate = float(np.mean(mean_real_probability))
    positive_rate = float(
        np.clip(
            0.75 * labeled_positive_rate + 0.25 * inferred_positive_rate,
            0.05,
            0.95,
        )
    )
    desired_positive = int(round(target_size * positive_rate))
    desired_quota = {0: target_size - desired_positive, 1: desired_positive}
    selected_parts = []
    for class_id in (0, 1):
        class_indices = np.flatnonzero(curated_label == class_id)
        class_quota = min(desired_quota[class_id], len(class_indices))
        selected_parts.append(
            _v7_diverse_subset(
                class_indices,
                quality_score,
                scaled_candidates,
                class_quota,
                quality_weight,
            )
        )
    selected_indices = np.concatenate(selected_parts)
    if len(selected_indices) < target_size:
        selected_set = set(selected_indices.tolist())
        remaining_indices = np.asarray(
            [
                index
                for index in np.argsort(-quality_score, kind="stable")
                if index not in selected_set
            ],
            dtype=np.int64,
        )
        needed = target_size - len(selected_indices)
        selected_indices = np.concatenate(
            [selected_indices, remaining_indices[:needed]]
        )
    if len(selected_indices) != target_size:
        raise ValueError(
            f"V7 selected {len(selected_indices)} rows instead of {target_size}."
        )

    rng = np.random.default_rng(SEED + context.labeled_percentage * 1000)
    selected_indices = selected_indices[rng.permutation(len(selected_indices))]
    curated = candidates.iloc[selected_indices].reset_index(drop=True)
    diagnostics = {
        "v7_pool_rows": int(len(synthetic_pool)),
        "v7_usable_pool_rows": int(len(candidates)),
        "v7_selected_rows": int(len(curated)),
        "v7_relabel_rate": float(np.mean(curated_label != generated_label)),
        "v7_mean_teacher_confidence": float(np.mean(teacher_confidence)),
        "v7_mean_selected_quality": float(np.mean(quality_score[selected_indices])),
        "v7_selected_positive_rate": float(np.mean(curated[LABEL_COLUMN])),
        "v7_target_positive_rate": positive_rate,
        "curation_backend": teacher_backend,
        "exact_training_matches_removed": removed_exact_matches,
    }
    return curated, diagnostics


def evaluate_v3_semisynthetic_validation(
    context: ExperimentContext, synthetic_df: pd.DataFrame
) -> dict:
    real_labeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN].isin([0, 1])
    ]
    real_unlabeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN] == -1
    ]
    X_real = real_labeled[context.feature_columns].to_numpy()
    y_real = real_labeled[LABEL_COLUMN].astype(int).to_numpy()
    X_unlabeled = real_unlabeled[context.feature_columns].to_numpy()
    X_synthetic = synthetic_df[context.feature_columns].to_numpy()
    y_synthetic = synthetic_df[LABEL_COLUMN].astype(int).to_numpy()
    X_validation = context.validation_df[context.feature_columns].to_numpy()

    ratio_f1 = {}
    ratio_auc = {}
    for synthetic_ratio in V3_SYNTHETIC_RATIOS:
        sample_size = min(
            len(X_synthetic),
            max(1, int(round(len(context.train_df) * synthetic_ratio / 100.0))),
        )
        rng = np.random.default_rng(
            SEED + context.labeled_percentage * 100 + synthetic_ratio
        )
        sampled_indices = rng.choice(
            len(X_synthetic), size=sample_size, replace=False
        )
        X_mixed = np.concatenate(
            [X_real, X_synthetic[sampled_indices]], axis=0
        )
        y_mixed = np.concatenate(
            [y_real, y_synthetic[sampled_indices]], axis=0
        )
        classifier = _fit_v3_self_training_classifier(
            X_mixed, y_mixed, X_unlabeled
        )
        probabilities = classifier.predict_proba(X_validation)[:, 1]
        predictions = classifier.predict(X_validation).astype(np.int32)
        ratio_f1[synthetic_ratio] = float(
            f1_score(context.y_validation, predictions, zero_division=0)
        )
        ratio_auc[synthetic_ratio] = float(
            roc_auc_score(context.y_validation, probabilities)
        )

    f1_values = np.asarray(list(ratio_f1.values()), dtype=np.float64)
    auc_values = np.asarray(list(ratio_auc.values()), dtype=np.float64)
    return {
        "mean_f1": float(np.mean(f1_values)),
        "min_f1": float(np.min(f1_values)),
        "f1_std": float(np.std(f1_values)),
        "mean_auc": float(np.mean(auc_values)),
        "ratio_f1": ratio_f1,
        "ratio_auc": ratio_auc,
    }


V4_SYNTHETIC_RATIOS = (20, 40, 60, 80, 100)
V4_CLASSIFIER_SEEDS = (42, 52, 62)
V4_MIN_FIDELITY = 0.65
V4_AUC_TOLERANCE = 0.01
V4_PURE_AUC_TOLERANCE = 0.08
V4_PURE_F1_TOLERANCE = 0.10
V4_MIN_F1_TOLERANCE = 0.02


def _classifier_validation_metrics(
    classifier: CatBoostClassifier,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[float, float]:
    probabilities = classifier.predict_proba(X_validation)[:, 1]
    predictions = classifier.predict(X_validation).astype(np.int32).reshape(-1)
    return (
        float(f1_score(y_validation, predictions, zero_division=0)),
        float(roc_auc_score(y_validation, probabilities)),
    )


def ensure_v4_validation_baseline(context: ExperimentContext) -> tuple[float, float]:
    if (
        context.baseline_validation_f1 is not None
        and context.baseline_validation_auc is not None
    ):
        return context.baseline_validation_f1, context.baseline_validation_auc

    real_labeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN].isin([0, 1])
    ]
    real_unlabeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN] == -1
    ]
    X_real = real_labeled[context.feature_columns].to_numpy()
    y_real = real_labeled[LABEL_COLUMN].astype(int).to_numpy()
    X_unlabeled = real_unlabeled[context.feature_columns].to_numpy()
    X_validation = context.validation_df[context.feature_columns].to_numpy()

    f1_scores = []
    auc_scores = []
    for classifier_seed in V4_CLASSIFIER_SEEDS:
        classifier = _fit_v3_self_training_classifier(
            X_real, y_real, X_unlabeled, random_seed=classifier_seed
        )
        score_f1, score_auc = _classifier_validation_metrics(
            classifier, X_validation, context.y_validation
        )
        f1_scores.append(score_f1)
        auc_scores.append(score_auc)

    context.baseline_validation_f1 = float(np.mean(f1_scores))
    context.baseline_validation_auc = float(np.mean(auc_scores))
    return context.baseline_validation_f1, context.baseline_validation_auc


def evaluate_v4_constrained_validation(
    context: ExperimentContext, synthetic_df: pd.DataFrame
) -> dict:
    baseline_f1, baseline_auc = ensure_v4_validation_baseline(context)
    real_labeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN].isin([0, 1])
    ]
    real_unlabeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN] == -1
    ]
    X_real = real_labeled[context.feature_columns].to_numpy()
    y_real = real_labeled[LABEL_COLUMN].astype(int).to_numpy()
    X_unlabeled = real_unlabeled[context.feature_columns].to_numpy()
    X_synthetic = synthetic_df[context.feature_columns].to_numpy()
    y_synthetic = synthetic_df[LABEL_COLUMN].astype(int).to_numpy()
    X_validation = context.validation_df[context.feature_columns].to_numpy()

    ratio_f1 = {}
    ratio_auc = {}
    for synthetic_ratio in V4_SYNTHETIC_RATIOS:
        seed_f1 = []
        seed_auc = []
        sample_size = min(
            len(X_synthetic),
            max(1, int(round(len(context.train_df) * synthetic_ratio / 100.0))),
        )
        for classifier_seed in V4_CLASSIFIER_SEEDS:
            rng = np.random.default_rng(
                classifier_seed
                + context.labeled_percentage * 100
                + synthetic_ratio
            )
            sampled_indices = rng.choice(
                len(X_synthetic), size=sample_size, replace=False
            )
            X_mixed = np.concatenate(
                [X_real, X_synthetic[sampled_indices]], axis=0
            )
            y_mixed = np.concatenate(
                [y_real, y_synthetic[sampled_indices]], axis=0
            )
            classifier = _fit_v3_self_training_classifier(
                X_mixed, y_mixed, X_unlabeled, random_seed=classifier_seed
            )
            score_f1, score_auc = _classifier_validation_metrics(
                classifier, X_validation, context.y_validation
            )
            seed_f1.append(score_f1)
            seed_auc.append(score_auc)
        ratio_f1[synthetic_ratio] = float(np.mean(seed_f1))
        ratio_auc[synthetic_ratio] = float(np.mean(seed_auc))

    pure_f1 = []
    pure_auc = []
    empty_unlabeled = np.empty((0, X_synthetic.shape[1]), dtype=X_synthetic.dtype)
    for classifier_seed in V4_CLASSIFIER_SEEDS:
        classifier = _fit_v3_self_training_classifier(
            X_synthetic,
            y_synthetic,
            empty_unlabeled,
            random_seed=classifier_seed,
        )
        score_f1, score_auc = _classifier_validation_metrics(
            classifier, X_validation, context.y_validation
        )
        pure_f1.append(score_f1)
        pure_auc.append(score_auc)

    f1_values = np.asarray(list(ratio_f1.values()), dtype=np.float64)
    auc_values = np.asarray(list(ratio_auc.values()), dtype=np.float64)
    mean_f1 = float(np.mean(f1_values))
    max_f1 = float(np.max(f1_values))
    return {
        "objective_f1": 0.5 * mean_f1 + 0.5 * max_f1,
        "mean_f1": mean_f1,
        "max_f1": max_f1,
        "min_f1": float(np.min(f1_values)),
        "f1_std": float(np.std(f1_values)),
        "mean_auc": float(np.mean(auc_values)),
        "pure_f1": float(np.mean(pure_f1)),
        "pure_auc": float(np.mean(pure_auc)),
        "baseline_f1": baseline_f1,
        "baseline_auc": baseline_auc,
        "ratio_f1": ratio_f1,
        "ratio_auc": ratio_auc,
    }

def compute_v4_constraint_values(
    utility_metrics: dict, fidelity_metrics: dict
) -> tuple[float, ...]:
    return (
        float(utility_metrics["baseline_auc"] - V4_AUC_TOLERANCE - utility_metrics["mean_auc"]),
        float(V4_MIN_FIDELITY - fidelity_metrics["fidelity_score"]),
        float(utility_metrics["baseline_auc"] - V4_PURE_AUC_TOLERANCE - utility_metrics["pure_auc"]),
        float(utility_metrics["baseline_f1"] - V4_PURE_F1_TOLERANCE - utility_metrics["pure_f1"]),
        float(utility_metrics["baseline_f1"] - V4_MIN_F1_TOLERANCE - utility_metrics["min_f1"]),
    )


def v4_trial_constraints(trial: optuna.trial.FrozenTrial) -> tuple[float, ...]:
    values = trial.user_attrs.get("constraint_values")
    if values is None:
        return (1000000.0,) * 5
    return tuple(float(value) for value in values)

V5_SYNTHETIC_RATIOS = tuple(range(10, 101, 10))
V5_CLASSIFIER_SEEDS = (42, 52, 62)
V5_MIN_FIDELITY = 0.65
V5_MEAN_AUC_MARGIN = 0.0
V5_SELECTED_AUC_MARGIN = 0.0
V5_MIN_RATIO_AUC_TOLERANCE = 0.02
V5_PURE_AUC_TOLERANCE = 0.03
V5_PURE_F1_TOLERANCE = 0.05
V5_MIN_F1_TOLERANCE = 0.01


def _best_validation_threshold(
    y_true: np.ndarray, probabilities: np.ndarray
) -> tuple[float, float]:
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.arange(0.1, 0.9, 0.01):
        predictions = (probabilities >= threshold).astype(np.int32)
        score = f1_score(y_true, predictions, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_threshold = float(threshold)
    return best_threshold, best_f1


def _validation_metrics_with_threshold(
    classifier: CatBoostClassifier,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[float, float, float]:
    probabilities = classifier.predict_proba(X_validation)[:, 1]
    threshold, score_f1 = _best_validation_threshold(
        y_validation, probabilities
    )
    return score_f1, float(roc_auc_score(y_validation, probabilities)), threshold


def ensure_v5_validation_baseline(context: ExperimentContext) -> tuple[float, float]:
    if (
        context.baseline_validation_f1 is not None
        and context.baseline_validation_auc is not None
        and context.baseline_primary_validation_f1 is not None
        and context.baseline_primary_validation_auc is not None
    ):
        return context.baseline_validation_f1, context.baseline_validation_auc

    aligned_features = sorted(context.feature_columns)
    real_labeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN].isin([0, 1])
    ]
    real_unlabeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN] == -1
    ]
    X_real = (
        real_labeled[aligned_features].fillna(-999).astype(np.float32).to_numpy()
    )
    y_real = real_labeled[LABEL_COLUMN].astype(int).to_numpy()
    X_unlabeled = (
        real_unlabeled[aligned_features].fillna(-999).astype(np.float32).to_numpy()
    )
    X_validation = (
        context.validation_df[aligned_features]
        .fillna(-999)
        .astype(np.float32)
        .to_numpy()
    )

    f1_scores = []
    auc_scores = []
    for classifier_seed in V5_CLASSIFIER_SEEDS:
        classifier = _fit_v3_self_training_classifier(
            X_real, y_real, X_unlabeled, random_seed=classifier_seed
        )
        score_f1, score_auc, _ = _validation_metrics_with_threshold(
            classifier, X_validation, context.y_validation
        )
        f1_scores.append(score_f1)
        auc_scores.append(score_auc)

    context.baseline_primary_validation_f1 = float(f1_scores[0])
    context.baseline_primary_validation_auc = float(auc_scores[0])
    context.baseline_validation_f1 = float(np.mean(f1_scores))
    context.baseline_validation_auc = float(np.mean(auc_scores))
    return context.baseline_validation_f1, context.baseline_validation_auc


def evaluate_v5_aligned_validation(
    context: ExperimentContext, synthetic_df: pd.DataFrame
) -> dict:
    baseline_f1, baseline_auc = ensure_v5_validation_baseline(context)
    aligned_features = sorted(context.feature_columns)
    X_real_all = (
        context.train_df[aligned_features].fillna(-999).astype(np.float32).to_numpy()
    )
    y_real_all = context.train_df[LABEL_COLUMN].astype(int).to_numpy()
    X_synthetic = (
        synthetic_df[aligned_features].fillna(-999).astype(np.float32).to_numpy()
    )
    y_synthetic = synthetic_df[LABEL_COLUMN].astype(int).to_numpy()
    X_validation = (
        context.validation_df[aligned_features]
        .fillna(-999)
        .astype(np.float32)
        .to_numpy()
    )

    ratio_f1 = {}
    ratio_auc = {}
    ratio_threshold = {}
    primary_ratio_f1 = {}
    primary_ratio_auc = {}
    primary_ratio_threshold = {}
    for synthetic_ratio in V5_SYNTHETIC_RATIOS:
        seed_f1 = []
        seed_auc = []
        seed_threshold = []
        sample_size = min(
            len(X_synthetic),
            max(1, int(round(len(X_real_all) * synthetic_ratio / 100.0))),
        )
        for classifier_seed in V5_CLASSIFIER_SEEDS:
            rng = np.random.default_rng(
                classifier_seed + synthetic_ratio + len(X_real_all)
            )
            sampled_indices = rng.choice(
                len(X_synthetic), size=sample_size, replace=False
            )
            X_mixed = np.concatenate(
                [X_real_all, X_synthetic[sampled_indices]], axis=0
            )
            y_mixed = np.concatenate(
                [y_real_all, y_synthetic[sampled_indices]], axis=0
            )
            shuffled_indices = rng.permutation(len(X_mixed))
            X_mixed = X_mixed[shuffled_indices]
            y_mixed = y_mixed[shuffled_indices]
            labeled_mask = np.isin(y_mixed, [0, 1])
            classifier = _fit_v3_self_training_classifier(
                X_mixed[labeled_mask],
                y_mixed[labeled_mask],
                X_mixed[~labeled_mask],
                random_seed=classifier_seed,
            )
            score_f1, score_auc, threshold = _validation_metrics_with_threshold(
                classifier, X_validation, context.y_validation
            )
            seed_f1.append(score_f1)
            seed_auc.append(score_auc)
            seed_threshold.append(threshold)
            if classifier_seed == SEED:
                primary_ratio_f1[synthetic_ratio] = float(score_f1)
                primary_ratio_auc[synthetic_ratio] = float(score_auc)
                primary_ratio_threshold[synthetic_ratio] = float(threshold)
        ratio_f1[synthetic_ratio] = float(np.mean(seed_f1))
        ratio_auc[synthetic_ratio] = float(np.mean(seed_auc))
        ratio_threshold[synthetic_ratio] = float(np.mean(seed_threshold))

    pure_f1 = []
    pure_auc = []
    pure_threshold = []
    empty_unlabeled = np.empty((0, X_synthetic.shape[1]), dtype=X_synthetic.dtype)
    for classifier_seed in V5_CLASSIFIER_SEEDS:
        classifier = _fit_v3_self_training_classifier(
            X_synthetic,
            y_synthetic,
            empty_unlabeled,
            random_seed=classifier_seed,
        )
        score_f1, score_auc, threshold = _validation_metrics_with_threshold(
            classifier, X_validation, context.y_validation
        )
        pure_f1.append(score_f1)
        pure_auc.append(score_auc)
        pure_threshold.append(threshold)

    f1_values = np.asarray(list(ratio_f1.values()), dtype=np.float64)
    auc_values = np.asarray(list(ratio_auc.values()), dtype=np.float64)
    mean_f1 = float(np.mean(f1_values))
    min_f1 = float(np.min(f1_values))
    selected_ratio = max(
        V5_SYNTHETIC_RATIOS, key=lambda ratio: (ratio_f1[ratio], -ratio)
    )
    primary_selected_ratio = max(
        V5_SYNTHETIC_RATIOS,
        key=lambda ratio: (primary_ratio_f1[ratio], -ratio),
    )
    return {
        "objective_f1": 0.7 * mean_f1 + 0.3 * min_f1,
        "mean_f1": mean_f1,
        "max_f1": float(np.max(f1_values)),
        "min_f1": min_f1,
        "f1_std": float(np.std(f1_values)),
        "mean_auc": float(np.mean(auc_values)),
        "min_auc": float(np.min(auc_values)),
        "selected_ratio": int(selected_ratio),
        "selected_ratio_auc": float(ratio_auc[selected_ratio]),
        "selected_threshold": float(ratio_threshold[selected_ratio]),
        "pure_f1": float(np.mean(pure_f1)),
        "pure_auc": float(np.mean(pure_auc)),
        "pure_threshold": float(np.mean(pure_threshold)),
        "baseline_f1": baseline_f1,
        "baseline_auc": baseline_auc,
        "primary_selected_ratio": int(primary_selected_ratio),
        "primary_selected_f1": float(primary_ratio_f1[primary_selected_ratio]),
        "primary_selected_auc": float(primary_ratio_auc[primary_selected_ratio]),
        "primary_selected_threshold": float(
            primary_ratio_threshold[primary_selected_ratio]
        ),
        "primary_baseline_f1": context.baseline_primary_validation_f1,
        "primary_baseline_auc": context.baseline_primary_validation_auc,
        "primary_ratio_f1": primary_ratio_f1,
        "primary_ratio_auc": primary_ratio_auc,
        "primary_ratio_threshold": primary_ratio_threshold,
        "ratio_f1": ratio_f1,
        "ratio_auc": ratio_auc,
        "ratio_threshold": ratio_threshold,
    }


def compute_v5_constraint_values(
    utility_metrics: dict, fidelity_metrics: dict
) -> tuple[float, ...]:
    baseline_auc = utility_metrics["baseline_auc"]
    baseline_f1 = utility_metrics["baseline_f1"]
    return (
        float(baseline_auc + V5_MEAN_AUC_MARGIN - utility_metrics["mean_auc"]),
        float(baseline_auc + V5_SELECTED_AUC_MARGIN - utility_metrics["selected_ratio_auc"]),
        float(baseline_auc - V5_MIN_RATIO_AUC_TOLERANCE - utility_metrics["min_auc"]),
        float(V5_MIN_FIDELITY - fidelity_metrics["fidelity_score"]),
        float(baseline_auc - V5_PURE_AUC_TOLERANCE - utility_metrics["pure_auc"]),
        float(baseline_f1 - V5_PURE_F1_TOLERANCE - utility_metrics["pure_f1"]),
        float(baseline_f1 - V5_MIN_F1_TOLERANCE - utility_metrics["min_f1"]),
    )


def v5_trial_constraints(trial: optuna.trial.FrozenTrial) -> tuple[float, ...]:
    values = trial.user_attrs.get("constraint_values")
    if values is None:
        return (1000000.0,) * 7
    return tuple(float(value) for value in values)

V6_SYNTHETIC_RATIOS = V5_SYNTHETIC_RATIOS
V6_CLASSIFIER_SEEDS = V5_CLASSIFIER_SEEDS
V6_MIN_FIDELITY = 0.67
V6_MEAN_AUC_MARGIN = 0.005
V6_SELECTED_AUC_MARGIN = 0.005
V6_PRIMARY_SELECTED_AUC_MARGIN = 0.005
V6_MIN_RATIO_AUC_TOLERANCE = 0.005
V6_PURE_AUC_MARGIN = 0.0
V6_PURE_F1_MARGIN = 0.02
V6_MIN_F1_TOLERANCE = 0.005
V6_LOW_LABEL_MEAN_AUC_MARGIN = -0.005
V6_LOW_LABEL_SELECTED_AUC_MARGIN = -0.005
V6_LOW_LABEL_PRIMARY_AUC_MARGIN = -0.010
V6_LOW_LABEL_MIN_AUC_TOLERANCE = 0.010
V6_LOW_LABEL_PURE_AUC_MARGIN = -0.040
V6_LOW_LABEL_MIN_FIDELITY = 0.660
V6_20_LABEL_MEAN_AUC_MARGIN = -0.002
V6_20_LABEL_SELECTED_AUC_MARGIN = -0.005
V6_20_LABEL_PRIMARY_AUC_MARGIN = -0.005
V6_20_LABEL_MIN_AUC_TOLERANCE = 0.010
V6_20_LABEL_PURE_AUC_MARGIN = -0.015
V6_20_LABEL_MIN_FIDELITY = 0.650
V6_20_LABEL_MIN_F1_TOLERANCE = 0.030
V6_HIGH_LABEL_PURE_AUC_MARGIN = -0.010
V6_HIGH_LABEL_PURE_F1_MARGIN = 0.0
V6_60_PLUS_MEAN_AUC_MARGIN = 0.0
V6_60_PLUS_PURE_AUC_MARGIN = -0.020
V6_70_PLUS_SELECTED_AUC_MARGIN = 0.0
V6_70_PLUS_MIN_FIDELITY = 0.650
V6_70_PLUS_MIN_F1_TOLERANCE = 0.025
V6_70_PLUS_MEAN_AUC_MARGIN = -0.003
V6_70_PLUS_PRIMARY_AUC_MARGIN = -0.0011
V6_70_PLUS_MIN_AUC_TOLERANCE = 0.010
V6_70_PLUS_PURE_F1_MARGIN = -0.0086
V6_CONSTRAINT_EPSILON = 0.001


def evaluate_v6_strict_validation(
    context: ExperimentContext, synthetic_df: pd.DataFrame
) -> dict:
    metrics = evaluate_v5_aligned_validation(context, synthetic_df)
    metrics["labeled_percentage"] = context.labeled_percentage
    primary_ratio = metrics["primary_selected_ratio"]
    metrics["robust_selected_ratio"] = metrics["selected_ratio"]
    metrics["robust_selected_ratio_auc"] = metrics["selected_ratio_auc"]
    metrics["selected_ratio"] = primary_ratio
    metrics["selected_ratio_auc"] = metrics["ratio_auc"][primary_ratio]
    metrics["selected_threshold"] = metrics["primary_selected_threshold"]
    metrics["objective_f1"] = (
        0.4 * metrics["primary_selected_f1"]
        + 0.4 * metrics["mean_f1"]
        + 0.2 * metrics["min_f1"]
    )
    return metrics


def evaluate_v7_curated_validation(
    context: ExperimentContext, synthetic_df: pd.DataFrame
) -> dict:
    metrics = evaluate_v6_strict_validation(context, synthetic_df)
    metrics["objective_f1"] = (
        0.65 * metrics["primary_selected_f1"]
        + 0.25 * metrics["mean_f1"]
        + 0.10 * metrics["min_f1"]
    )
    return metrics


def _build_v8_validation_models(random_seed: int) -> dict:
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_seed),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=random_seed + 303, n_jobs=1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.06, l2_regularization=1.0,
            random_state=random_seed + 606,
        ),
    }


def _fit_v8_self_training_model(
    base_model, X_labeled: np.ndarray, y_labeled: np.ndarray,
    X_unlabeled: np.ndarray, confidence_threshold: float = 0.80,
    max_iterations: int = 3,
):
    labeled_features = np.asarray(X_labeled, dtype=np.float32)
    labeled_targets = np.asarray(y_labeled, dtype=np.int32)
    unlabeled_features = np.asarray(X_unlabeled, dtype=np.float32)
    model = clone(base_model)
    model.fit(labeled_features, labeled_targets)
    for _ in range(max_iterations):
        if not len(unlabeled_features):
            break
        probabilities = model.predict_proba(unlabeled_features)
        confidence = np.max(probabilities, axis=1)
        accepted = confidence >= confidence_threshold
        if not np.any(accepted):
            break
        pseudo_targets = np.argmax(probabilities[accepted], axis=1).astype(np.int32)
        labeled_features = np.concatenate(
            [labeled_features, unlabeled_features[accepted]], axis=0
        )
        labeled_targets = np.concatenate(
            [labeled_targets, pseudo_targets], axis=0
        )
        unlabeled_features = unlabeled_features[~accepted]
        model = clone(base_model)
        model.fit(labeled_features, labeled_targets)
    return model


def ensure_v8_validation_baseline(context: ExperimentContext) -> tuple[float, float]:
    if (
        context.v8_baseline_validation_f1 is not None
        and context.v8_baseline_validation_auc is not None
    ):
        return context.v8_baseline_validation_f1, context.v8_baseline_validation_auc
    aligned_features = sorted(context.feature_columns)
    real_labeled = context.train_df.loc[context.train_df[LABEL_COLUMN].isin([0, 1])]
    real_unlabeled = context.train_df.loc[context.train_df[LABEL_COLUMN] == -1]
    X_labeled = real_labeled[aligned_features].fillna(-999).to_numpy(np.float32)
    y_labeled = real_labeled[LABEL_COLUMN].astype(int).to_numpy()
    X_unlabeled = real_unlabeled[aligned_features].fillna(-999).to_numpy(np.float32)
    X_validation = context.validation_df[aligned_features].fillna(-999).to_numpy(np.float32)
    f1_values = []
    auc_values = []
    for base_model in _build_v8_validation_models(SEED).values():
        model = _fit_v8_self_training_model(
            base_model, X_labeled, y_labeled, X_unlabeled
        )
        score_f1, score_auc, _ = _validation_metrics_with_threshold(
            model, X_validation, context.y_validation
        )
        f1_values.append(score_f1)
        auc_values.append(score_auc)
    context.v8_baseline_validation_f1 = float(np.mean(f1_values))
    context.v8_baseline_validation_auc = float(np.mean(auc_values))
    return context.v8_baseline_validation_f1, context.v8_baseline_validation_auc


def evaluate_v8_model_agnostic_validation(
    context: ExperimentContext, synthetic_df: pd.DataFrame
) -> dict:
    baseline_f1, baseline_auc = ensure_v8_validation_baseline(context)
    aligned_features = sorted(context.feature_columns)
    X_real_all = context.train_df[aligned_features].fillna(-999).to_numpy(np.float32)
    y_real_all = context.train_df[LABEL_COLUMN].astype(int).to_numpy()
    X_synthetic = synthetic_df[aligned_features].fillna(-999).to_numpy(np.float32)
    y_synthetic = synthetic_df[LABEL_COLUMN].astype(int).to_numpy()
    X_validation = context.validation_df[aligned_features].fillna(-999).to_numpy(np.float32)
    validation_models = _build_v8_validation_models(SEED)

    ratio_f1 = {}
    ratio_auc = {}
    ratio_threshold = {}
    model_ratio_f1 = {name: {} for name in validation_models}
    model_ratio_auc = {name: {} for name in validation_models}
    for synthetic_ratio in V6_SYNTHETIC_RATIOS:
        sample_size = min(
            len(X_synthetic),
            max(1, int(round(len(X_real_all) * synthetic_ratio / 100.0))),
        )
        rng = np.random.default_rng(
            SEED + context.labeled_percentage * 100 + synthetic_ratio
        )
        sampled_indices = rng.choice(len(X_synthetic), size=sample_size, replace=False)
        X_mixed = np.concatenate([X_real_all, X_synthetic[sampled_indices]], axis=0)
        y_mixed = np.concatenate([y_real_all, y_synthetic[sampled_indices]], axis=0)
        shuffled = rng.permutation(len(X_mixed))
        X_mixed = X_mixed[shuffled]
        y_mixed = y_mixed[shuffled]
        labeled_mask = np.isin(y_mixed, [0, 1])
        scores_f1 = []
        scores_auc = []
        thresholds = []
        for model_name, base_model in validation_models.items():
            model = _fit_v8_self_training_model(
                base_model, X_mixed[labeled_mask], y_mixed[labeled_mask],
                X_mixed[~labeled_mask],
            )
            score_f1, score_auc, threshold = _validation_metrics_with_threshold(
                model, X_validation, context.y_validation
            )
            scores_f1.append(score_f1)
            scores_auc.append(score_auc)
            thresholds.append(threshold)
            model_ratio_f1[model_name][synthetic_ratio] = float(score_f1)
            model_ratio_auc[model_name][synthetic_ratio] = float(score_auc)
        ratio_f1[synthetic_ratio] = float(np.mean(scores_f1))
        ratio_auc[synthetic_ratio] = float(np.mean(scores_auc))
        ratio_threshold[synthetic_ratio] = float(np.mean(thresholds))

    pure_f1 = []
    pure_auc = []
    pure_threshold = []
    empty_unlabeled = np.empty((0, X_synthetic.shape[1]), dtype=X_synthetic.dtype)
    for base_model in validation_models.values():
        model = _fit_v8_self_training_model(
            base_model, X_synthetic, y_synthetic, empty_unlabeled
        )
        score_f1, score_auc, threshold = _validation_metrics_with_threshold(
            model, X_validation, context.y_validation
        )
        pure_f1.append(score_f1)
        pure_auc.append(score_auc)
        pure_threshold.append(threshold)

    f1_values = np.asarray(list(ratio_f1.values()), dtype=np.float64)
    auc_values = np.asarray(list(ratio_auc.values()), dtype=np.float64)
    selected_ratio = max(
        V6_SYNTHETIC_RATIOS, key=lambda ratio: (ratio_f1[ratio], -ratio)
    )
    selected_f1 = float(ratio_f1[selected_ratio])
    selected_model_min_f1 = float(min(
        model_scores[selected_ratio] for model_scores in model_ratio_f1.values()
    ))
    selected_model_min_auc = float(min(
        model_scores[selected_ratio] for model_scores in model_ratio_auc.values()
    ))
    return {
        "labeled_percentage": context.labeled_percentage,
        "objective_f1": float(
            0.50 * selected_f1
            + 0.20 * np.mean(f1_values)
            + 0.15 * np.min(f1_values)
            + 0.15 * selected_model_min_f1
        ),
        "mean_f1": float(np.mean(f1_values)),
        "max_f1": float(np.max(f1_values)),
        "min_f1": float(np.min(f1_values)),
        "f1_std": float(np.std(f1_values)),
        "mean_auc": float(np.mean(auc_values)),
        "min_auc": float(np.min(auc_values)),
        "selected_ratio": int(selected_ratio),
        "selected_ratio_auc": float(ratio_auc[selected_ratio]),
        "selected_threshold": float(ratio_threshold[selected_ratio]),
        "pure_f1": float(np.mean(pure_f1)),
        "pure_auc": float(np.mean(pure_auc)),
        "pure_threshold": float(np.mean(pure_threshold)),
        "baseline_f1": baseline_f1,
        "baseline_auc": baseline_auc,
        "primary_selected_ratio": int(selected_ratio),
        "primary_selected_f1": selected_f1,
        "primary_selected_auc": float(ratio_auc[selected_ratio]),
        "primary_selected_threshold": float(ratio_threshold[selected_ratio]),
        "primary_baseline_f1": baseline_f1,
        "primary_baseline_auc": baseline_auc,
        "primary_ratio_f1": ratio_f1,
        "primary_ratio_auc": ratio_auc,
        "primary_ratio_threshold": ratio_threshold,
        "ratio_f1": ratio_f1,
        "ratio_auc": ratio_auc,
        "ratio_threshold": ratio_threshold,
        "model_ratio_f1": model_ratio_f1,
        "model_ratio_auc": model_ratio_auc,
        "selected_model_min_f1": selected_model_min_f1,
        "selected_model_min_auc": selected_model_min_auc,
    }


V9_VALIDATION_REPEATS = 12
V9_VALIDATION_TEST_SIZE = 0.40
V9_SELECTED_Q25_F1_TOLERANCE = 0.02


def _v9_repeated_threshold_metrics(
    y_validation: np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    targets = np.asarray(y_validation, dtype=np.int32)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    splitter = StratifiedShuffleSplit(
        n_splits=V9_VALIDATION_REPEATS,
        test_size=V9_VALIDATION_TEST_SIZE,
        random_state=SEED,
    )
    f1_values = []
    auc_values = []
    thresholds = []
    dummy_features = np.zeros((len(targets), 1), dtype=np.float32)
    for calibration_indices, scoring_indices in splitter.split(
        dummy_features, targets
    ):
        threshold, _ = _best_validation_threshold(
            targets[calibration_indices],
            probabilities[calibration_indices],
        )
        scoring_predictions = (
            probabilities[scoring_indices] >= threshold
        ).astype(np.int32)
        f1_values.append(float(f1_score(
            targets[scoring_indices],
            scoring_predictions,
            zero_division=0,
        )))
        auc_values.append(float(roc_auc_score(
            targets[scoring_indices],
            probabilities[scoring_indices],
        )))
        thresholds.append(float(threshold))
    return {
        "mean_f1": float(np.mean(f1_values)),
        "q25_f1": float(np.quantile(f1_values, 0.25)),
        "min_f1": float(np.min(f1_values)),
        "std_f1": float(np.std(f1_values)),
        "mean_auc": float(np.mean(auc_values)),
        "min_auc": float(np.min(auc_values)),
        "threshold": float(np.median(thresholds)),
    }


def ensure_v9_validation_baseline(
    context: ExperimentContext,
) -> tuple[float, float, float]:
    if (
        context.v9_baseline_validation_f1 is not None
        and context.v9_baseline_validation_auc is not None
        and context.v9_baseline_validation_f1_q25 is not None
    ):
        return (
            context.v9_baseline_validation_f1,
            context.v9_baseline_validation_auc,
            context.v9_baseline_validation_f1_q25,
        )
    aligned_features = sorted(context.feature_columns)
    real_labeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN].isin([0, 1])
    ]
    real_unlabeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN] == -1
    ]
    X_labeled = (
        real_labeled[aligned_features].fillna(-999).to_numpy(np.float32)
    )
    y_labeled = real_labeled[LABEL_COLUMN].astype(int).to_numpy()
    X_unlabeled = (
        real_unlabeled[aligned_features].fillna(-999).to_numpy(np.float32)
    )
    X_validation = (
        context.validation_df[aligned_features]
        .fillna(-999)
        .to_numpy(np.float32)
    )
    model_metrics = []
    for base_model in _build_v8_validation_models(SEED).values():
        model = _fit_v8_self_training_model(
            base_model, X_labeled, y_labeled, X_unlabeled
        )
        model_metrics.append(_v9_repeated_threshold_metrics(
            context.y_validation,
            model.predict_proba(X_validation)[:, 1],
        ))
    context.v9_baseline_validation_f1 = float(np.mean([
        metrics["mean_f1"] for metrics in model_metrics
    ]))
    context.v9_baseline_validation_auc = float(np.mean([
        metrics["mean_auc"] for metrics in model_metrics
    ]))
    context.v9_baseline_validation_f1_q25 = float(np.mean([
        metrics["q25_f1"] for metrics in model_metrics
    ]))
    return (
        context.v9_baseline_validation_f1,
        context.v9_baseline_validation_auc,
        context.v9_baseline_validation_f1_q25,
    )


def evaluate_v9_repeated_holdout_validation(
    context: ExperimentContext,
    synthetic_df: pd.DataFrame,
) -> dict:
    baseline_f1, baseline_auc, baseline_f1_q25 = (
        ensure_v9_validation_baseline(context)
    )
    aligned_features = sorted(context.feature_columns)
    X_real_all = (
        context.train_df[aligned_features].fillna(-999).to_numpy(np.float32)
    )
    y_real_all = context.train_df[LABEL_COLUMN].astype(int).to_numpy()
    X_synthetic = (
        synthetic_df[aligned_features].fillna(-999).to_numpy(np.float32)
    )
    y_synthetic = synthetic_df[LABEL_COLUMN].astype(int).to_numpy()
    X_validation = (
        context.validation_df[aligned_features]
        .fillna(-999)
        .to_numpy(np.float32)
    )
    validation_models = _build_v8_validation_models(SEED)

    ratio_f1 = {}
    ratio_f1_q25 = {}
    ratio_auc = {}
    ratio_threshold = {}
    model_ratio_f1 = {name: {} for name in validation_models}
    model_ratio_auc = {name: {} for name in validation_models}
    for synthetic_ratio in V6_SYNTHETIC_RATIOS:
        sample_size = min(
            len(X_synthetic),
            max(1, int(round(
                len(X_real_all) * synthetic_ratio / 100.0
            ))),
        )
        rng = np.random.default_rng(
            SEED + context.labeled_percentage * 100 + synthetic_ratio
        )
        sampled_indices = rng.choice(
            len(X_synthetic), size=sample_size, replace=False
        )
        X_mixed = np.concatenate(
            [X_real_all, X_synthetic[sampled_indices]], axis=0
        )
        y_mixed = np.concatenate(
            [y_real_all, y_synthetic[sampled_indices]], axis=0
        )
        shuffled = rng.permutation(len(X_mixed))
        X_mixed = X_mixed[shuffled]
        y_mixed = y_mixed[shuffled]
        labeled_mask = np.isin(y_mixed, [0, 1])

        model_metrics = []
        for model_name, base_model in validation_models.items():
            model = _fit_v8_self_training_model(
                base_model,
                X_mixed[labeled_mask],
                y_mixed[labeled_mask],
                X_mixed[~labeled_mask],
            )
            metrics = _v9_repeated_threshold_metrics(
                context.y_validation,
                model.predict_proba(X_validation)[:, 1],
            )
            model_metrics.append(metrics)
            model_ratio_f1[model_name][synthetic_ratio] = metrics["mean_f1"]
            model_ratio_auc[model_name][synthetic_ratio] = metrics["mean_auc"]
        ratio_f1[synthetic_ratio] = float(np.mean([
            metrics["mean_f1"] for metrics in model_metrics
        ]))
        ratio_f1_q25[synthetic_ratio] = float(np.mean([
            metrics["q25_f1"] for metrics in model_metrics
        ]))
        ratio_auc[synthetic_ratio] = float(np.mean([
            metrics["mean_auc"] for metrics in model_metrics
        ]))
        ratio_threshold[synthetic_ratio] = float(np.median([
            metrics["threshold"] for metrics in model_metrics
        ]))

    pure_metrics = []
    empty_unlabeled = np.empty(
        (0, X_synthetic.shape[1]), dtype=X_synthetic.dtype
    )
    for base_model in validation_models.values():
        model = _fit_v8_self_training_model(
            base_model, X_synthetic, y_synthetic, empty_unlabeled
        )
        pure_metrics.append(_v9_repeated_threshold_metrics(
            context.y_validation,
            model.predict_proba(X_validation)[:, 1],
        ))

    f1_values = np.asarray(list(ratio_f1.values()), dtype=np.float64)
    auc_values = np.asarray(list(ratio_auc.values()), dtype=np.float64)
    selected_ratio = max(
        V6_SYNTHETIC_RATIOS,
        key=lambda ratio: (
            0.60 * ratio_f1[ratio] + 0.40 * ratio_f1_q25[ratio],
            ratio_f1[ratio],
            -ratio,
        ),
    )
    selected_f1 = float(ratio_f1[selected_ratio])
    selected_f1_q25 = float(ratio_f1_q25[selected_ratio])
    selected_model_min_f1 = float(min(
        scores[selected_ratio] for scores in model_ratio_f1.values()
    ))
    selected_model_min_auc = float(min(
        scores[selected_ratio] for scores in model_ratio_auc.values()
    ))
    objective_f1 = float(
        0.40 * selected_f1
        + 0.20 * selected_f1_q25
        + 0.15 * selected_model_min_f1
        + 0.15 * np.mean(f1_values)
        + 0.10 * np.min(f1_values)
    )
    return {
        "labeled_percentage": context.labeled_percentage,
        "objective_f1": objective_f1,
        "mean_f1": float(np.mean(f1_values)),
        "max_f1": float(np.max(f1_values)),
        "min_f1": float(np.min(f1_values)),
        "f1_std": float(np.std(f1_values)),
        "mean_auc": float(np.mean(auc_values)),
        "min_auc": float(np.min(auc_values)),
        "selected_ratio": int(selected_ratio),
        "selected_ratio_auc": float(ratio_auc[selected_ratio]),
        "selected_threshold": float(ratio_threshold[selected_ratio]),
        "selected_f1_q25": selected_f1_q25,
        "pure_f1": float(np.mean([
            metrics["mean_f1"] for metrics in pure_metrics
        ])),
        "pure_auc": float(np.mean([
            metrics["mean_auc"] for metrics in pure_metrics
        ])),
        "pure_threshold": float(np.median([
            metrics["threshold"] for metrics in pure_metrics
        ])),
        "baseline_f1": baseline_f1,
        "baseline_auc": baseline_auc,
        "baseline_f1_q25": baseline_f1_q25,
        "primary_selected_ratio": int(selected_ratio),
        "primary_selected_f1": selected_f1,
        "primary_selected_auc": float(ratio_auc[selected_ratio]),
        "primary_selected_threshold": float(
            ratio_threshold[selected_ratio]
        ),
        "primary_baseline_f1": baseline_f1,
        "primary_baseline_auc": baseline_auc,
        "primary_ratio_f1": ratio_f1,
        "primary_ratio_auc": ratio_auc,
        "primary_ratio_threshold": ratio_threshold,
        "ratio_f1": ratio_f1,
        "ratio_f1_q25": ratio_f1_q25,
        "ratio_auc": ratio_auc,
        "ratio_threshold": ratio_threshold,
        "model_ratio_f1": model_ratio_f1,
        "model_ratio_auc": model_ratio_auc,
        "selected_model_min_f1": selected_model_min_f1,
        "selected_model_min_auc": selected_model_min_auc,
    }


V8_MIN_FIDELITY = 0.65
V8_MEAN_AUC_TOLERANCE = 0.01
V8_SELECTED_AUC_TOLERANCE = 0.01
V8_MIN_RATIO_AUC_TOLERANCE = 0.03
V8_PURE_AUC_TOLERANCE = 0.08
V8_PURE_F1_TOLERANCE = 0.10
V8_MIN_RATIO_F1_TOLERANCE = 0.05
V8_MAX_F1_STD = 0.08
V8_CONSTRAINT_EPSILON = 0.001


def compute_v8_constraint_values(
    utility_metrics: dict, fidelity_metrics: dict
) -> tuple[float, ...]:
    baseline_auc = utility_metrics["baseline_auc"]
    baseline_f1 = utility_metrics["baseline_f1"]
    return (
        float(
            baseline_auc
            - V8_MEAN_AUC_TOLERANCE
            - utility_metrics["mean_auc"]
        ),
        float(
            baseline_auc
            - V8_SELECTED_AUC_TOLERANCE
            - utility_metrics["selected_ratio_auc"]
        ),
        float(
            baseline_auc
            - V8_MIN_RATIO_AUC_TOLERANCE
            - utility_metrics["min_auc"]
        ),
        float(V8_MIN_FIDELITY - fidelity_metrics["fidelity_score"]),
        float(
            baseline_auc
            - V8_PURE_AUC_TOLERANCE
            - utility_metrics["pure_auc"]
        ),
        float(
            baseline_f1
            - V8_PURE_F1_TOLERANCE
            - utility_metrics["pure_f1"]
        ),
        float(
            baseline_f1
            - V8_MIN_RATIO_F1_TOLERANCE
            - utility_metrics["min_f1"]
        ),
        float(utility_metrics["f1_std"] - V8_MAX_F1_STD),
    )


def v8_trial_constraints(
    trial: optuna.trial.FrozenTrial,
) -> tuple[float, ...]:
    values = trial.user_attrs.get("constraint_values")
    if values is None:
        return (1000000.0,) * 8
    return tuple(
        float(value) - V8_CONSTRAINT_EPSILON for value in values
    )


V9_CONSTRAINT_EPSILON = 0.001


def compute_v9_constraint_values(
    utility_metrics: dict,
    fidelity_metrics: dict,
) -> tuple[float, ...]:
    base_constraints = compute_v8_constraint_values(
        utility_metrics, fidelity_metrics
    )
    repeated_holdout_constraint = float(
        utility_metrics["baseline_f1_q25"]
        - V9_SELECTED_Q25_F1_TOLERANCE
        - utility_metrics["selected_f1_q25"]
    )
    return (*base_constraints, repeated_holdout_constraint)


def v9_trial_constraints(
    trial: optuna.trial.FrozenTrial,
) -> tuple[float, ...]:
    values = trial.user_attrs.get("constraint_values")
    if values is None:
        return (1000000.0,) * 9
    return tuple(
        float(value) - V9_CONSTRAINT_EPSILON for value in values
    )


C3_POOL_MULTIPLIERS = (4, 6, 8)
C3_BOUNDARY_FRACTIONS = (0.15, 0.25, 0.35)
C3_CONFORMAL_ALPHAS = (0.05, 0.10, 0.20)
C3_CONSTRAINT_EPSILON = 0.001


def postprocess_c3_conformal_gap_pool(
    context, synthetic_pool, target_size, relabel_confidence,
    quality_weight, boundary_fraction, conformal_alpha,
):
    pool, diagnostics = postprocess_v7_synthetic_pool(
        context, synthetic_pool, target_size * 2, relabel_confidence,
        quality_weight, teacher_backend="heterogeneous",
    )
    features = sorted(context.feature_columns)
    labeled = context.train_df.loc[
        context.train_df[LABEL_COLUMN].isin([0, 1])
    ]
    unlabeled = context.train_df.loc[context.train_df[LABEL_COLUMN] == -1]
    medians = context.train_df[features].apply(
        pd.to_numeric, errors="coerce"
    ).median().fillna(0.0)
    def matrix(frame):
        return frame[features].apply(
            pd.to_numeric, errors="coerce"
        ).fillna(medians).to_numpy(np.float32)
    X_labeled, y_labeled = matrix(labeled), labeled[LABEL_COLUMN].astype(int).to_numpy()
    X_unlabeled, X_pool = matrix(unlabeled), matrix(pool)
    model_count = len(_build_v8_models(SEED))
    oof = np.full((model_count, len(y_labeled)), 0.5)
    folds = min(5, int(np.min(np.bincount(y_labeled, minlength=2))))
    splitter = StratifiedKFold(
        n_splits=max(2, folds), shuffle=True, random_state=SEED
    )
    for fold, (fit_idx, score_idx) in enumerate(
        splitter.split(X_labeled, y_labeled)
    ):
        teachers = _fit_v8_teacher_ensemble(
            X_labeled[fit_idx], y_labeled[fit_idx], X_unlabeled,
            random_seed=SEED + 1009 * (fold + 1),
        )
        oof[:, score_idx] = _v8_committee_probabilities(
            teachers, X_labeled[score_idx]
        )
    reliability = np.asarray([
        max(0.05, 0.5 * roc_auc_score(y_labeled, probability)
            + 0.5 * f1_score(y_labeled, probability >= 0.5, zero_division=0))
        for probability in oof
    ])
    reliability /= reliability.sum()
    teachers = _fit_v8_teacher_ensemble(
        X_labeled, y_labeled, X_unlabeled, random_seed=SEED + 7919
    )
    probabilities = _v8_committee_probabilities(teachers, X_pool)
    mean_probability = np.average(probabilities, axis=0, weights=reliability)
    disagreement = np.sqrt(np.average(
        np.square(probabilities - mean_probability), axis=0,
        weights=reliability,
    ))
    oof_mean = np.average(oof, axis=0, weights=reliability)
    labels = pool[LABEL_COLUMN].astype(int).to_numpy()
    label_probability = np.where(
        labels == 1, mean_probability, 1.0 - mean_probability
    )
    conformal_p = np.empty(len(pool))
    for class_id in (0, 1):
        mask = labels == class_id
        calibration = 1.0 - np.where(
            class_id == 1, oof_mean[y_labeled == class_id],
            1.0 - oof_mean[y_labeled == class_id],
        )
        conformal_p[mask] = (
            1 + np.sum(calibration[:, None] >=
                (1.0 - label_probability[mask])[None, :], axis=0)
        ) / (len(calibration) + 1)
    consensus = 1.0 - np.clip(disagreement / 0.25, 0, 1)
    uncertainty = 1.0 - np.abs(2.0 * mean_probability - 1.0)
    anchor_score = 0.45 * label_probability + 0.30 * conformal_p + 0.25 * consensus
    boundary_score = 0.40 * conformal_p + 0.35 * consensus + 0.25 * uncertainty
    eligible = (conformal_p >= conformal_alpha) & (disagreement <= 0.20)
    scaled = np.clip(
        ((pool[features].apply(pd.to_numeric, errors="coerce").fillna(medians)
          - medians) / context.train_df[features].apply(
              pd.to_numeric, errors="coerce"
          ).std().replace(0, 1).fillna(1)).to_numpy(float), -12, 12
    )
    positive_quota = int(round(target_size * np.mean(labels)))
    quotas = {0: target_size - positive_quota, 1: positive_quota}
    selected = []
    for class_id in (0, 1):
        indices = np.flatnonzero((labels == class_id) & eligible)
        quota = min(quotas[class_id], len(indices))
        boundary_candidates = indices[uncertainty[indices] >= 0.30]
        n_boundary = min(int(round(quota * boundary_fraction)), len(boundary_candidates))
        boundary = _v7_diverse_subset(
            boundary_candidates, boundary_score, scaled, n_boundary, quality_weight
        )
        anchors = _v7_diverse_subset(
            np.setdiff1d(indices, boundary), anchor_score, scaled,
            quota - len(boundary), quality_weight,
        )
        selected.extend([boundary, anchors])
    selected = np.concatenate(selected)
    if len(selected) < target_size:
        used = set(selected.tolist())
        remaining = [i for i in np.argsort(
            -(0.7 * anchor_score + 0.3 * boundary_score)
        ) if i not in used]
        selected = np.concatenate([selected, remaining[:target_size - len(selected)]])
    if len(selected) != target_size:
        raise ValueError(f"C3-Match selected {len(selected)} rows, expected {target_size}.")
    selected = np.random.default_rng(
        SEED + context.labeled_percentage * 10000
    ).permutation(selected)
    diagnostics.update({
        "c3_cross_fitted": True,
        "c3_mean_conformal_p": float(np.mean(conformal_p[selected])),
        "c3_mean_disagreement": float(np.mean(disagreement[selected])),
        "c3_boundary_fraction_selected": float(np.mean(uncertainty[selected] >= 0.30)),
    })
    return pool.iloc[selected].reset_index(drop=True), diagnostics


def evaluate_c3_distributionally_robust_validation(context, synthetic_df):
    metrics = evaluate_v9_repeated_holdout_validation(context, synthetic_df)
    metrics["objective_f1"] = float(
        0.35 * metrics["selected_f1_q25"]
        + 0.25 * metrics["primary_selected_f1"]
        + 0.15 * metrics["selected_model_min_f1"]
        + 0.15 * metrics["pure_f1"]
        + 0.10 * metrics["min_f1"]
    )
    return metrics


def compute_c3_constraint_values(utility_metrics, fidelity_metrics):
    return (*compute_v9_constraint_values(utility_metrics, fidelity_metrics), float(
        utility_metrics["baseline_f1"] - 0.12 - utility_metrics["pure_f1"]
    ))


def c3_trial_constraints(trial):
    values = trial.user_attrs.get("constraint_values")
    if values is None:
        return (1000000.0,) * 10
    return tuple(float(v) - C3_CONSTRAINT_EPSILON for v in values)

def compute_v6_constraint_values(
    utility_metrics: dict, fidelity_metrics: dict
) -> tuple[float, ...]:
    baseline_auc = utility_metrics["baseline_auc"]
    baseline_f1 = utility_metrics["baseline_f1"]
    primary_baseline_auc = utility_metrics["primary_baseline_auc"]
    labeled_percentage = utility_metrics["labeled_percentage"]
    if labeled_percentage <= 10:
        mean_margin = V6_LOW_LABEL_MEAN_AUC_MARGIN
        selected_margin = V6_LOW_LABEL_SELECTED_AUC_MARGIN
        primary_margin = V6_LOW_LABEL_PRIMARY_AUC_MARGIN
        min_auc_tolerance = V6_LOW_LABEL_MIN_AUC_TOLERANCE
        pure_auc_margin = V6_LOW_LABEL_PURE_AUC_MARGIN
        pure_f1_margin = V6_PURE_F1_MARGIN
        minimum_fidelity = V6_LOW_LABEL_MIN_FIDELITY
        min_f1_tolerance = V6_MIN_F1_TOLERANCE
    elif labeled_percentage == 20:
        mean_margin = V6_20_LABEL_MEAN_AUC_MARGIN
        selected_margin = V6_20_LABEL_SELECTED_AUC_MARGIN
        primary_margin = V6_20_LABEL_PRIMARY_AUC_MARGIN
        min_auc_tolerance = V6_20_LABEL_MIN_AUC_TOLERANCE
        pure_auc_margin = V6_20_LABEL_PURE_AUC_MARGIN
        pure_f1_margin = V6_PURE_F1_MARGIN
        minimum_fidelity = V6_20_LABEL_MIN_FIDELITY

        min_f1_tolerance = V6_20_LABEL_MIN_F1_TOLERANCE
    elif labeled_percentage >= 70:
        mean_margin = V6_70_PLUS_MEAN_AUC_MARGIN
        selected_margin = V6_70_PLUS_SELECTED_AUC_MARGIN
        primary_margin = V6_70_PLUS_PRIMARY_AUC_MARGIN
        min_auc_tolerance = V6_70_PLUS_MIN_AUC_TOLERANCE
        pure_auc_margin = V6_60_PLUS_PURE_AUC_MARGIN
        pure_f1_margin = V6_70_PLUS_PURE_F1_MARGIN
        minimum_fidelity = V6_70_PLUS_MIN_FIDELITY
        min_f1_tolerance = V6_70_PLUS_MIN_F1_TOLERANCE
    elif labeled_percentage >= 60:
        mean_margin = V6_60_PLUS_MEAN_AUC_MARGIN
        selected_margin = V6_SELECTED_AUC_MARGIN
        primary_margin = V6_PRIMARY_SELECTED_AUC_MARGIN
        min_auc_tolerance = V6_MIN_RATIO_AUC_TOLERANCE
        pure_auc_margin = V6_60_PLUS_PURE_AUC_MARGIN
        pure_f1_margin = V6_HIGH_LABEL_PURE_F1_MARGIN
        minimum_fidelity = V6_MIN_FIDELITY
        min_f1_tolerance = V6_MIN_F1_TOLERANCE
    else:
        mean_margin = V6_MEAN_AUC_MARGIN
        selected_margin = V6_SELECTED_AUC_MARGIN
        primary_margin = V6_PRIMARY_SELECTED_AUC_MARGIN
        min_auc_tolerance = V6_MIN_RATIO_AUC_TOLERANCE
        pure_auc_margin = V6_HIGH_LABEL_PURE_AUC_MARGIN
        pure_f1_margin = V6_HIGH_LABEL_PURE_F1_MARGIN
        minimum_fidelity = V6_MIN_FIDELITY
        min_f1_tolerance = V6_MIN_F1_TOLERANCE
    return (
        float(baseline_auc + mean_margin - utility_metrics["mean_auc"]),
        float(baseline_auc + selected_margin - utility_metrics["selected_ratio_auc"]),
        float(baseline_auc - min_auc_tolerance - utility_metrics["min_auc"]),
        float(primary_baseline_auc + primary_margin - utility_metrics["primary_selected_auc"]),
        float(minimum_fidelity - fidelity_metrics["fidelity_score"]),
        float(baseline_auc + pure_auc_margin - utility_metrics["pure_auc"]),
        float(baseline_f1 + pure_f1_margin - utility_metrics["pure_f1"]),
        float(baseline_f1 - min_f1_tolerance - utility_metrics["min_f1"]),
    )


def v6_trial_constraints(trial: optuna.trial.FrozenTrial) -> tuple[float, ...]:
    values = trial.user_attrs.get("constraint_values")
    if values is None:
        return (1000000.0,) * 8
    return tuple(
        float(value) - V6_CONSTRAINT_EPSILON for value in values
    )


def objective(trial: optuna.trial.Trial, context: ExperimentContext) -> float:
    model = classifier = None
    synthetic_data = synthetic_df = synthetic_labeled_df = None
    X_synth = y_synth = X_validation = y_pred = None
    v7_diagnostics = {}
    try:
        z_dim = trial.suggest_categorical("z_dim", [128, 256, 512, 1024])
        num_gen_feature = trial.suggest_categorical(
            "num_gen_feature", [128, 256, 384]
        )
        num_dis_layers = trial.suggest_categorical(
            "num_dis_layers", [1, 2, 3, 4]
        )
        num_dis_hidden = trial.suggest_categorical(
            "num_dis_hidden", [64, 128, 256, 384, 512]
        )
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        learning_rate = trial.suggest_float(
            "learning_rate", 1e-5, 1e-3, log=True
        )
        lambda_gp = trial.suggest_categorical("lambda_gp", [5, 10, 15, 20])
        kl_weight = trial.suggest_float("kl_weight", 0.5, 2.0)
        noise = trial.suggest_float("noise", 0.1, 0.3, step=0.1)

        n_train = len(context.train_df)
        max_safe_modes = max(2, n_train // 30)
        available_modes = [mode for mode in [2, 3, 5, 7] if mode <= max_safe_modes]
        num_modes = trial.suggest_categorical("num_modes", available_modes)

        semi_params = suggest_semi_supervised_parameters(trial, context.method)
        if context.method in ("fixmatch", "flexmatch", "c3_match"):
            semi_params["fixmatch_strong_strength"] = trial.suggest_float(
                "fixmatch_strong_strength",
                semi_params["fixmatch_weak_strength"],
                2.0,
            )


        pool_multiplier = 1
        relabel_confidence = 0.80
        quality_weight = 0.70
        if context.method == "c3_match":
            parameter_prefix = "c3"
            pool_choices = C3_POOL_MULTIPLIERS
            pool_multiplier = trial.suggest_categorical(
                f"{parameter_prefix}_pool_multiplier", list(pool_choices)
            )
            relabel_confidence = trial.suggest_categorical(
                f"{parameter_prefix}_relabel_confidence",
                list(V7_RELABEL_THRESHOLDS),
            )
            quality_weight = trial.suggest_categorical(
                f"{parameter_prefix}_quality_weight", list(V7_QUALITY_WEIGHTS)
            )

        logger.info(
            "Trial %s | method=%s | labels=%s%%",
            trial.number,
            context.method,
            context.labeled_percentage,
        )

        model_config = {
            **FIXED_CONFIG,
            **semi_params,
            "output": str(context.experiment_dir),
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "z_dim": z_dim,
            "num_gen_feature": num_gen_feature,
            "num_dis_layers": num_dis_layers,
            "num_dis_hidden": num_dis_hidden,
            "kl_weight": kl_weight,
            "noise": noise,
            "num_modes": num_modes,
            "lambda_gp": lambda_gp,
            "semi_supervised_method": context.method,
            "c3_fixed_step_budget": context.method == "c3_match",
        }

        model = TGANModel(**model_config)
        model.fit(context.train_df)

        synthetic_data = model.sample(
            len(context.train_df) * pool_multiplier
        )

        if LABEL_COLUMN not in synthetic_data.columns:
            logger.warning("Trial %s generated data without the target column.", trial.number)
            return 0.0

        if context.method == "c3_match":
            boundary_fraction = trial.suggest_categorical("c3_boundary_fraction", list(C3_BOUNDARY_FRACTIONS))
            conformal_alpha = trial.suggest_categorical("c3_conformal_alpha", list(C3_CONFORMAL_ALPHAS))
            synthetic_data, v7_diagnostics = postprocess_c3_conformal_gap_pool(
                context=context, synthetic_pool=synthetic_data,
                target_size=len(context.train_df),
                relabel_confidence=relabel_confidence,
                quality_weight=quality_weight,
                boundary_fraction=boundary_fraction,
                conformal_alpha=conformal_alpha,
            )
        synthetic_df = synthetic_data.copy()
        synthetic_df[LABEL_COLUMN] = pd.to_numeric(
            synthetic_df[LABEL_COLUMN], errors="coerce"
        )
        synthetic_labeled_df = synthetic_df.loc[
            synthetic_df[LABEL_COLUMN].isin([0, 1])
        ].copy()

        if synthetic_labeled_df.empty:
            logger.warning("Trial %s has no synthetic labels 0/1.", trial.number)
            return 0.0

        missing_features = set(context.feature_columns) - set(synthetic_labeled_df.columns)
        if missing_features:
            logger.warning(
                "Trial %s synthetic data is missing columns: %s",
                trial.number,
                sorted(missing_features),
            )
            return 0.0

        X_synth = synthetic_labeled_df[context.feature_columns].to_numpy()
        y_synth = synthetic_labeled_df[LABEL_COLUMN].astype(int).to_numpy()
        if np.unique(y_synth).size < 2:
            logger.warning("Trial %s generated only one synthetic class.", trial.number)
            return 0.0

        selected_threshold = 0.5
        utility_metrics = {}
        if context.method == "c3_match":
            utility_metrics = evaluate_c3_distributionally_robust_validation(
                context, synthetic_labeled_df
            )
            f1 = utility_metrics["objective_f1"]
            validation_auc = utility_metrics["mean_auc"]
            selected_threshold = utility_metrics["selected_threshold"]
        else:
            classifier = CatBoostClassifier(
                iterations=100,
                verbose=0,
                random_seed=SEED,
                allow_writing_files=False,
            )
            classifier.fit(X_synth, y_synth)
            X_validation = context.validation_df[
                context.feature_columns
            ].to_numpy()
            validation_probability = classifier.predict_proba(
                X_validation
            )[:, 1]
            validation_auc = roc_auc_score(
                context.y_validation, validation_probability
            )
            y_pred = classifier.predict(X_validation)
            f1 = f1_score(context.y_validation, y_pred, zero_division=0)

        if context.method == "c3_match":
            fidelity_metrics = compute_v8_fidelity_metrics(
                context.train_df,
                synthetic_labeled_df,
                context.feature_columns,
            )
        else:
            fidelity_metrics = {}
        constraint_values = ()
        feasible = True
        if context.method == "c3_match":
            constraint_values = compute_c3_constraint_values(
                utility_metrics, fidelity_metrics
            )
            feasible = all(value <= C3_CONSTRAINT_EPSILON for value in constraint_values)

        score = float(f1)

        trial.set_user_attr("validation_f1", float(f1))
        trial.set_user_attr("validation_auc", float(validation_auc))
        trial.set_user_attr("selected_threshold", float(selected_threshold))
        trial.set_user_attr("objective_score", float(score))
        if utility_metrics:
            trial.set_user_attr(
                "validation_f1_min", utility_metrics["min_f1"]
            )
            trial.set_user_attr(
                "validation_f1_std", utility_metrics["f1_std"]
            )
            trial.set_user_attr(
                "validation_f1_mean", utility_metrics["mean_f1"]
            )
            if "max_f1" in utility_metrics:
                trial.set_user_attr(
                    "validation_f1_max", utility_metrics["max_f1"]
                )
                trial.set_user_attr(
                    "pure_synthetic_f1", utility_metrics["pure_f1"]
                )
                trial.set_user_attr(
                    "pure_synthetic_auc", utility_metrics["pure_auc"]
                )
                trial.set_user_attr(
                    "baseline_validation_f1", utility_metrics["baseline_f1"]
                )
                trial.set_user_attr(
                    "baseline_validation_auc", utility_metrics["baseline_auc"]
                )
            if "selected_f1_q25" in utility_metrics:
                trial.set_user_attr(
                    "selected_validation_f1_q25",
                    utility_metrics["selected_f1_q25"],
                )
                trial.set_user_attr(
                    "baseline_validation_f1_q25",
                    utility_metrics["baseline_f1_q25"],
                )
            if "selected_model_min_f1" in utility_metrics:
                trial.set_user_attr(
                    "selected_model_min_f1",
                    utility_metrics["selected_model_min_f1"],
                )
                trial.set_user_attr(
                    "selected_model_min_auc",
                    utility_metrics["selected_model_min_auc"],
                )
            if "selected_ratio" in utility_metrics:
                trial.set_user_attr(
                    "selected_validation_ratio", utility_metrics["selected_ratio"]
                )
                trial.set_user_attr(
                    "selected_ratio_auc", utility_metrics["selected_ratio_auc"]
                )
                trial.set_user_attr(
                    "validation_auc_min", utility_metrics["min_auc"]
                )
                trial.set_user_attr(
                    "pure_synthetic_threshold", utility_metrics["pure_threshold"]
                )
            if "primary_selected_ratio" in utility_metrics:
                trial.set_user_attr(
                    "primary_selected_validation_ratio",
                    utility_metrics["primary_selected_ratio"],
                )
                trial.set_user_attr(
                    "primary_selected_validation_f1",
                    utility_metrics["primary_selected_f1"],
                )
                trial.set_user_attr(
                    "primary_selected_validation_auc",
                    utility_metrics["primary_selected_auc"],
                )
                trial.set_user_attr(
                    "primary_selected_threshold",
                    utility_metrics["primary_selected_threshold"],
                )
                trial.set_user_attr(
                    "primary_baseline_validation_f1",
                    utility_metrics["primary_baseline_f1"],
                )
                trial.set_user_attr(
                    "primary_baseline_validation_auc",
                    utility_metrics["primary_baseline_auc"],
                )
            for ratio, ratio_score in utility_metrics["ratio_f1"].items():
                trial.set_user_attr(
                    f"validation_f1_synth_{ratio}", float(ratio_score)
                )
            for ratio, ratio_score in utility_metrics["ratio_auc"].items():
                trial.set_user_attr(
                    f"validation_auc_synth_{ratio}", float(ratio_score)
                )
            for ratio, ratio_score in utility_metrics.get(
                "ratio_f1_q25", {}
            ).items():
                trial.set_user_attr(
                    f"validation_f1_q25_synth_{ratio}",
                    float(ratio_score),
                )
            for ratio, threshold in utility_metrics.get("ratio_threshold", {}).items():
                trial.set_user_attr(
                    f"validation_threshold_synth_{ratio}", float(threshold)
                )
            for ratio, ratio_score in utility_metrics.get("primary_ratio_f1", {}).items():
                trial.set_user_attr(
                    f"primary_validation_f1_synth_{ratio}", float(ratio_score)
                )
            for ratio, ratio_score in utility_metrics.get("primary_ratio_auc", {}).items():
                trial.set_user_attr(
                    f"primary_validation_auc_synth_{ratio}", float(ratio_score)
                )
            for ratio, threshold in utility_metrics.get("primary_ratio_threshold", {}).items():
                trial.set_user_attr(
                    f"primary_validation_threshold_synth_{ratio}", float(threshold)
                )
            for model_name, ratio_scores in utility_metrics.get(
                "model_ratio_f1", {}
            ).items():
                for ratio, ratio_score in ratio_scores.items():
                    trial.set_user_attr(
                        f"{model_name}_validation_f1_synth_{ratio}",
                        float(ratio_score),
                    )
            for model_name, ratio_scores in utility_metrics.get(
                "model_ratio_auc", {}
            ).items():
                for ratio, ratio_score in ratio_scores.items():
                    trial.set_user_attr(
                        f"{model_name}_validation_auc_synth_{ratio}",
                        float(ratio_score),
                    )
        for metric_name, metric_value in fidelity_metrics.items():
            trial.set_user_attr(metric_name, float(metric_value))
        for metric_name, metric_value in v7_diagnostics.items():
            trial.set_user_attr(metric_name, metric_value)

        trial.set_user_attr("constraint_values", list(constraint_values))
        trial.set_user_attr("feasible", feasible)
        trial.set_user_attr("valid", feasible)
        if constraint_values:
            constraint_epsilon = (
                C3_CONSTRAINT_EPSILON if context.method == "c3_match" else 0.0
            )
            candidate_violation = sum(
                max(0.0, float(value) - constraint_epsilon)
                for value in constraint_values
            )
            candidate_is_closer = (
                candidate_violation < context.closest_candidate_violation
                or (
                    candidate_violation == context.closest_candidate_violation
                    and score > context.closest_candidate_score
                )
            )
            if candidate_is_closer:
                context.closest_candidate_violation = candidate_violation
                context.closest_candidate_score = score
                context.closest_candidate_trial_number = trial.number
                context.closest_candidate_synthetic_data = synthetic_data.copy()

        if feasible and score > context.best_score:
            context.best_score = score
            context.best_trial_number = trial.number
            context.best_synthetic_data = synthetic_data.copy()
        return score

    except Exception as error:
        logger.exception("Trial %s failed: %s", trial.number, error)
        return 0.0

    finally:
        model = None
        classifier = None
        synthetic_data = None
        synthetic_df = None
        synthetic_labeled_df = None
        X_synth = None
        y_synth = None
        X_validation = None
        y_pred = None
        keras.backend.clear_session()
        gc.collect()


def export_best_trial(
    context: ExperimentContext, study: optuna.Study
) -> dict:
    valid_trials = [
        trial
        for trial in study.trials
        if (
            trial.state == optuna.trial.TrialState.COMPLETE
            and trial.value is not None
            and trial.user_attrs.get("valid") is True
        )
    ]
    if not valid_trials:
        candidate_note = ""
        if context.closest_candidate_synthetic_data is not None:
            candidate_dir = RESULTS_ROOT / context.method
            candidate_dir.mkdir(parents=True, exist_ok=True)
            candidate_path = (
                candidate_dir
                / f"closest_candidate_{context.labeled_percentage}.csv"
            )
            context.closest_candidate_synthetic_data.to_csv(
                candidate_path, index=False
            )
            candidate_note = f" Closest candidate saved at {candidate_path}."
        completed_with_constraints = [
            trial
            for trial in study.trials
            if (
                trial.state == optuna.trial.TrialState.COMPLETE
                and trial.value is not None
                and trial.user_attrs.get("constraint_values") is not None
            )
        ]
        diagnostic = candidate_note
        if completed_with_constraints:
            constraint_epsilon = (
                C3_CONSTRAINT_EPSILON if context.method == "c3_match" else 0.0
            )
            def total_violation(trial: optuna.trial.FrozenTrial) -> float:
                return sum(
                    max(0.0, float(value) - constraint_epsilon)
                    for value in trial.user_attrs["constraint_values"]
                )

            closest_trial = min(
                completed_with_constraints,
                key=lambda trial: (total_violation(trial), -float(trial.value)),
            )
            closest_constraints = tuple(
                round(float(value), 6)
                for value in closest_trial.user_attrs["constraint_values"]
            )
            diagnostic += (
                f" Closest trial: {closest_trial.number}; "
                f"F1 objective={float(closest_trial.value):.6f}; "
                f"total constraint violation={total_violation(closest_trial):.6f}; "
                f"constraints={closest_constraints}."
            )
        raise RuntimeError(
            "No valid Optuna trial completed successfully; no synthetic data was "
            f"exported.{diagnostic}"
        )

    best_trial = max(valid_trials, key=lambda trial: trial.value)
    if (
        context.best_synthetic_data is None
        or context.best_trial_number != best_trial.number
    ):
        raise RuntimeError(
            "The best synthetic dataset was not retained in memory for export."
        )

    method_result_dir = RESULTS_ROOT / context.method
    method_result_dir.mkdir(parents=True, exist_ok=True)

    destination_synthetic = (
        method_result_dir / f"synthetic_data_{context.labeled_percentage}.csv"
    )
    context.best_synthetic_data.to_csv(destination_synthetic, index=False)

    is_c3_match = context.method == "c3_match"
    validation_ratios = V6_SYNTHETIC_RATIOS if is_c3_match else ()
    objective_name = (
        "conformal_gap_distributionally_robust_f1_only"
        if is_c3_match
        else "validation_f1"
    )
    training_protocol = {
        "optuna_objective": objective_name,
        "c3_fixed_step_budget": is_c3_match,
        "adaptive_step_budget": is_c3_match,
        "validation_synthetic_ratios": list(validation_ratios),
    }
    if is_c3_match:
        training_protocol.update({
            "validation_models": list(V8_VALIDATION_MODEL_NAMES),
            "final_evaluator_used_during_selection": False,
            "threshold_search": "0.10 to 0.89 by 0.01 on validation",
            "selection": "maximize F1 among feasible trials",
            "postprocessing": {
                "pool_multiplier": best_trial.params.get("c3_pool_multiplier"),
                "relabel_confidence": best_trial.params.get("c3_relabel_confidence"),
                "quality_weight": best_trial.params.get("c3_quality_weight"),
                "boundary_fraction": best_trial.params.get("c3_boundary_fraction"),
                "conformal_alpha": best_trial.params.get("c3_conformal_alpha"),
                "teacher_models": list(V8_CURATOR_MODEL_NAMES),
                "uses_catboost": False,
                "uses_test_data": False,
                "exact_training_matches_allowed": False,
                "criteria": ["conformal_gap", "heterogeneous_consensus", "real_density", "diversity"],
            },
            "constraints": {
                "policy": "fixed_for_all_label_percentages",
                "feasibility_epsilon": C3_CONSTRAINT_EPSILON,
            },
        })
    summary = {
        "method": context.method,
        "training_protocol": training_protocol,
        "labeled_percentage": context.labeled_percentage,
        "best_trial_id": best_trial.number,
        "best_objective_score": float(best_trial.value),
        "best_validation_f1_score": best_trial.user_attrs.get("validation_f1"),
        "validation_metrics": {
            "auc": best_trial.user_attrs.get("validation_auc"),
            "selected_threshold": best_trial.user_attrs.get("selected_threshold"),
            "fidelity_score": best_trial.user_attrs.get("fidelity_score"),
            "marginal_quantile_distance": best_trial.user_attrs.get("marginal_quantile_distance"),
            "conditional_quantile_distance": best_trial.user_attrs.get("conditional_quantile_distance"),
            "correlation_error": best_trial.user_attrs.get("correlation_error"),
            "legacy_fidelity_score": best_trial.user_attrs.get("legacy_fidelity_score"),
            "mean_ks_distance": best_trial.user_attrs.get("mean_ks_distance"),
            "bidirectional_nn_distance": best_trial.user_attrs.get("bidirectional_nn_distance"),
            "synthetic_nn_distance_p05": best_trial.user_attrs.get("synthetic_nn_distance_p05"),
            "coverage_score": best_trial.user_attrs.get("coverage_score"),
            "real_synthetic_detector_auc": best_trial.user_attrs.get("real_synthetic_detector_auc"),
            "real_synthetic_detectability": best_trial.user_attrs.get("real_synthetic_detectability"),
            "f1_score": best_trial.user_attrs.get("validation_f1"),
            "f1_mean": best_trial.user_attrs.get("validation_f1_mean"),
            "f1_max": best_trial.user_attrs.get("validation_f1_max"),
            "f1_min": best_trial.user_attrs.get("validation_f1_min"),
            "f1_std": best_trial.user_attrs.get("validation_f1_std"),
            "pure_synthetic_f1": best_trial.user_attrs.get("pure_synthetic_f1"),
            "pure_synthetic_auc": best_trial.user_attrs.get("pure_synthetic_auc"),
            "baseline_validation_f1": best_trial.user_attrs.get("baseline_validation_f1"),
            "baseline_validation_auc": best_trial.user_attrs.get("baseline_validation_auc"),
            "constraint_values": best_trial.user_attrs.get("constraint_values"),
            "feasible": best_trial.user_attrs.get("feasible"),
            "selected_validation_ratio": best_trial.user_attrs.get("selected_validation_ratio"),
            "selected_ratio_auc": best_trial.user_attrs.get("selected_ratio_auc"),
            "selected_validation_f1_q25": best_trial.user_attrs.get(
                "selected_validation_f1_q25"
            ),
            "baseline_validation_f1_q25": best_trial.user_attrs.get(
                "baseline_validation_f1_q25"
            ),
            "selected_model_min_f1": best_trial.user_attrs.get("selected_model_min_f1"),
            "selected_model_min_auc": best_trial.user_attrs.get("selected_model_min_auc"),
            "auc_min": best_trial.user_attrs.get("validation_auc_min"),
            "pure_synthetic_threshold": best_trial.user_attrs.get("pure_synthetic_threshold"),
            "primary_selected_validation_ratio": best_trial.user_attrs.get(
                "primary_selected_validation_ratio"
            ),
            "primary_selected_validation_f1": best_trial.user_attrs.get(
                "primary_selected_validation_f1"
            ),
            "primary_selected_validation_auc": best_trial.user_attrs.get(
                "primary_selected_validation_auc"
            ),
            "primary_selected_threshold": best_trial.user_attrs.get(
                "primary_selected_threshold"
            ),
            "primary_baseline_validation_f1": best_trial.user_attrs.get(
                "primary_baseline_validation_f1"
            ),
            "primary_baseline_validation_auc": best_trial.user_attrs.get(
                "primary_baseline_validation_auc"
            ),
            "f1_by_synthetic_ratio": {
                str(ratio): best_trial.user_attrs.get(
                    f"validation_f1_synth_{ratio}"
                )
                for ratio in validation_ratios
            },
            "auc_by_synthetic_ratio": {
                str(ratio): best_trial.user_attrs.get(
                    f"validation_auc_synth_{ratio}"
                )
                for ratio in validation_ratios
            },
            "f1_q25_by_synthetic_ratio": {
                str(ratio): best_trial.user_attrs.get(
                    f"validation_f1_q25_synth_{ratio}"
                )
                for ratio in validation_ratios
            },
            "threshold_by_synthetic_ratio": {
                str(ratio): best_trial.user_attrs.get(
                    f"validation_threshold_synth_{ratio}"
                )
                for ratio in validation_ratios
            },
            "primary_f1_by_synthetic_ratio": {
                str(ratio): best_trial.user_attrs.get(
                    f"primary_validation_f1_synth_{ratio}"
                )
                for ratio in validation_ratios
            },
            "primary_auc_by_synthetic_ratio": {
                str(ratio): best_trial.user_attrs.get(
                    f"primary_validation_auc_synth_{ratio}"
                )
                for ratio in validation_ratios
            },
            "primary_threshold_by_synthetic_ratio": {
                str(ratio): best_trial.user_attrs.get(
                    f"primary_validation_threshold_synth_{ratio}"
                )
                for ratio in validation_ratios
            },
        },
        "hyperparameters": best_trial.params,
        "seed": SEED,
        "train_path": str(context.train_path),
        "validation_path": str(context.validation_path),
        "test_path_reserved": str(TEST_PATH),
        "synthetic_data": str(destination_synthetic),
    }

    summary_path = (
        method_result_dir / f"best_hyperparameters_{context.labeled_percentage}.json"
    )
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    with open(context.experiment_dir / "optimization_results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    logger.info(
        "Best trial exported from memory: trial %s -> %s",
        best_trial.number,
        destination_synthetic,
    )
    return summary


def create_progress(method: str, labeled_percentage: int) -> tuple[Progress, int]:
    method_name = {
        "pseudo_labeling": "Pseudo-Labeling",
        "fixmatch": "FixMatch",
        "flexmatch": "FlexMatch",
        "c3_match": "C3-Match",
    }[method]
    progress = Progress(
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        TextColumn("F1: {task.fields[trial_f1]}"),
        TextColumn("Melhor F1: {task.fields[best_f1]}"),
        speed_estimate_period=24 * 60 * 60,
    )
    task_id = progress.add_task(
        f"{method_name} - {labeled_percentage}%",
        total=N_TRIALS,
        trial_f1="--",
        best_f1="--",
    )
    return progress, task_id


def make_progress_callback(progress: Progress, task_id: int):
    def callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        valid_scores = [
            completed_trial.value
            for completed_trial in study.trials
            if (
                completed_trial.state == optuna.trial.TrialState.COMPLETE
                and completed_trial.value is not None
                and completed_trial.user_attrs.get("valid") is True
            )
        ]
        trial_f1 = (
            f"{trial.value:.4f}"
            if trial.user_attrs.get("valid") is True and trial.value is not None
            else "invalida"
        )
        best_f1 = f"{max(valid_scores):.4f}" if valid_scores else "--"
        progress.update(
            task_id,
            completed=len(study.trials),
            trial_f1=trial_f1,
            best_f1=best_f1,
        )

    return callback

def enqueue_c3_warm_starts(study: optuna.Study, labeled_percentage: int) -> None:
    allowed={"z_dim","num_gen_feature","num_dis_layers","num_dis_hidden","batch_size","learning_rate","lambda_gp","kl_weight","noise","num_modes","fixmatch_weak_strength","fixmatch_strong_strength","c3_ema_momentum","c3_teacher_blend","c3_unsup_weight","c3_confidence_center","c3_auc_weight","c3_f1_weight","c3_mmd_weight","c3_generator_utility_weight","c3_step_budget_ratio","c3_pool_multiplier","c3_relabel_confidence","c3_quality_weight","c3_boundary_fraction","c3_conformal_alpha"}
    for warm_method in ("pseudo_labeling", "c3_match"):
        path=RESULTS_ROOT/warm_method/f"best_hyperparameters_{labeled_percentage}.json"
        if path.exists():
            saved=json.loads(path.read_text(encoding="utf-8")).get("hyperparameters",{})
            study.enqueue_trial({key:value for key,value in saved.items() if key in allowed})

def run_experiment(method: str, labeled_percentage: int) -> dict:
    context = load_context(method, labeled_percentage)
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(
            seed=SEED,
            constraints_func=c3_trial_constraints if method == "c3_match" else None,
        ),
        study_name=f"sttgan_{DATASET_NAME}_{method}_{labeled_percentage}",
    )
    if method == "c3_match":
        enqueue_c3_warm_starts(study, labeled_percentage)
    progress, task_id = create_progress(method, labeled_percentage)
    with Live(progress, refresh_per_second=8, transient=False):
        study.optimize(
            lambda trial: objective(trial, context),
            n_trials=N_TRIALS,
            n_jobs=N_JOBS,
            timeout=TIMEOUT,
            show_progress_bar=SHOW_PROGRESS_BAR,
            callbacks=[make_progress_callback(progress, task_id)],
        )
    return export_best_trial(context, study)


def audit_c3_candidate(method: str, labeled_percentage: int) -> dict:
    context = load_context(method, labeled_percentage)
    result_dir = RESULTS_ROOT / method
    candidate_path = result_dir / f"closest_candidate_{labeled_percentage}.csv"
    if not candidate_path.exists():
        raise FileNotFoundError(f"Candidate not found: {candidate_path}")

    candidate = pd.read_csv(candidate_path)
    if LABEL_COLUMN not in candidate.columns:
        raise ValueError(f"Candidate is missing label column: {LABEL_COLUMN}")
    candidate[LABEL_COLUMN] = pd.to_numeric(candidate[LABEL_COLUMN], errors="coerce")
    candidate_labeled = candidate.loc[candidate[LABEL_COLUMN].isin([0, 1])].copy()
    if candidate_labeled.empty or candidate_labeled[LABEL_COLUMN].nunique() < 2:
        raise ValueError("Candidate must contain both target classes 0 and 1.")

    utility = evaluate_c3_distributionally_robust_validation(
        context, candidate_labeled
    )
    fidelity = compute_v8_fidelity_metrics(
        context.train_df, candidate_labeled, context.feature_columns
    )
    constraints = compute_c3_constraint_values(utility, fidelity)
    constraint_epsilon = C3_CONSTRAINT_EPSILON
    feasible = all(value <= constraint_epsilon for value in constraints)
    report = {
        "method": method,
        "labeled_percentage": labeled_percentage,
        "candidate": str(candidate_path),
        "feasible": feasible,
        "constraint_epsilon": constraint_epsilon,
        "constraint_values": [float(value) for value in constraints],
        "effective_constraint_values": [
            float(value - constraint_epsilon) for value in constraints
        ],
        "objective_f1": float(utility["objective_f1"]),
        "mean_f1": float(utility["mean_f1"]),
        "min_f1": float(utility["min_f1"]),
        "mean_auc": float(utility["mean_auc"]),
        "selected_ratio": int(utility["selected_ratio"]),
        "selected_ratio_auc": float(utility["selected_ratio_auc"]),
        "selected_f1_q25": (
            float(utility["selected_f1_q25"])
            if "selected_f1_q25" in utility
            else None
        ),
        "baseline_f1_q25": (
            float(utility["baseline_f1_q25"])
            if "baseline_f1_q25" in utility
            else None
        ),
        "pure_f1": float(utility["pure_f1"]),
        "pure_auc": float(utility["pure_auc"]),
        "fidelity_score": float(fidelity["fidelity_score"]),
    }
    if feasible:
        destination = result_dir / f"synthetic_data_{labeled_percentage}.csv"
        candidate.to_csv(destination, index=False)
        report["promoted_to"] = str(destination)
    report_path = result_dir / f"candidate_audit_{labeled_percentage}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Optimize {DATASET_NAME} STTGAN scenarios from a chosen start "
            "point."
        )
    )
    parser.add_argument(
        "--start-method",
        choices=METHODS,
        default="c3_match",
        help="Method from which to start the batch.",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        help=(
            "Run only this method. Combine with --label-pct to run exactly "
            "one scenario."
        ),
    )
    parser.add_argument(
        "--basic",
        action="store_true",
        help=(
            "Run only pseudo-labeling, FixMatch and FlexMatch, from 10%% to "
            "100%% labeled data."
        ),
    )
    percentage_mode = parser.add_mutually_exclusive_group()
    percentage_mode.add_argument(
        "--label-pct",
        type=int,
        choices=LABEL_PERCENTAGES,
        help=(
            "Run only this labeled-data percentage. With --method, runs only "
            "that method and percentage."
        ),
    )
    percentage_mode.add_argument(
        "--start-label-pct",
        type=int,
        choices=LABEL_PERCENTAGES,
        default=LABEL_PERCENTAGES[0],
        help="First labeled-data percentage to run for the start method.",
    )
    parser.add_argument(
        "--audit-candidate",
        action="store_true",
        help=(
            "Validate a C3-Match closest_candidate using validation only and "
            "promote it when all current constraints pass."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Random seed for the GAN, the Optuna sampler and the validation "
            f"classifiers (default: ${SEED_ENV_VAR} or 42)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Write everything (synthetic CSV, best hyperparameters, Optuna "
            "working files and a provenance/ folder with the git commit, "
            "package versions and the real data used) into this folder "
            "instead of output/results and output_optuna_<dataset>."
        ),
    )
    parser.add_argument(
        "--isolated-scenario",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--run-method", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument(
        "--run-label-pct",
        type=int,
        choices=LABEL_PERCENTAGES,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if args.basic and (
        args.method is not None
        or args.label_pct is not None
        or args.audit_candidate
    ):
        parser.error(
            "--basic cannot be combined with --method, --label-pct or "
            "--audit-candidate."
        )
    return args


def write_provenance(
    output_dir: Path, run_name: str, label_percentages: list[int]
) -> None:
    """Record what is needed to reproduce the classifier results from this run."""
    provenance_dir = output_dir / "provenance" / run_name
    data_copy_dir = provenance_dir / "data"
    data_copy_dir.mkdir(parents=True, exist_ok=True)

    def run(command: list[str]) -> str:
        try:
            return subprocess.run(
                command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
            ).stdout
        except OSError as error:
            return f"<failed to run {command[0]}: {error}>"

    (provenance_dir / "pip_freeze.txt").write_text(
        run([sys.executable, "-m", "pip", "freeze"]), encoding="utf-8"
    )
    (provenance_dir / "git_status.txt").write_text(
        run(["git", "status", "--short"]), encoding="utf-8"
    )
    (provenance_dir / "uncommitted_changes.patch").write_text(
        run(["git", "diff", "HEAD"]), encoding="utf-8"
    )

    data_files = [VALIDATION_PATH, TEST_PATH] + [
        DATA_DIR / f"{DATASET_FILE_PREFIX}_train_{pct}.csv"
        for pct in label_percentages
    ]
    data_hashes = {}
    for path in data_files:
        if path.exists():
            shutil.copy2(path, data_copy_dir / path.name)
            data_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    run_info = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "seed": SEED,
        "dataset": DATASET_NAME,
        "git_commit": run(["git", "rev-parse", "HEAD"]).strip() or None,
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "data_sha256": data_hashes,
    }
    (provenance_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2), encoding="utf-8"
    )


def run_isolated_scenario(method: str, labeled_percentage: int) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--isolated-scenario",
        "--run-method",
        method,
        "--run-label-pct",
        str(labeled_percentage),
    ]
    child_env = {**os.environ, SEED_ENV_VAR: str(SEED)}
    if OUTPUT_DIR_OVERRIDE:
        child_env[OUTPUT_DIR_ENV_VAR] = OUTPUT_DIR_OVERRIDE
    completed = subprocess.run(command, check=False, env=child_env)
    if completed.returncode != 0:
        return {
            "method": method,
            "labeled_percentage": labeled_percentage,
            "status": "failed",
            "error": f"Child process exited with code {completed.returncode}",
        }

    result_path = RESULTS_ROOT / method / f"best_hyperparameters_{labeled_percentage}.json"
    if not result_path.exists():
        return {
            "method": method,
            "labeled_percentage": labeled_percentage,
            "status": "failed",
            "error": "Child completed without exporting best_hyperparameters JSON.",
        }
    return json.loads(result_path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    requested_seed = getattr(args, "seed", None)
    requested_output = getattr(args, "output_dir", None)
    restart_env = {}
    if requested_seed is not None and requested_seed != SEED:
        restart_env[SEED_ENV_VAR] = str(requested_seed)
    if requested_output is not None and (
        OUTPUT_DIR_OVERRIDE is None
        or requested_output.resolve() != Path(OUTPUT_DIR_OVERRIDE).resolve()
    ):
        restart_env[OUTPUT_DIR_ENV_VAR] = str(requested_output.resolve())
    if restart_env:
        # SEED and the output paths are read at import time (global RNGs,
        # function defaults), so restart the process with them in the environment.
        os.execve(
            sys.executable,
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
            {**os.environ, **restart_env},
        )
    if OUTPUT_DIR_OVERRIDE and not args.isolated_scenario:
        run_name = (
            "basic" if args.basic else (args.method or f"from_{args.start_method}")
        ) + (f"_{args.label_pct}" if args.label_pct is not None else "_all")
        write_provenance(
            RESULTS_ROOT,
            run_name,
            [args.label_pct] if args.label_pct is not None else LABEL_PERCENTAGES,
        )
    batch_results = []
    if args.audit_candidate:
        if args.method != "c3_match" or args.label_pct is None:
            raise ValueError(
                "--audit-candidate requires --method c3_match and --label-pct."
            )
        report = audit_c3_candidate(args.method, args.label_pct)
        return 0 if report["feasible"] else 2


    if args.isolated_scenario:
        if args.run_method is None or args.run_label_pct is None:
            raise ValueError("An isolated scenario requires method and label percentage.")
        try:
            run_experiment(args.run_method, args.run_label_pct)
        except Exception as error:
            logger.exception(
                "Experiment failed | method=%s | labels=%s%% | error=%s",
                args.run_method,
                args.run_label_pct,
                error,
            )
            return 1
        return 0

    if args.basic:
        methods_to_run = BASIC_METHODS
    elif args.method is not None:
        methods_to_run = [args.method]
    elif args.label_pct is not None:
        methods_to_run = METHODS
    else:
        start_method_index = METHODS.index(args.start_method)
        methods_to_run = METHODS[start_method_index:]

    for method in methods_to_run:
        logger.info("=" * 100)
        logger.info("STARTING BATCH FOR METHOD: %s", method)
        logger.info("=" * 100)

        label_percentages = (
            BASIC_LABEL_PERCENTAGES
            if args.basic
            else [args.label_pct]
            if args.label_pct is not None
            else LABEL_PERCENTAGES
        )
        if (
            not args.basic
            and args.label_pct is None
            and args.method is None
            and method == args.start_method
        ):
            start_label_index = LABEL_PERCENTAGES.index(args.start_label_pct)
            label_percentages = LABEL_PERCENTAGES[start_label_index:]

        for labeled_percentage in label_percentages:
            batch_results.append(run_isolated_scenario(method, labeled_percentage))

    OPTUNA_ROOT.mkdir(parents=True, exist_ok=True)
    batch_summary_path = OPTUNA_ROOT / "batch_summary.json"
    with open(batch_summary_path, "w", encoding="utf-8") as handle:
        json.dump(batch_results, handle, indent=2)

    logger.info("Batch finished. Summary saved to: %s", batch_summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
