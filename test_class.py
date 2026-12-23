#!/usr/bin/env python3

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

np.random.seed(42)

ACTIVE_DATASET = os.getenv("STTGAN_DATASET", "ckd")
DATASET_CONFIGS = {
    "ckd": {
        "data_dir": Path("data") / "ckd",
        "file_prefix": "ckd",
        "label_column": "CKD progression",
        "evaluation_protocol": "ckd_validation_only_stratified_v2",
        "synthetic_root": (
            Path("output") / "results" / "ckd" / "output" / "results"
        ),
        "output_root": (
            Path("output") / "classification_results_fttransformer" / "ckd"
        ),
        "categorical_feature_indices": tuple(range(11)),
        "categorical_levels": (
            (1, 2), (1, 2, 3, 4), (2, 3, 4, 5), (0, 1),
            (1, 2, 3), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1),
        ),
    },
    "diabetes": {
        "data_dir": Path("data") / "diabetes",
        "file_prefix": "diabetes",
        "label_column": "diabetic",
        "evaluation_protocol": "diabetes_validation_only_stratified_v1",
        "synthetic_root": Path("output") / "results" / "diabetes",
        "output_root": (
            Path("output") / "classification_results" / "diabetes"
        ),
        "categorical_feature_indices": (1, 9, 10, 11, 12, 13),
        "categorical_levels": (
            (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1),
        ),
    },
    "cardiovascular": {
        "data_dir": Path("data") / "cardiovascular",
        "file_prefix": "cardiovascular",
        "label_column": "target",
        "evaluation_protocol": "cardiovascular_validation_only_stratified_v1",
        "synthetic_root": Path("output") / "results" / "cardiovascular",
        "output_root": (
            Path("output") / "classification_results" / "cardiovascular"
        ),
        "categorical_feature_indices": (3, 4),
        "categorical_levels": (
            (0, 1), (0, 1),
        ),
    },
    "heart": {
        "data_dir": Path("data") / "heart",
        "file_prefix": "heart",
        "label_column": "HeartDisease",
        "evaluation_protocol": "heart_validation_only_stratified_v1",
        "synthetic_root": Path("output") / "results" / "heart",
        "output_root": (
            Path("output") / "classification_results_fttransformer" / "heart"
        ),
        "categorical_feature_indices": (5, 6, 7, 8, 9, 10),
        "categorical_levels": (
            (0, 1),
            (0, 1, 2, 3),
            (0, 1),
            (0, 1, 2),
            (0, 1),
            (0, 1, 2),
        ),
    },
}
DATASET_CONFIG = DATASET_CONFIGS[ACTIVE_DATASET]
DATASET_NAME = ACTIVE_DATASET
DATASET_FILE_PREFIX = DATASET_CONFIG["file_prefix"]
LABEL_COLUMN = DATASET_CONFIG["label_column"]
DATA_DIR = DATASET_CONFIG["data_dir"]
TEST_PATH = DATA_DIR / f"{DATASET_FILE_PREFIX}_test.csv"
VALIDATION_PATH = DATA_DIR / f"{DATASET_FILE_PREFIX}_validation.csv"
EVALUATION_PROTOCOL = DATASET_CONFIG["evaluation_protocol"]
OUTPUT_BASE_DIR = DATASET_CONFIG["output_root"]
LABEL_PERCENTAGES = list(range(100, 0, -10))
SYNTHETIC_INCREMENTS = list(range(0, 101, 10))
ROBUST_VALIDATION_REPEATS = 12
ROBUST_VALIDATION_TEST_SIZE = 0.40
BASIC_SSL_COMPARISON_METHODS = (
    "pseudo_labeling", "fixmatch", "flexmatch",
)
SSL_COMPARISON_METHODS = (*BASIC_SSL_COMPARISON_METHODS, "c3_match")

_DISPLAY_NAMES = {
    "ctgan": "CTGAN",
    "pseudo_labeling": "Pseudo-Labeling",
    "fixmatch": "FixMatch",
    "flexmatch": "FlexMatch",
    "c3_match": "C3-Match",
}
def build_source_variants(synthetic_root, output_root):
    return {
        method: {
            "display_name": display_name,
            "synthetic_dir": Path(synthetic_root) / method,
            "output_dir": Path(output_root) / method,
        }
        for method, display_name in _DISPLAY_NAMES.items()
    }


SOURCE_VARIANTS = build_source_variants(
    DATASET_CONFIG["synthetic_root"], OUTPUT_BASE_DIR
)

RESULT_COLUMNS = [
    "Classificador",
    "Cenário",
    "% Real",
    "% Sintético",
    "Total Dados",
    "AUC",
    "AUC DP",
    "AUC Validação",
    "AUC Validação DP",
    "Brier",
    "Brier DP",
    "Brier Validação",
    "Brier Validação DP",
    "F1",
    "F1 DP",
    "F1 Validação",
    "F1 Validação DP",
    "F1 Validação Robusta",
    "F1 Validação Robusta DP",
    "Acurácia",
    "Acurácia DP",
    "Precisão",
    "Precisão DP",
    "Recall",
    "Recall DP",
    "Threshold",
    "Threshold DP",
    "Execuções",
    "Seed Inicial",
    "Protocolo",
    "% Rótulos",
]


class SelfTrainingClassifier:
    def __init__(self, base_classifier, confidence_threshold=0.75, max_iterations=5, verbose=True):
        self.base_classifier = base_classifier
        self.confidence_threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.classifier = None
        self.training_history = []

    def _new_classifier(self):
        return clone(self.base_classifier)

    def fit(self, X_labeled, y_labeled, X_unlabeled=None):
        X_labeled = np.asarray(X_labeled)
        y_labeled = np.asarray(y_labeled).astype(int)
        X_unlabeled = np.asarray(X_unlabeled) if X_unlabeled is not None else np.empty((0, X_labeled.shape[1]))

        if len(X_labeled) == 0:
            raise ValueError("Self-Training precisa de pelo menos uma amostra rotulada.")
        if len(np.unique(y_labeled)) < 2:
            raise ValueError("Self-Training precisa das classes 0 e 1 nas amostras rotuladas.")

        if self.verbose:
            logger.info("  Self-Training: rotulados=%s, não-rotulados=%s", len(X_labeled), len(X_unlabeled))

        self.classifier = self._new_classifier()
        self.classifier.fit(X_labeled, y_labeled)
        self.training_history = [{"iteration": 0, "labeled_count": int(len(X_labeled)), "newly_labeled": 0}]

        for iteration in range(1, self.max_iterations + 1):
            if len(X_unlabeled) == 0:
                break

            y_proba = self.classifier.predict_proba(X_unlabeled)
            confidence = np.max(y_proba, axis=1)
            confident_mask = confidence >= self.confidence_threshold

            if not confident_mask.any():
                if self.verbose:
                    logger.info("  Iteração %s: nenhuma amostra acima do threshold %.2f", iteration, self.confidence_threshold)
                break

            X_confident = X_unlabeled[confident_mask]
            y_confident = self.classifier.predict(X_confident).astype(int)

            X_labeled = np.vstack([X_labeled, X_confident])
            y_labeled = np.concatenate([y_labeled, y_confident])
            X_unlabeled = X_unlabeled[~confident_mask]

            self.classifier = self._new_classifier()
            self.classifier.fit(X_labeled, y_labeled)

            self.training_history.append({
                "iteration": iteration,
                "labeled_count": int(len(X_labeled)),
                "newly_labeled": int(len(X_confident)),
                "remaining_unlabeled": int(len(X_unlabeled)),
                "mean_confidence": float(np.mean(confidence[confident_mask])),
            })

            if self.verbose:
                logger.info(
                    "  Iteração %s: pseudo-rotuladas=%s, restantes=%s",
                    iteration,
                    len(X_confident),
                    len(X_unlabeled),
                )

        return self

    def predict_proba(self, X):
        return self.classifier.predict_proba(X)


def get_classifiers(classifier_suite="catboost", random_seed=42):
    if CatBoostClassifier is None:
        raise ImportError(
            "O pacote catboost e necessario para executar test_class.py. "
            "Instale-o com: python -m pip install catboost"
        )
    classifiers = {
        "CatBoost": CatBoostClassifier(
            iterations=100,
            verbose=0,
            random_seed=random_seed,
            allow_writing_files=False,
        )
    }
    if classifier_suite == "transfer":
        classifiers.update({
            "SVM-RBF": make_pipeline(
                StandardScaler(),
                SVC(
                    C=1.0,
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=random_seed,
                ),
            ),
            "KNN": make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=7, weights="distance"),
            ),
            "GaussianNB": GaussianNB(),
        })
    return classifiers


def validate_real_split_isolation(df_train, df_validation, df_test):
    feature_columns = [
        column for column in df_train.columns if column != LABEL_COLUMN
    ]
    split_frames = {
        "treino": df_train,
        "validação": df_validation,
        "teste": df_test,
    }
    hashes = {
        name: set(
            pd.util.hash_pandas_object(
                frame.loc[:, feature_columns], index=False
            ).to_numpy()
        )
        for name, frame in split_frames.items()
    }
    for left, right in (
        ("treino", "validação"),
        ("treino", "teste"),
        ("validação", "teste"),
    ):
        overlap = hashes[left] & hashes[right]
        if overlap:
            raise ValueError(
                f"Vazamento de dados: {len(overlap)} registros idênticos "
                f"entre {left} e {right}."
            )


def load_real_datasets(label_pct):
    train_path = DATA_DIR / f"{DATASET_FILE_PREFIX}_train_{label_pct}.csv"
    required_paths = [train_path, VALIDATION_PATH, TEST_PATH]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    df_train = pd.read_csv(train_path)
    df_validation = pd.read_csv(VALIDATION_PATH)
    df_test = pd.read_csv(TEST_PATH)

    for path, df in (
        (train_path, df_train),
        (VALIDATION_PATH, df_validation),
        (TEST_PATH, df_test),
    ):
        if LABEL_COLUMN not in df.columns:
            raise ValueError(
                f"Coluna alvo '{LABEL_COLUMN}' não encontrada em {path}"
            )

    validate_real_split_isolation(df_train, df_validation, df_test)
    logger.info("Dados reais carregados: %s", train_path.name)
    return df_train, df_validation, df_test


def load_ckd_datasets(label_pct, synthetic_dir):
    train_path = DATA_DIR / f"{DATASET_FILE_PREFIX}_train_{label_pct}.csv"
    synth_path = synthetic_dir / f"synthetic_data_{label_pct}.csv"

    required_paths = [train_path, synth_path, VALIDATION_PATH, TEST_PATH]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    df_train = pd.read_csv(train_path)
    df_synth = pd.read_csv(synth_path)
    df_validation = pd.read_csv(VALIDATION_PATH)
    df_test = pd.read_csv(TEST_PATH)

    for path, df in [
        (train_path, df_train),
        (synth_path, df_synth),
        (VALIDATION_PATH, df_validation),
        (TEST_PATH, df_test),
    ]:
        if LABEL_COLUMN not in df.columns:
            raise ValueError(f"Coluna alvo '{LABEL_COLUMN}' não encontrada em {path}")

    validate_real_split_isolation(df_train, df_validation, df_test)
    logger.info("Dados pareados: %s ↔ %s", train_path.name, synth_path.name)
    return df_train, df_validation, df_test, df_synth


def prepare_data(df_train, df_validation, df_test, df_synth, label_col):
    frames = {
        "treino": df_train,
        "validação": df_validation,
        "teste": df_test,
        "sintético": df_synth,
    }
    expected_columns = list(df_train.columns)
    if label_col not in expected_columns:
        raise ValueError(f"Coluna alvo '{label_col}' ausente no treino.")
    if len(expected_columns) != len(set(expected_columns)):
        raise ValueError("O treino contém nomes de colunas duplicados.")

    expected_set = set(expected_columns)
    aligned = {}
    for name, frame in frames.items():
        if len(frame.columns) != len(set(frame.columns)):
            raise ValueError(f"O dataset {name} contém colunas duplicadas.")
        missing = expected_set - set(frame.columns)
        unexpected = set(frame.columns) - expected_set
        if missing or unexpected:
            raise ValueError(
                f"Schema incompatível em {name}: "
                f"ausentes={sorted(missing)}, extras={sorted(unexpected)}"
            )
        aligned[name] = frame.loc[:, expected_columns].copy()

    df_train = aligned["treino"]
    df_validation = aligned["validação"]
    df_test = aligned["teste"]
    df_synth = aligned["sintético"]

    allowed_targets = {
        "treino": {-1, 0, 1},
        "validação": {0, 1},
        "teste": {0, 1},
        "sintético": {0, 1},
    }
    for name, frame in aligned.items():
        observed = set(pd.to_numeric(frame[label_col], errors="raise").unique())
        invalid = observed - allowed_targets[name]
        if invalid:
            raise ValueError(f"Rótulos inválidos em {name}: {sorted(invalid)}")
        if not {0, 1}.issubset(observed):
            raise ValueError(f"O dataset {name} precisa conter as classes 0 e 1.")

    y_train = df_train[label_col].astype(np.int32).reset_index(drop=True)
    y_validation = df_validation[label_col].astype(np.int32).reset_index(drop=True)
    y_test = df_test[label_col].astype(np.int32).reset_index(drop=True)
    y_synth = df_synth[label_col].astype(np.int32).reset_index(drop=True)

    feature_columns = [column for column in expected_columns if column != label_col]
    feature_frames = []
    for name, frame in (
        ("treino", df_train),
        ("validação", df_validation),
        ("teste", df_test),
        ("sintético", df_synth),
    ):
        numeric = frame[feature_columns].apply(pd.to_numeric, errors="raise")
        numeric = numeric.fillna(-999).astype(np.float32).reset_index(drop=True)
        if not np.isfinite(numeric.to_numpy()).all():
            raise ValueError(f"O dataset {name} contém valores infinitos.")
        feature_frames.append(numeric)
    X_train, X_validation, X_test, X_synth = feature_frames

    logger.info("Features: %s", X_train.shape[1])
    logger.info("Labels real: %s", y_train.value_counts().sort_index().to_dict())
    logger.info("Labels validação: %s", y_validation.value_counts().sort_index().to_dict())
    logger.info("Labels sintético: %s", y_synth.value_counts().sort_index().to_dict())
    logger.info("Labels teste: %s", y_test.value_counts().sort_index().to_dict())

    return (
        X_train, y_train, X_validation, y_validation,
        X_test, y_test, X_synth, y_synth,
    )


def split_labeled_unlabeled(X, y):
    labeled_mask = y.isin([0, 1])
    X_labeled = X.loc[labeled_mask].reset_index(drop=True)
    y_labeled = y.loc[labeled_mask].astype(int).reset_index(drop=True)
    X_unlabeled = X.loc[~labeled_mask].reset_index(drop=True)
    return X_labeled, y_labeled, X_unlabeled


def create_stratified_mixture(
    X_real, y_real, X_synth, y_synth, synth_pct, random_seed=42
):
    if synth_pct == 0:
        return X_real.copy(), y_real.copy()
    if not 0 <= synth_pct <= 100:
        raise ValueError("synth_pct deve estar entre 0 e 100.")

    n_synth_to_use = int(round(len(X_real) * (synth_pct / 100.0)))
    n_synth_to_use = max(1, min(n_synth_to_use, len(X_synth)))

    synth_targets = pd.Series(y_synth).reset_index(drop=True)
    if not set(synth_targets.unique()).issubset({0, 1}):
        raise ValueError("O conjunto sintético precisa ser totalmente rotulado.")
    real_targets = pd.Series(y_real)
    real_targets = real_targets.loc[real_targets.isin([0, 1])]
    if set(real_targets.unique()) != {0, 1}:
        raise ValueError("O conjunto real rotulado precisa conter as classes 0 e 1.")

    class_weights = (
        real_targets.value_counts().reindex([0, 1], fill_value=0).astype(float)
        / len(real_targets)
    )
    raw_quotas = class_weights.to_numpy() * n_synth_to_use
    quotas = np.floor(raw_quotas).astype(int)
    remainder = n_synth_to_use - int(quotas.sum())
    remainder_order = np.argsort(-(raw_quotas - quotas), kind="stable")
    for class_position in remainder_order[:remainder]:
        quotas[class_position] += 1

    rng = np.random.default_rng(random_seed + len(X_real))
    class_indices = {}
    for class_value in (0, 1):
        indices = np.flatnonzero(synth_targets.to_numpy() == class_value)
        class_indices[class_value] = rng.permutation(indices)

    selected_counts = np.minimum(
        quotas,
        np.asarray([len(class_indices[0]), len(class_indices[1])], dtype=int),
    )
    shortfall = n_synth_to_use - int(selected_counts.sum())
    if shortfall:
        spare = np.asarray(
            [
                len(class_indices[0]) - selected_counts[0],
                len(class_indices[1]) - selected_counts[1],
            ],
            dtype=int,
        )
        for class_position in np.argsort(-spare, kind="stable"):
            take = min(shortfall, int(spare[class_position]))
            selected_counts[class_position] += take
            shortfall -= take
            if shortfall == 0:
                break
    if shortfall:
        raise ValueError("Não há amostras sintéticas suficientes para a mistura.")

    synth_indices = np.concatenate(
        [
            class_indices[class_value][: selected_counts[class_value]]
            for class_value in (0, 1)
        ]
    )
    X_mixed = pd.concat([X_real.copy(), X_synth.iloc[synth_indices]], ignore_index=True)
    y_mixed = pd.concat([y_real.copy(), y_synth.iloc[synth_indices]], ignore_index=True)

    shuffle_rng = np.random.default_rng(random_seed + synth_pct + 10_000)
    shuffle_indices = shuffle_rng.permutation(len(X_mixed))
    return (
        X_mixed.iloc[shuffle_indices].reset_index(drop=True),
        y_mixed.iloc[shuffle_indices].reset_index(drop=True),
    )


def find_best_threshold(y_true, y_proba):
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.arange(0.1, 0.9, 0.01):
        preds = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return float(best_thresh)


def robust_validation_f1(y_true, probabilities):
    targets = np.asarray(y_true, dtype=np.int32)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    splitter = StratifiedShuffleSplit(
        n_splits=ROBUST_VALIDATION_REPEATS,
        test_size=ROBUST_VALIDATION_TEST_SIZE,
        random_state=42,
    )
    scores = []
    dummy_features = np.zeros((len(targets), 1), dtype=np.float32)
    for calibration_indices, scoring_indices in splitter.split(
        dummy_features, targets
    ):
        threshold = find_best_threshold(
            targets[calibration_indices],
            probabilities[calibration_indices],
        )
        predictions = (
            probabilities[scoring_indices] >= threshold
        ).astype(np.int32)
        scores.append(float(f1_score(
            targets[scoring_indices],
            predictions,
            zero_division=0,
        )))
    return {
        "mean": float(np.mean(scores)),
        "q25": float(np.quantile(scores, 0.25)),
        "std": float(np.std(scores)),
    }


def evaluate_classifier_with_self_training(
    clf,
    X_train,
    y_train,
    X_unlabeled,
    X_validation,
    y_validation,
    X_test,
    y_test,
    clf_name="",
    confidence_threshold=0.75,
    max_iterations=5,
):
    try:
        self_training_clf = SelfTrainingClassifier(
            base_classifier=clf,
            confidence_threshold=confidence_threshold,
            max_iterations=max_iterations,
            verbose=True,
        )
        self_training_clf.fit(X_train, y_train, X_unlabeled)

        class_one_index = np.flatnonzero(self_training_clf.classifier.classes_ == 1)
        if class_one_index.size != 1:
            raise ValueError("O classificador não aprendeu a classe positiva 1.")
        class_one_index = int(class_one_index[0])

        validation_proba = self_training_clf.predict_proba(X_validation)[:, class_one_index]
        threshold = find_best_threshold(y_validation, validation_proba)
        validation_pred = (validation_proba >= threshold).astype(int)
        robust_validation = robust_validation_f1(
            y_validation, validation_proba
        )

        test_proba = self_training_clf.predict_proba(X_test)[:, class_one_index]
        y_pred = (test_proba >= threshold).astype(int)

        fpr, tpr, _ = roc_curve(y_test, test_proba)
        return {
            "auc": roc_auc_score(y_test, test_proba),
            "validation_auc": roc_auc_score(
                y_validation, validation_proba
            ),
            "brier": brier_score_loss(y_test, test_proba),
            "validation_brier": brier_score_loss(
                y_validation, validation_proba
            ),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "validation_f1": f1_score(
                y_validation, validation_pred, zero_division=0
            ),
            "robust_validation_f1": robust_validation["q25"],
            "robust_validation_f1_mean": robust_validation["mean"],
            "robust_validation_f1_std": robust_validation["std"],
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "threshold": threshold,
            "fpr": fpr,
            "tpr": tpr,
            "self_training_history": self_training_clf.training_history,
            "epochs_trained": getattr(
                self_training_clf.classifier,
                "epochs_trained_",
                np.nan,
            ),
            "training_categorical_missing": getattr(
                self_training_clf.classifier,
                "training_categorical_missing_",
                np.nan,
            ),
            "validation_probabilities": np.asarray(
                validation_proba, dtype=np.float64
            ),
            "validation_targets": np.asarray(
                y_validation, dtype=np.int32
            ),
            "test_probabilities": np.asarray(
                test_proba, dtype=np.float64
            ),
            "test_targets": np.asarray(
                y_test, dtype=np.int32
            ),
        }
    except Exception as exc:
        logger.exception(
            "Erro ao avaliar %s com Self-Training: %s",
            clf_name,
            exc,
        )
        return None


def aggregate_metrics(metric_runs):
    if not metric_runs:
        raise ValueError("Nenhuma execução válida foi concluída.")

    metric_keys = (
        "auc",
        "validation_auc",
        "brier",
        "validation_brier",
        "f1",
        "validation_f1",
        "robust_validation_f1",
        "accuracy",
        "precision",
        "recall",
        "threshold",
    )
    aggregated = {"runs": len(metric_runs)}
    for key in metric_keys:
        if not all(key in run for run in metric_runs):
            continue
        values = np.asarray(
            [run[key] for run in metric_runs], dtype=float
        )
        aggregated[key] = float(np.mean(values))
        aggregated[f"{key}_std"] = (
            float(np.std(values, ddof=1))
            if len(values) > 1
            else np.nan
        )
    return aggregated


def build_result_row(
    clf_name, scenario, real_pct, synth_pct, total_data, metrics, label_pct,
    base_seed,
):
    return {
        "Classificador": clf_name,
        "Cenário": scenario,
        "% Real": f"{real_pct}%",
        "% Sintético": f"{synth_pct}%",
        "Total Dados": int(total_data),
        "AUC": float(metrics["auc"]),
        "AUC DP": float(metrics["auc_std"]),
        "AUC Validação": float(metrics["validation_auc"]),
        "AUC Validação DP": float(
            metrics["validation_auc_std"]
        ),
        "Brier": float(metrics["brier"]),
        "Brier DP": float(metrics["brier_std"]),
        "Brier Validação": float(
            metrics["validation_brier"]
        ),
        "Brier Validação DP": float(
            metrics["validation_brier_std"]
        ),
        "F1": float(metrics["f1"]),
        "F1 DP": float(metrics["f1_std"]),
        "F1 Validação": float(metrics["validation_f1"]),
        "F1 Validação DP": float(metrics["validation_f1_std"]),
        "F1 Validação Robusta": float(metrics["robust_validation_f1"]),
        "F1 Validação Robusta DP": float(metrics["robust_validation_f1_std"]),
        "Acurácia": float(metrics["accuracy"]),
        "Acurácia DP": float(metrics["accuracy_std"]),
        "Precisão": float(metrics["precision"]),
        "Precisão DP": float(metrics["precision_std"]),
        "Recall": float(metrics["recall"]),
        "Recall DP": float(metrics["recall_std"]),
        "Threshold": float(metrics["threshold"]),
        "Threshold DP": float(metrics["threshold_std"]),
        "Execuções": int(metrics["runs"]),
        "Seed Inicial": int(base_seed),
        "Protocolo": EVALUATION_PROTOCOL,
        "% Rótulos": int(label_pct),
    }

def run_single_experiment(
    df_train,
    df_validation,
    df_test,
    df_synth,
    output_dir,
    label_pct,
    source_name,
    classifier_suite="catboost",
    repetitions=1,
    base_seed=42,
    synthetic_increments=None,
    include_synthetic_only=True,
):
    os.makedirs(output_dir, exist_ok=True)
    (
        X_real,
        y_real,
        X_validation,
        y_validation,
        X_test,
        y_test,
        X_synth,
        y_synth,
    ) = prepare_data(
        df_train,
        df_validation,
        df_test,
        df_synth,
        LABEL_COLUMN,
    )

    classifier_names = get_classifiers(
        classifier_suite, random_seed=base_seed
    ).keys()
    rows = []
    run_rows = []
    prediction_rows = []

    for clf_name in classifier_names:
        logger.info(
            "Classificador: %s | execuções=%s",
            clf_name,
            repetitions,
        )

        def evaluate_repetitions(
            training_data_factory,
            context,
            scenario,
            real_pct,
            synth_pct,
        ):
            metric_runs = []
            total_data = None
            for repetition in range(repetitions):
                run_seed = base_seed + repetition
                X_mixed, y_mixed = training_data_factory(
                    run_seed
                )
                (
                    X_labeled,
                    y_labeled,
                    X_unlabeled,
                ) = split_labeled_unlabeled(
                    X_mixed, y_mixed
                )
                logger.info(
                    "  %s | execução %s/%s | rotulados=%s | "
                    "não-rotulados=%s",
                    context,
                    repetition + 1,
                    repetitions,
                    len(X_labeled),
                    len(X_unlabeled),
                )
                metrics = evaluate_classifier_with_self_training(
                    get_classifiers(
                        classifier_suite,
                        random_seed=run_seed,
                    )[clf_name],
                    X_labeled,
                    y_labeled,
                    X_unlabeled,
                    X_validation,
                    y_validation,
                    X_test,
                    y_test,
                    clf_name=(
                        f"{clf_name}-{source_name}-{label_pct}-"
                        f"{context}-run{repetition + 1}"
                    ),
                )
                if metrics is not None:
                    metric_runs.append(metrics)
                    run_rows.append({
                        "Classificador": clf_name,
                        "Método": source_name,
                        "Cenário": scenario,
                        "% Real": int(real_pct),
                        "% Sintético": int(synth_pct),
                        "% Rótulos": int(label_pct),
                        "Repetição": repetition + 1,
                        "Seed": int(run_seed),
                        "Total Dados": int(len(X_mixed)),
                        "AUC": float(metrics["auc"]),
                        "AUC Validação": float(
                            metrics["validation_auc"]
                        ),
                        "Brier": float(metrics["brier"]),
                        "Brier Validação": float(
                            metrics["validation_brier"]
                        ),
                        "F1": float(metrics["f1"]),
                        "F1 Validação": float(
                            metrics["validation_f1"]
                        ),
                        "F1 Validação Robusta": float(
                            metrics[
                                "robust_validation_f1"
                            ]
                        ),
                        "Acurácia": float(
                            metrics["accuracy"]
                        ),
                        "Precisão": float(
                            metrics["precision"]
                        ),
                        "Recall": float(metrics["recall"]),
                        "Threshold": float(
                            metrics["threshold"]
                        ),
                        "Épocas": metrics["epochs_trained"],
                        "Categorias Ausentes Treino": (
                            metrics[
                                "training_categorical_missing"
                            ]
                        ),
                        "Protocolo": EVALUATION_PROTOCOL,
                    })

                    for split_name in (
                        "validation",
                        "test",
                    ):
                        probabilities = metrics[
                            f"{split_name}_probabilities"
                        ]
                        targets = metrics[
                            f"{split_name}_targets"
                        ]
                        predictions = (
                            probabilities
                            >= metrics["threshold"]
                        ).astype(np.int32)
                        for row_index, (
                            target,
                            probability,
                            prediction,
                        ) in enumerate(zip(
                            targets,
                            probabilities,
                            predictions,
                        )):
                            prediction_rows.append({
                                "Classificador": clf_name,
                                "Método": source_name,
                                "Cenário": scenario,
                                "% Real": int(real_pct),
                                "% Sintético": int(
                                    synth_pct
                                ),
                                "% Rótulos": int(label_pct),
                                "Repetição": repetition + 1,
                                "Seed": int(run_seed),
                                "Split": (
                                    "validação"
                                    if split_name
                                    == "validation"
                                    else "teste"
                                ),
                                "Índice": int(row_index),
                                "Alvo": int(target),
                                "Probabilidade": float(
                                    probability
                                ),
                                "Predição": int(prediction),
                                "Threshold": float(
                                    metrics["threshold"]
                                ),
                                "Protocolo": (
                                    EVALUATION_PROTOCOL
                                ),
                            })
                total_data = len(X_mixed)

            if len(metric_runs) != repetitions:
                raise RuntimeError(
                    f"{context}: {len(metric_runs)}/"
                    f"{repetitions} execuções concluídas."
                )
            return aggregate_metrics(metric_runs), total_data

        increments = (
            SYNTHETIC_INCREMENTS
            if synthetic_increments is None
            else tuple(synthetic_increments)
        )
        for synth_pct in increments:
            scenario = (
                f"{label_pct}% Real (Baseline)"
                if synth_pct == 0
                else (
                    f"{label_pct}% Real + "
                    f"{synth_pct}% Sintético"
                )
            )
            metrics, total_data = evaluate_repetitions(
                lambda run_seed, pct=synth_pct: (
                    create_stratified_mixture(
                        X_real,
                        y_real,
                        X_synth,
                        y_synth,
                        pct,
                        random_seed=run_seed,
                    )
                ),
                f"{source_name}-{label_pct}-{synth_pct}",
                scenario,
                label_pct,
                synth_pct,
            )
            rows.append(build_result_row(
                clf_name,
                scenario,
                label_pct,
                synth_pct,
                total_data,
                metrics,
                label_pct,
                base_seed,
            ))

        if include_synthetic_only:
            synthetic_scenario = "0% Real + 100% Sintético"
            metrics, total_data = evaluate_repetitions(
                lambda run_seed: (
                    X_synth.copy(), y_synth.copy()
                ),
                f"{source_name}-{label_pct}-synth-only",
                synthetic_scenario,
                0,
                100,
            )
            rows.append(build_result_row(
                clf_name,
                synthetic_scenario,
                0,
                100,
                total_data,
                metrics,
                label_pct,
                base_seed,
            ))

    result_df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    output_path = Path(output_dir)
    csv_path = output_path / f"resultados_{label_pct}.csv"
    write_csv_atomic(result_df, csv_path)

    runs_path = (
        output_path
        / f"resultados_execucoes_{label_pct}.csv"
    )
    predictions_path = (
        output_path / f"predicoes_{label_pct}.csv"
    )
    write_csv_atomic(pd.DataFrame(run_rows), runs_path)
    write_csv_atomic(
        pd.DataFrame(prediction_rows), predictions_path
    )
    logger.info("Resultado salvo: %s", csv_path)
    logger.info("Execuções individuais salvas: %s", runs_path)
    logger.info("Predições individuais salvas: %s", predictions_path)
    return result_df


def select_final_rows(df, classifier_name="CatBoost"):
    required_columns = {
        "Classificador", "Cenário", "% Sintético", "F1 Validação",
        "AUC Validação",
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            "Resultados incompatíveis com o protocolo atual; colunas ausentes: "
            f"{sorted(missing)}. Reexecute o test_class.py."
        )

    df = df.loc[df["Classificador"] == classifier_name].copy()
    if df.empty:
        raise ValueError(f"Classificador ausente nos resultados: {classifier_name}")
    scenarios = df["Cenário"].astype(str)
    real = df[scenarios.str.contains("Baseline", case=False, na=False)]
    synthetic = df[scenarios.eq("0% Real + 100% Sintético")]
    synth_percentages = pd.to_numeric(
        df["% Sintético"].astype(str).str.rstrip("%"), errors="raise"
    )
    semi = df[
        scenarios.str.match(r"^[1-9][0-9]*% Real \+", na=False)
        & synth_percentages.between(10, 100)
    ].copy()
    semi["_synth_pct"] = synth_percentages.loc[semi.index].astype(int)

    if len(real) != 1:
        raise ValueError(f"Esperada uma linha Real/Baseline; encontradas {len(real)}.")
    if len(synthetic) != 1:
        raise ValueError(
            f"Esperada uma linha 100% sintética; encontradas {len(synthetic)}."
        )
    if semi.empty:
        raise ValueError("Resultados semi-sintéticos ausentes.")

    for metric in ("F1 Validação", "AUC Validação"):
        semi[metric] = pd.to_numeric(semi[metric], errors="raise")
        if semi[metric].isna().any():
            raise ValueError(f"A métrica de seleção {metric} contém NaN.")

    ranked = semi.sort_values(
        ["F1 Validação", "AUC Validação", "_synth_pct"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    selected_semi = ranked.iloc[0].drop(labels="_synth_pct")
    return {
        "Real": real.iloc[0],
        "Sintético": synthetic.iloc[0],
        "Semi-Sintético": selected_semi,
    }


def write_csv_atomic(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def rebuild_method_summary(output_dir, current_results):
    protocol = str(current_results["Protocolo"].iloc[0])
    repetitions = int(current_results["Execuções"].iloc[0])
    seed = int(current_results["Seed Inicial"].iloc[0])
    compatible = []
    for percentage in LABEL_PERCENTAGES:
        result_path = Path(output_dir) / f"resultados_{percentage}.csv"
        if not result_path.exists():
            continue
        candidate = pd.read_csv(result_path)
        required = {"Protocolo", "Execuções", "Seed Inicial", "% Rótulos"}
        if not required.issubset(candidate.columns):
            continue
        if (
            set(candidate["Protocolo"].astype(str)) != {protocol}
            or set(candidate["Execuções"].astype(int)) != {repetitions}
            or set(candidate["Seed Inicial"].astype(int)) != {seed}
        ):
            continue
        compatible.append(candidate)

    if not compatible:
        raise RuntimeError("Nenhum resultado compatível para construir o resumo.")
    summary = pd.concat(compatible, ignore_index=True)
    summary["_real_pct"] = pd.to_numeric(
        summary["% Real"].astype(str).str.rstrip("%"), errors="raise"
    )
    summary["_synth_pct"] = pd.to_numeric(
        summary["% Sintético"].astype(str).str.rstrip("%"), errors="raise"
    )
    summary = summary.sort_values(
        ["% Rótulos", "Classificador", "_real_pct", "_synth_pct"],
        ascending=[True, True, False, True],
        kind="mergesort",
    ).drop(columns=["_real_pct", "_synth_pct"])
    summary_path = Path(output_dir) / "resultados_resumo.csv"
    write_csv_atomic(summary, summary_path)
    logger.info(
        "Resumo compatível salvo: %s (%s/%s percentuais)",
        summary_path,
        summary["% Rótulos"].nunique(),
        len(LABEL_PERCENTAGES),
    )
    return summary


def update_full_comparison(comparison_name, expected_methods, reference_detailed):
    comparison_dir = OUTPUT_BASE_DIR / "comparisons"
    protocol = str(reference_detailed["Protocolo"].iloc[0])
    repetitions = int(reference_detailed["Execuções"].iloc[0])
    seed = int(reference_detailed["Seed Inicial"].iloc[0])
    expected_display_names = {
        SOURCE_VARIANTS[method]["display_name"] for method in expected_methods
    }

    compatible = []
    for percentage in sorted(LABEL_PERCENTAGES):
        detailed_path = (
            comparison_dir
            / f"comparacao_{comparison_name}_{percentage}_detalhada.csv"
        )
        if not detailed_path.exists():
            continue
        candidate = pd.read_csv(detailed_path)
        required = {
            "% Rótulos", "Método", "Protocolo", "Execuções", "Seed Inicial"
        }
        if not required.issubset(candidate.columns):
            continue
        if (
            set(candidate["Protocolo"].astype(str)) != {protocol}
            or set(candidate["Execuções"].astype(int)) != {repetitions}
            or set(candidate["Seed Inicial"].astype(int)) != {seed}
            or set(candidate["Método"].astype(str)) != expected_display_names
        ):
            continue
        compatible.append(candidate)

    if not compatible:
        return None, None

    detailed_all = pd.concat(compatible, ignore_index=True)
    detailed_all = detailed_all.sort_values(
        ["% Rótulos", "Dataset", "Método"], kind="mergesort"
    ).reset_index(drop=True)
    values = [
        "F1", "F1 DP", "AUC", "AUC DP",
        "F1 Validação", "F1 Validação DP",
        "AUC Validação", "AUC Validação DP",
    ]
    wide_all = detailed_all.pivot(
        index=["% Rótulos", "Dataset"],
        columns="Método",
        values=values,
    )
    wide_all.columns = [
        f"{method} {metric}"
        for metric, method in wide_all.columns.to_flat_index()
    ]
    wide_all = wide_all.reset_index().sort_values(
        ["% Rótulos", "Dataset"], kind="mergesort"
    )
    ordered_metric_columns = [
        f"{SOURCE_VARIANTS[method]['display_name']} {metric}"
        for method in expected_methods
        for metric in values
    ]
    wide_all = wide_all.reindex(
        columns=["% Rótulos", "Dataset", *ordered_metric_columns]
    )

    detailed_all_path = (
        comparison_dir / f"comparacao_{comparison_name}_todos_detalhada.csv"
    )
    wide_all_path = comparison_dir / f"comparacao_{comparison_name}_todos.csv"
    write_csv_atomic(detailed_all, detailed_all_path)
    write_csv_atomic(wide_all, wide_all_path)
    logger.info(
        "Comparação acumulada atualizada: %s (%s/%s percentuais compatíveis)",
        wide_all_path,
        detailed_all["% Rótulos"].nunique(),
        len(LABEL_PERCENTAGES),
    )
    return detailed_all, wide_all


def validate_comparison_consistency(detailed):
    signatures = detailed[
        ["Classificador", "Execuções", "Seed Inicial", "Protocolo"]
    ].drop_duplicates()
    if len(signatures) != 1:
        raise ValueError(
            "A comparação mistura classificador, repetições, semente ou protocolo."
        )

    real_rows = detailed.loc[detailed["Dataset"] == "Real"]
    for metric in (
        "F1", "F1 DP", "AUC", "AUC DP",
        "F1 Validação", "F1 Validação DP",
        "AUC Validação", "AUC Validação DP",
    ):
        values = real_rows[metric].to_numpy(dtype=float)
        if not np.allclose(values, values[0], equal_nan=True, atol=1e-12):
            raise ValueError(
                f"Baseline real inconsistente entre métodos na métrica {metric}."
            )


def paired_mean_statistics(values, seed=42):
    differences = np.asarray(values, dtype=np.float64)
    differences = differences[np.isfinite(differences)]
    if not len(differences):
        raise ValueError("Nenhuma diferença pareada válida.")

    rng = np.random.default_rng(seed)
    bootstrap_indices = rng.integers(
        0,
        len(differences),
        size=(20_000, len(differences)),
    )
    bootstrap_means = differences[
        bootstrap_indices
    ].mean(axis=1)
    ci_low, ci_high = np.quantile(
        bootstrap_means, [0.025, 0.975]
    )

    observed = abs(float(differences.mean()))
    if len(differences) <= 16:
        combinations = 1 << len(differences)
        extreme = 0
        for mask in range(combinations):
            signs = np.asarray([
                1.0 if mask & (1 << index) else -1.0
                for index in range(len(differences))
            ])
            permuted = abs(float(np.mean(
                differences * signs
            )))
            extreme += permuted >= observed - 1e-15
        p_value = extreme / combinations
        permutation_count = combinations
    else:
        permutation_count = 100_000
        signs = rng.choice(
            (-1.0, 1.0),
            size=(permutation_count, len(differences)),
        )
        permuted = np.abs(
            (signs * differences).mean(axis=1)
        )
        p_value = (
            float(np.sum(permuted >= observed - 1e-15))
            + 1.0
        ) / (permutation_count + 1.0)

    return {
        "n_pairs": int(len(differences)),
        "mean_difference": float(differences.mean()),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "permutation_p_value": float(p_value),
        "permutations": int(permutation_count),
    }


def build_paired_comparison(
    selected_by_method,
    comparison_methods,
    label_pct,
    classifier_name,
    comparison_name,
):
    comparison_rows = []
    for method_index, method in enumerate(comparison_methods):
        runs_path = (
            Path(SOURCE_VARIANTS[method]["output_dir"])
            / f"resultados_execucoes_{label_pct}.csv"
        )
        if not runs_path.exists():
            logger.warning(
                "Comparação pareada não criada; ausente: %s",
                runs_path,
            )
            return None

        runs = pd.read_csv(runs_path)
        required = {
            "Classificador",
            "Cenário",
            "Seed",
            "F1",
            "AUC",
            "Brier",
            "Protocolo",
        }
        if not required.issubset(runs.columns):
            logger.warning(
                "Comparação pareada não criada; colunas ausentes em %s",
                runs_path,
            )
            return None
        runs = runs.loc[
            runs["Classificador"] == classifier_name
        ].copy()

        selected = selected_by_method[method]
        baseline_scenario = str(
            selected["Real"]["Cenário"]
        )
        baseline = runs.loc[
            runs["Cenário"].astype(str)
            == baseline_scenario
        ]

        for dataset in ("Semi-Sintético", "Sintético"):
            candidate_scenario = str(
                selected[dataset]["Cenário"]
            )
            candidate = runs.loc[
                runs["Cenário"].astype(str)
                == candidate_scenario
            ]
            paired = baseline.merge(
                candidate,
                on=["Seed"],
                suffixes=("_baseline", "_candidate"),
                validate="one_to_one",
            )
            if len(paired) != len(baseline):
                raise ValueError(
                    f"Pares incompletos para {method}, "
                    f"{dataset}: {len(paired)}/{len(baseline)}."
                )

            for metric_index, metric in enumerate(
                ("F1", "AUC", "Brier")
            ):
                differences = (
                    paired[f"{metric}_candidate"]
                    - paired[f"{metric}_baseline"]
                )
                statistics = paired_mean_statistics(
                    differences,
                    seed=(
                        42
                        + int(label_pct) * 100
                        + method_index * 10
                        + metric_index
                    ),
                )
                comparison_rows.append({
                    "% Rótulos": int(label_pct),
                    "Método": SOURCE_VARIANTS[
                        method
                    ]["display_name"],
                    "Classificador": classifier_name,
                    "Dataset": dataset,
                    "Cenário baseline": baseline_scenario,
                    "Cenário candidato": candidate_scenario,
                    "Métrica": metric,
                    "Direção favorável": (
                        "maior"
                        if metric in {"F1", "AUC"}
                        else "menor"
                    ),
                    "Pares": statistics["n_pairs"],
                    "Diferença média": statistics[
                        "mean_difference"
                    ],
                    "IC95% inferior": statistics[
                        "ci95_low"
                    ],
                    "IC95% superior": statistics[
                        "ci95_high"
                    ],
                    "p permutação pareada": statistics[
                        "permutation_p_value"
                    ],
                    "Permutações": statistics[
                        "permutations"
                    ],
                    "Seleção": (
                        "F1 de validação; desempate por "
                        "AUC de validação"
                    ),
                    "Protocolo": str(
                        paired["Protocolo_baseline"].iloc[0]
                    ),
                })

    result = pd.DataFrame(comparison_rows)
    comparison_dir = OUTPUT_BASE_DIR / "comparisons"
    output_path = (
        comparison_dir
        / f"comparacao_{comparison_name}_{label_pct}_pareada.csv"
    )
    write_csv_atomic(result, output_path)
    logger.info("Comparação pareada salva: %s", output_path)
    return result


def build_ssl_comparison(
    method_results: dict,
    label_pct: int,
    classifier_name="CatBoost",
    comparison_methods=None,
    comparison_name="ssl",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparison_methods = tuple(
        comparison_methods or SSL_COMPARISON_METHODS
    )
    selected_by_method = {
        method: select_final_rows(
            method_results[method][label_pct],
            classifier_name=classifier_name,
        )
        for method in comparison_methods
    }

    reference_method = comparison_methods[0]
    reference_real = selected_by_method[reference_method]["Real"]
    baseline_metrics = (
        "F1", "F1 DP", "AUC", "AUC DP",
        "Brier", "Brier DP",
        "F1 Validação", "F1 Validação DP",
        "AUC Validação", "AUC Validação DP",
        "Brier Validação", "Brier Validação DP",
    )
    for method in comparison_methods[1:]:
        candidate_real = selected_by_method[method]["Real"]
        for metric in baseline_metrics:
            reference_value = float(reference_real[metric])
            candidate_value = float(candidate_real[metric])
            if not np.isclose(
                candidate_value,
                reference_value,
                rtol=0.0,
                atol=1e-3,
                equal_nan=True,
            ):
                raise ValueError(
                    "Baseline real materialmente inconsistente entre "
                    f"{reference_method} e {method} na métrica {metric}: "
                    f"{reference_value} versus {candidate_value}."
                )

    rows = []
    for method in comparison_methods:
        selected = selected_by_method[method]
        for dataset in ("Real", "Semi-Sintético", "Sintético"):
            if dataset == "Real" and method != reference_method:
                continue
            row = (
                reference_real
                if dataset == "Real"
                else selected[dataset]
            )
            rows.append({
                "% Rótulos": int(label_pct),
                "Método": SOURCE_VARIANTS[method]["display_name"],
                "Classificador": classifier_name,
                "Dataset": dataset,
                "Cenário selecionado": row["Cenário"],
                "F1": round(float(row["F1"]), 4),
                "F1 DP": round(float(row["F1 DP"]), 4),
                "AUC": round(float(row["AUC"]), 4),
                "AUC DP": round(float(row["AUC DP"]), 4),
                "Brier": round(float(row["Brier"]), 4),
                "Brier DP": round(
                    float(row["Brier DP"]), 4
                ),
                "Brier Validação": round(
                    float(row["Brier Validação"]), 4
                ),
                "Brier Validação DP": round(
                    float(row["Brier Validação DP"]), 4
                ),
                "F1 Validação": round(float(row["F1 Validação"]), 4),
                "F1 Validação DP": round(float(row["F1 Validação DP"]), 4),
                "AUC Validação": round(float(row["AUC Validação"]), 4),
                "AUC Validação DP": round(
                    float(row["AUC Validação DP"]), 4
                ),
                "F1 Validação Robusta": round(
                    float(row["F1 Validação Robusta"]), 4
                ),
                "F1 Validação Robusta DP": round(
                    float(row["F1 Validação Robusta DP"]), 4
                ),
                "Threshold": round(float(row["Threshold"]), 3),
                "Threshold DP": round(float(row["Threshold DP"]), 3),
                "Execuções": int(row["Execuções"]),
                "Seed Inicial": int(row["Seed Inicial"]),
                "Protocolo": str(row["Protocolo"]),
            })

    detailed = pd.DataFrame(rows)
    validate_comparison_consistency(detailed)
    method_order = [
        SOURCE_VARIANTS[method]["display_name"]
        for method in comparison_methods
    ]
    detailed["Método"] = pd.Categorical(
        detailed["Método"], categories=method_order, ordered=True
    )
    detailed["Dataset"] = pd.Categorical(
        detailed["Dataset"],
        categories=["Real", "Semi-Sintético", "Sintético"],
        ordered=True,
    )
    detailed = detailed.sort_values(["Dataset", "Método"]).reset_index(drop=True)

    wide = detailed.pivot(
        index=["% Rótulos", "Dataset"],
        columns="Método",
        values=[
            "F1", "F1 DP", "AUC", "AUC DP",
            "F1 Validação", "F1 Validação DP",
            "AUC Validação", "AUC Validação DP",
        ],
    )
    wide.columns = [
        f"{method} {metric}" for metric, method in wide.columns.to_flat_index()
    ]
    wide = wide.reset_index()
    ordered_metric_columns = [
        f"{SOURCE_VARIANTS[method]['display_name']} {metric}"
        for method in comparison_methods
        for metric in (
            "F1", "F1 DP", "AUC", "AUC DP",
            "F1 Validação", "F1 Validação DP",
            "AUC Validação", "AUC Validação DP",
        )
    ]
    wide = wide.reindex(
        columns=["% Rótulos", "Dataset", *ordered_metric_columns]
    )

    comparison_dir = OUTPUT_BASE_DIR / "comparisons"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    detailed_path = (
        comparison_dir / f"comparacao_{comparison_name}_{label_pct}_detalhada.csv"
    )
    wide_path = comparison_dir / f"comparacao_{comparison_name}_{label_pct}.csv"
    write_csv_atomic(detailed, detailed_path)
    write_csv_atomic(wide, wide_path)
    logger.info("Comparação detalhada salva: %s", detailed_path)
    logger.info("Comparação consolidada salva: %s", wide_path)
    build_paired_comparison(
        selected_by_method,
        comparison_methods,
        label_pct,
        classifier_name,
        comparison_name,
    )
    update_full_comparison(comparison_name, comparison_methods, detailed)

    display_columns = [
        "Método", "Dataset", "Cenário selecionado",
        "F1", "AUC", "F1 Validação", "AUC Validação", "Threshold",
    ]
    if int(detailed["Execuções"].max()) > 1:
        display_columns.insert(4, "F1 DP")
        display_columns.insert(6, "AUC DP")
    print("\n" + "=" * 132)
    print(
        f"COMPARAÇÃO {comparison_name.upper()} - {label_pct}% DE RÓTULOS "
        "(seleção por F1 e desempate por AUC, ambos de validação)"
    )
    print("=" * 132)
    print(detailed[display_columns].to_string(index=False))
    return detailed, wide


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Avalia métodos SSL com seleção semi-sintética exclusivamente "
            "pela validação e teste final intocado."
        )
    )
    parser.add_argument(
        "--method",
        choices=[*SOURCE_VARIANTS.keys(), "all"],
        default="c3_match",
        help="Por padrao avalia somente C3-Match; use all para recalcular todos.",
    )
    parser.add_argument(
        "--label-pct",
        type=int,
        choices=LABEL_PERCENTAGES,
        help="Evaluate only one labeled-data percentage.",
    )
    comparison_group = parser.add_mutually_exclusive_group()
    comparison_group.add_argument(
        "--compare-label-pct",
        "--compare",
        dest="compare_label_pct",
        type=int,
        choices=LABEL_PERCENTAGES,
        help=(
            "Executa somente Pseudo-Labeling, FixMatch, FlexMatch e C3-Match "
            "neste percentual e salva uma tabela comparativa."
        ),
    )
    comparison_group.add_argument(
        "--compare-all",
        action="store_true",
        help=(
            "Executa Pseudo-Labeling, FixMatch, FlexMatch e C3-Match "
            "em todos os percentuais usando o mesmo protocolo."
        ),
    )
    for percentage in LABEL_PERCENTAGES:
        comparison_group.add_argument(
            f"--{percentage}",
            dest="compare_label_pct",
            action="store_const",
            const=percentage,
            help=argparse.SUPPRESS,
        )
    parser.add_argument(
        "--basic",
        action="store_true",
        help=(
            "Executa somente Pseudo-Labeling, "
            "FixMatch e FlexMatch; sozinho, processa todos os percentuais."
        ),
    )
    parser.add_argument(
        "--classifier-suite",
        choices=["catboost", "transfer"],
        default="catboost",
        help=(
            "catboost executa a comparação principal; transfer também avalia "
            "SVM, KNN e GaussianNB como análise de generalização."
        ),
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Número de execuções independentes por cenário; use 10 para reportar média e desvio-padrão.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente inicial; cada repetição usa seed + índice da execução.",
    )
    parser.add_argument(
        "--synthetic-root",
        type=Path,
        default=None,
        help=(
            "Folder with <method>/synthetic_data_<pct>.csv, e.g. the "
            "--output-dir given to train_optuna.py "
            f"(default: {DATASET_CONFIG['synthetic_root']})."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=f"Folder for the results (default: {OUTPUT_BASE_DIR}).",
    )
    return parser.parse_args()


def main():
    global OUTPUT_BASE_DIR, SOURCE_VARIANTS
    args = parse_args()
    if args.synthetic_root is not None or args.output_root is not None:
        if args.output_root is not None:
            OUTPUT_BASE_DIR = args.output_root
        SOURCE_VARIANTS = build_source_variants(
            args.synthetic_root or DATASET_CONFIG["synthetic_root"],
            OUTPUT_BASE_DIR,
        )
    if args.repetitions < 1:
        raise ValueError("--repetitions deve ser maior ou igual a 1.")
    if args.repetitions == 1:
        logger.warning(
            "Uma única execução não permite estimar desvio-padrão; "
            "as colunas DP serão NaN. Para publicação, use --repetitions 10."
        )
    if (
        args.label_pct is not None
        and (args.compare_label_pct is not None or args.compare_all)
    ):
        raise ValueError(
            "Use somente --compare/--compare-all ou --label-pct."
        )
    if args.compare_all and args.basic:
        raise ValueError("Use --compare-all ou --basic, não ambos.")
    comparison_mode = (
        args.compare_label_pct is not None or args.compare_all or args.basic
    )
    comparison_methods = (
        BASIC_SSL_COMPARISON_METHODS
        if args.basic
        else SSL_COMPARISON_METHODS
    )
    label_percentages = (
        [args.compare_label_pct]
        if args.compare_label_pct is not None
        else [args.label_pct]
        if args.label_pct is not None
        else LABEL_PERCENTAGES
    )
    selected_methods = (
        list(comparison_methods)
        if comparison_mode
        else list(SOURCE_VARIANTS) if args.method == "all" else [args.method]
    )
    logger.info(
        "TESTE %s | metodos=%s | percentuais=%s | execuções=%s",
        DATASET_NAME,
        selected_methods,
        label_percentages,
        args.repetitions,
    )

    method_results = {}
    for source_name in selected_methods:
        source_cfg = SOURCE_VARIANTS[source_name]
        logger.info("Metodo: %s", source_cfg["display_name"])
        output_dir = source_cfg["output_dir"]
        if args.classifier_suite == "transfer":
            output_dir = output_dir / "transfer_suite"
        output_dir.mkdir(parents=True, exist_ok=True)
        method_results[source_name] = {}

        for label_pct in label_percentages:
            df_train, df_validation, df_test, df_synth = load_ckd_datasets(
                label_pct, source_cfg["synthetic_dir"]
            )
            method_results[source_name][label_pct] = run_single_experiment(
                df_train=df_train,
                df_validation=df_validation,
                df_test=df_test,
                df_synth=df_synth,
                output_dir=output_dir,
                label_pct=label_pct,
                source_name=source_name,
                classifier_suite=args.classifier_suite,
                repetitions=args.repetitions,
                base_seed=args.seed,
            )

        current_results = pd.concat(
            [method_results[source_name][pct] for pct in label_percentages],
            ignore_index=True,
        )
        rebuild_method_summary(output_dir, current_results)

    if comparison_mode and args.classifier_suite == "catboost":
        for comparison_pct in label_percentages:
            build_ssl_comparison(
                method_results,
                comparison_pct,
                comparison_methods=comparison_methods,
                comparison_name="ssl_basic" if args.basic else "ssl",
            )
    elif comparison_mode:
        logger.warning(
            "A tabela comparativa principal é restrita ao CatBoost; "
            "os resultados da suíte transfer foram salvos por método."
        )
    logger.info("Avaliacao concluida.")


if __name__ == "__main__":
    main()
