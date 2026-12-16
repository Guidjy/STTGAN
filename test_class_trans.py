from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import logging
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import test_class as base


logger = logging.getLogger(__name__)

OUTPUT_ROOT = (
    Path("output") / "classification_results_fttransformer" / base.DATASET_NAME
)
OPTUNA_OUTPUT_DIR = OUTPUT_ROOT / "optuna"
DEFAULT_LABEL_PERCENTAGES = tuple(range(10, 101, 10))
DEFAULT_OPTUNA_LABEL_PERCENTAGES = DEFAULT_LABEL_PERCENTAGES
CLASSIFIER_NAME = "FT-Transformer"


def create_optuna_progress(total, completed, enabled):
    console = Console(force_terminal=True, stderr=True)
    progress = Progress(
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        TextColumn("F1: {task.fields[trial_f1]}"),
        TextColumn("Melhor F1: {task.fields[best_f1]}"),
        console=console,
        disable=not enabled,
    )
    task_id = progress.add_task(
        "Optuna FT-Transformer",
        total=int(total),
        completed=int(completed),
        trial_f1="--",
        best_f1="--",
    )
    return progress, task_id


def make_optuna_progress_callback(progress, task_id):
    def callback(study, trial):
        valid_scores = [
            item.value
            for item in study.trials
            if (
                item.state.name == "COMPLETE"
                and item.value is not None
            )
        ]
        trial_f1 = (
            f"{trial.value:.4f}"
            if (
                trial.state.name == "COMPLETE"
                and trial.value is not None
            )
            else "podada"
        )
        best_f1 = (
            f"{max(valid_scores):.4f}"
            if valid_scores
            else "--"
        )
        completed = sum(
            item.state.name in {"COMPLETE", "PRUNED"}
            for item in study.trials
        )
        progress.update(
            task_id,
            completed=completed,
            trial_f1=trial_f1,
            best_f1=best_f1,
        )

    return callback


def create_label_progress(
    labeled_percentage,
    total_evaluations,
    enabled,
):
    console = Console(force_terminal=True, stderr=True)
    progress = Progress(
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        TextColumn("Método: {task.fields[method_name]}"),
        console=console,
        disable=not enabled,
    )
    task_id = progress.add_task(
        f"FT-Transformer - {labeled_percentage}%",
        total=int(total_evaluations),
        method_name="--",
    )
    return progress, task_id


CKD_CATEGORICAL_FEATURE_INDICES = tuple(
    base.DATASET_CONFIG["categorical_feature_indices"]
)
CKD_CATEGORICAL_LEVELS = tuple(
    tuple(levels) for levels in base.DATASET_CONFIG["categorical_levels"]
)

FT_TRANSFORMER_CONFIG = {
    "d_block": 64,
    "attention_n_heads": 4,
    "n_blocks": 2,
    "attention_dropout": 0.20,
    "ffn_d_hidden_multiplier": 4 / 3,
    "ffn_dropout": 0.10,
    "residual_dropout": 0.0,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "batch_size": 64,
    "epochs": 60,
    "use_class_weights": True,
    "categorical_feature_indices": CKD_CATEGORICAL_FEATURE_INDICES,
    "categorical_levels": CKD_CATEGORICAL_LEVELS,
    "device": "auto",
    "verbose": 0,
}


def import_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError(
            "A avaliação requer PyTorch. Ative o ambiente do projeto e "
            "instale uma versão de torch compatível com sua plataforma."
        ) from exc
    return torch, nn


def import_ft_transformer():
    try:
        from rtdl_revisiting_models import FTTransformer
    except ImportError as exc:
        raise ImportError(
            "A avaliação requer o FT-Transformer oficial. Execute: "
            "python -m pip install 'rtdl_revisiting_models==0.0.2'"
        ) from exc
    return FTTransformer


def dependency_versions():
    versions = {}
    for distribution in ("torch", "rtdl_revisiting_models"):
        try:
            versions[distribution] = importlib.metadata.version(
                distribution
            )
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def import_optuna():
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "A otimização requer Optuna. Ative o ambiente do projeto e "
            "execute: python -m pip install 'optuna>=4.0'"
        ) from exc
    return optuna


def release_transformer_resources():
    try:
        torch, _ = import_torch()
    except ImportError:
        gc.collect()
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


class FTTransformerCKDClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        d_block=64,
        attention_n_heads=4,
        n_blocks=2,
        attention_dropout=0.20,
        ffn_d_hidden_multiplier=4 / 3,
        ffn_dropout=0.10,
        residual_dropout=0.0,
        learning_rate=1e-3,
        weight_decay=1e-5,
        batch_size=64,
        epochs=60,
        use_class_weights=True,
        categorical_feature_indices=CKD_CATEGORICAL_FEATURE_INDICES,
        categorical_levels=CKD_CATEGORICAL_LEVELS,
        device="auto",
        random_state=42,
        verbose=0,
    ):
        self.d_block = d_block
        self.attention_n_heads = attention_n_heads
        self.n_blocks = n_blocks
        self.attention_dropout = attention_dropout
        self.ffn_d_hidden_multiplier = ffn_d_hidden_multiplier
        self.ffn_dropout = ffn_dropout
        self.residual_dropout = residual_dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.use_class_weights = use_class_weights
        self.categorical_feature_indices = categorical_feature_indices
        self.categorical_levels = categorical_levels
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    def _validate_hyperparameters(self):
        integer_parameters = {
            "d_block": self.d_block,
            "attention_n_heads": self.attention_n_heads,
            "n_blocks": self.n_blocks,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
        }
        for name, value in integer_parameters.items():
            if int(value) < 1:
                raise ValueError(f"{name} deve ser positivo.")
        if (
            int(self.d_block)
            % int(self.attention_n_heads)
            != 0
        ):
            raise ValueError(
                "d_block deve ser divisível por attention_n_heads."
            )
        for name, value in {
            "attention_dropout": self.attention_dropout,
            "ffn_dropout": self.ffn_dropout,
            "residual_dropout": self.residual_dropout,
        }.items():
            if not 0 <= float(value) < 1:
                raise ValueError(f"{name} deve estar em [0, 1).")
        if float(self.ffn_d_hidden_multiplier) <= 0:
            raise ValueError(
                "ffn_d_hidden_multiplier deve ser positivo."
            )
        if float(self.learning_rate) <= 0:
            raise ValueError("learning_rate deve ser positivo.")
        if float(self.weight_decay) < 0:
            raise ValueError(
                "weight_decay não pode ser negativo."
            )
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device deve ser auto, cpu ou cuda.")
        if (
            len(self.categorical_feature_indices)
            != len(self.categorical_levels)
        ):
            raise ValueError(
                "Cada coluna categórica precisa de níveis definidos."
            )

    def _resolve_device(self, torch):
        if self.device == "auto":
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        if (
            self.device == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "--device cuda foi solicitado, mas CUDA "
                "não está disponível."
            )
        return torch.device(self.device)

    def _configure_determinism(self, torch):
        random.seed(int(self.random_state))
        np.random.seed(int(self.random_state))
        torch.manual_seed(int(self.random_state))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(self.random_state))
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    def _fit_preprocessor(self, X):
        categorical = tuple(
            int(index)
            for index in self.categorical_feature_indices
        )
        if len(set(categorical)) != len(categorical):
            raise ValueError(
                "categorical_feature_indices contém duplicatas."
            )
        if any(
            index < 0 or index >= X.shape[1]
            for index in categorical
        ):
            raise ValueError(
                "categorical_feature_indices contém índice inválido."
            )

        self.categorical_indices_ = categorical
        categorical_set = set(categorical)
        self.numerical_indices_ = tuple(
            index
            for index in range(X.shape[1])
            if index not in categorical_set
        )
        self.category_maps_ = [
            {
                int(value): position + 1
                for position, value in enumerate(levels)
            }
            for levels in self.categorical_levels
        ]

        self._encode_categorical(X, context="treino")

        numerical = X[:, self.numerical_indices_].astype(
            np.float64, copy=True
        )
        numerical[numerical == -999] = np.nan
        with np.errstate(all="ignore"):
            medians = np.nanmedian(numerical, axis=0)
        medians = np.where(
            np.isfinite(medians), medians, 0.0
        )
        missing_rows, missing_columns = np.where(
            ~np.isfinite(numerical)
        )
        numerical[missing_rows, missing_columns] = medians[
            missing_columns
        ]
        means = numerical.mean(axis=0)
        scales = numerical.std(axis=0)
        self.numerical_medians_ = medians.astype(np.float32)
        self.numerical_means_ = means.astype(np.float32)
        self.numerical_scales_ = np.where(
            scales > 1e-8, scales, 1.0
        ).astype(np.float32)

    def _encode_categorical(self, X, context):
        categorical = np.zeros(
            (len(X), len(self.categorical_indices_)),
            dtype=np.int64,
        )
        audit = {}
        for output_index, (
            feature_index,
            category_map,
        ) in enumerate(zip(
            self.categorical_indices_,
            self.category_maps_,
        )):
            values = np.asarray(
                X[:, feature_index], dtype=np.float64
            )
            missing = values == -999
            fractional = (
                ~missing
                & (
                    np.abs(values - np.rint(values))
                    > 1e-6
                )
            )
            rounded = np.rint(values).astype(np.int64)
            invalid_level = (
                ~missing
                & ~np.isin(
                    rounded,
                    np.asarray(
                        list(category_map), dtype=np.int64
                    ),
                )
            )
            invalid = fractional | invalid_level
            if invalid.any():
                examples = np.unique(values[invalid])[:5].tolist()
                raise ValueError(
                    f"Coluna categórica {feature_index} possui "
                    f"{int(invalid.sum())} valor(es) inválido(s) "
                    f"em {context}: {examples}"
                )
            categorical[:, output_index] = np.fromiter(
                (
                    0
                    if is_missing
                    else category_map[int(value)]
                    for value, is_missing in zip(
                        rounded, missing
                    )
                ),
                dtype=np.int64,
                count=len(values),
            )
            audit[str(feature_index)] = {
                "missing": int(missing.sum()),
                "invalid": int(invalid.sum()),
            }
        self.last_categorical_audit_ = audit
        return categorical

    def _transform_features(self, X, context="inferência"):
        X = np.asarray(X, dtype=np.float32)
        if (
            X.ndim != 2
            or X.shape[1] != self.n_features_in_
        ):
            raise ValueError(
                "X possui número de atributos incompatível."
            )

        numerical = X[:, self.numerical_indices_].astype(
            np.float32, copy=True
        )
        numerical[numerical == -999] = np.nan
        missing_rows, missing_columns = np.where(
            ~np.isfinite(numerical)
        )
        numerical[missing_rows, missing_columns] = (
            self.numerical_medians_[missing_columns]
        )
        numerical = (
            numerical - self.numerical_means_
        ) / self.numerical_scales_
        categorical = self._encode_categorical(
            X, context=context
        )
        return numerical.astype(np.float32), categorical

    def _make_loader(
        self,
        torch,
        numerical,
        categorical,
        y=None,
        shuffle=False,
    ):
        tensors = [
            torch.from_numpy(numerical),
            torch.from_numpy(categorical),
        ]
        if y is not None:
            tensors.append(torch.from_numpy(
                np.asarray(y, dtype=np.float32)
            ))
        dataset = torch.utils.data.TensorDataset(*tensors)
        generator = torch.Generator().manual_seed(
            int(self.random_state)
        )
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=min(
                int(self.batch_size), max(1, len(dataset))
            ),
            shuffle=shuffle,
            generator=generator,
        )

    def fit(self, X, y):
        self._validate_hyperparameters()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32).reshape(-1)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError(
                "X e y possuem dimensões incompatíveis."
            )
        if set(np.unique(y)) != {0, 1}:
            raise ValueError(
                "O FT-Transformer requer as classes 0 e 1."
            )
        if not np.isfinite(X).all():
            raise ValueError("X contém valores não finitos.")

        torch, nn = import_torch()
        FTTransformer = import_ft_transformer()
        self._configure_determinism(torch)
        self.device_ = self._resolve_device(torch)
        self.n_features_in_ = int(X.shape[1])
        self._fit_preprocessor(X)
        numerical, categorical = self._transform_features(
            X, context="treino"
        )
        self.training_categorical_audit_ = dict(
            self.last_categorical_audit_
        )
        self.training_categorical_missing_ = sum(
            item["missing"]
            for item in self.training_categorical_audit_.values()
        )

        cardinalities = [
            len(category_map) + 1
            for category_map in self.category_maps_
        ]
        self.model_ = FTTransformer(
            n_cont_features=len(self.numerical_indices_),
            cat_cardinalities=cardinalities,
            d_out=1,
            n_blocks=int(self.n_blocks),
            d_block=int(self.d_block),
            attention_n_heads=int(
                self.attention_n_heads
            ),
            attention_dropout=float(
                self.attention_dropout
            ),
            ffn_d_hidden=None,
            ffn_d_hidden_multiplier=float(
                self.ffn_d_hidden_multiplier
            ),
            ffn_dropout=float(self.ffn_dropout),
            residual_dropout=float(
                self.residual_dropout
            ),
        ).to(self.device_)

        positives = int(np.sum(y == 1))
        negatives = int(np.sum(y == 0))
        positive_weight = (
            negatives / max(1, positives)
            if bool(self.use_class_weights)
            else 1.0
        )
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                positive_weight, device=self.device_
            )
        )
        optimizer = torch.optim.AdamW(
            self.model_.make_parameter_groups(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
        )
        train_loader = self._make_loader(
            torch,
            numerical,
            categorical,
            y,
            shuffle=True,
        )

        self.training_history_ = []
        for epoch in range(int(self.epochs)):
            self.model_.train()
            train_loss = 0.0
            for (
                batch_numerical,
                batch_categorical,
                batch_y,
            ) in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(
                    batch_numerical.to(self.device_),
                    batch_categorical.to(self.device_),
                ).squeeze(-1)
                loss = criterion(
                    logits, batch_y.to(self.device_)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model_.parameters(), 1.0
                )
                optimizer.step()
                train_loss += (
                    float(loss.detach().cpu())
                    * len(batch_y)
                )
            train_loss /= len(y)
            self.training_history_.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
            })
            if int(self.verbose) > 0:
                logger.info(
                    "FT-Transformer época=%s treino=%.5f",
                    epoch + 1,
                    train_loss,
                )

        self.epochs_trained_ = int(self.epochs)
        self.best_epoch_ = int(self.epochs)
        self.model_.eval()
        self.classes_ = np.asarray([0, 1], dtype=np.int32)
        return self

    def predict_proba(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError(
                "O FT-Transformer ainda não foi ajustado."
            )
        torch, _ = import_torch()
        numerical, categorical = self._transform_features(
            X, context="inferência"
        )
        loader = self._make_loader(
            torch, numerical, categorical
        )
        probabilities = []
        self.model_.eval()
        with torch.no_grad():
            for batch_numerical, batch_categorical in loader:
                logits = self.model_(
                    batch_numerical.to(self.device_),
                    batch_categorical.to(self.device_),
                ).squeeze(-1)
                probabilities.append(
                    torch.sigmoid(logits).cpu().numpy()
                )
        positive = np.concatenate(
            probabilities
        ).astype(np.float64)
        return np.column_stack([
            1.0 - positive,
            positive,
        ])

    def predict(self, X):
        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(np.int32)


def load_optuna_training_data(label_pct):
    path = base.DATA_DIR / (
        f"{base.DATASET_FILE_PREFIX}_train_{label_pct}.csv"
    )
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    frame = pd.read_csv(path)
    if base.LABEL_COLUMN not in frame.columns:
        raise ValueError(
            f"Coluna alvo '{base.LABEL_COLUMN}' não encontrada em {path}."
        )

    labeled = frame.loc[
        frame[base.LABEL_COLUMN].isin([0, 1])
    ].copy()
    if labeled.empty:
        raise ValueError(f"Nenhuma amostra rotulada em {path}.")

    y = labeled.pop(base.LABEL_COLUMN).astype(np.int32).to_numpy()
    X = (
        labeled.apply(pd.to_numeric, errors="raise")
        .fillna(-999)
        .astype(np.float32)
        .to_numpy()
    )
    if not np.isfinite(X).all():
        raise ValueError(f"O treino contém valores infinitos em {path}.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"As duas classes são necessárias em {path}.")

    logger.debug(
        "Optuna %s%%: amostras=%s, atributos=%s, classes=%s",
        label_pct,
        len(X),
        X.shape[1],
        dict(zip(*np.unique(y, return_counts=True))),
    )
    return X, y

def suggest_optuna_parameters(trial):
    return {
        "d_block": trial.suggest_categorical(
            "d_block", [32, 64, 96, 128]
        ),
        "attention_n_heads": trial.suggest_categorical(
            "attention_n_heads", [2, 4, 8]
        ),
        "n_blocks": trial.suggest_int("n_blocks", 1, 3),
        "attention_dropout": trial.suggest_float(
            "attention_dropout", 0.0, 0.30
        ),
        "ffn_d_hidden_multiplier": (
            trial.suggest_categorical(
                "ffn_d_hidden_multiplier",
                [1.0, 4 / 3, 2.0],
            )
        ),
        "ffn_dropout": trial.suggest_float(
            "ffn_dropout", 0.0, 0.30
        ),
        "residual_dropout": trial.suggest_categorical(
            "residual_dropout", [0.0, 0.05, 0.10]
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-4, 3e-3, log=True
        ),
        "weight_decay": trial.suggest_float(
            "weight_decay", 1e-6, 1e-3, log=True
        ),
        "batch_size": trial.suggest_categorical(
            "batch_size", [32, 64, 128]
        ),
        "epochs": trial.suggest_categorical(
            "epochs", [20, 40, 60, 80, 100]
        ),
        "use_class_weights": trial.suggest_categorical(
            "use_class_weights", [False, True]
        ),
    }


def evaluate_optuna_dataset(X, y, params, args, trial, label_pct):
    class_counts = np.bincount(y, minlength=2)
    folds = min(int(args.optuna_folds), int(class_counts.min()))
    if folds < 2:
        raise ValueError(
            f"{label_pct}% possui amostras insuficientes para 2 folds."
        )

    splitter = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=int(args.seed) + int(label_pct),
    )
    probabilities = np.zeros(len(y), dtype=np.float64)

    for fold_index, (train_indices, validation_indices) in enumerate(
        splitter.split(X, y)
    ):
        model_seed = (
            int(args.seed)
            + int(trial.number) * 10_000
            + int(label_pct) * 10
            + fold_index
        )
        classifier = None
        try:
            trial_config = {
                **FT_TRANSFORMER_CONFIG,
                **params,
                "random_state": model_seed,
            }
            classifier = FTTransformerCKDClassifier(**trial_config)
            classifier.fit(X[train_indices], y[train_indices])
            probabilities[validation_indices] = classifier.predict_proba(
                X[validation_indices]
            )[:, 1]
        finally:
            del classifier
            release_transformer_resources()

    threshold = base.find_best_threshold(y, probabilities)
    predictions = (probabilities >= threshold).astype(np.int32)
    return {
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "auc": float(roc_auc_score(y, probabilities)),
        "threshold": float(threshold),
        "folds": int(folds),
    }


def build_optuna_objective(datasets, args):
    optuna = import_optuna()

    def objective(trial):
        params = suggest_optuna_parameters(trial)
        metrics_by_percentage = {}

        for step, label_pct in enumerate(sorted(datasets)):
            X, y = datasets[label_pct]
            metrics = evaluate_optuna_dataset(
                X,
                y,
                params,
                args,
                trial,
                label_pct,
            )
            metrics_by_percentage[label_pct] = metrics
            partial_f1 = float(np.mean([
                item["f1"]
                for item in metrics_by_percentage.values()
            ]))
            trial.report(partial_f1, step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        mean_f1 = float(np.mean([
            item["f1"] for item in metrics_by_percentage.values()
        ]))
        mean_auc = float(np.mean([
            item["auc"] for item in metrics_by_percentage.values()
        ]))
        trial.set_user_attr("mean_auc", mean_auc)
        trial.set_user_attr(
            "metrics_by_label_pct",
            {
                str(label_pct): metrics
                for label_pct, metrics in metrics_by_percentage.items()
            },
        )
        logger.debug(
            "Optuna trial=%s | F1 OOF=%.4f | AUC OOF=%.4f | %s",
            trial.number,
            mean_f1,
            mean_auc,
            params,
        )
        return mean_f1

    return objective


def save_optuna_results(study, args, label_percentages):
    output_dir = Path(args.optuna_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best = study.best_trial
    payload = {
        "study_name": study.study_name,
        "classifier": CLASSIFIER_NAME,
        "objective": "mean_out_of_fold_f1",
        "best_trial": int(best.number),
        "best_mean_f1": float(best.value),
        "best_mean_auc": best.user_attrs.get("mean_auc"),
        "label_percentages": list(label_percentages),
        "folds": int(args.optuna_folds),
        "seed": int(args.seed),
        "dependency_versions": dependency_versions(),
        "categorical_schema": {
            str(index): list(levels)
            for index, levels in zip(
                CKD_CATEGORICAL_FEATURE_INDICES,
                CKD_CATEGORICAL_LEVELS,
            )
        },
        "best_params": dict(best.params),
        "fixed_params": {
            key: value
            for key, value in FT_TRANSFORMER_CONFIG.items()
            if key not in best.params
        },
        "metrics_by_label_pct": best.user_attrs.get(
            "metrics_by_label_pct", {}
        ),
    }

    best_path = output_dir / "best_fttransformer_params.json"
    best_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    trials_path = output_dir / "optuna_trials.csv"
    base.write_csv_atomic(study.trials_dataframe(), trials_path)
    logger.info("Melhores parâmetros Optuna salvos: %s", best_path)
    logger.info("Histórico dos trials salvo: %s", trials_path)
    return payload


def run_optuna_optimization(args, label_percentages):
    optuna = import_optuna()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    label_percentages = tuple(sorted(set(label_percentages)))
    datasets = {
        label_pct: load_optuna_training_data(label_pct)
        for label_pct in label_percentages
    }

    output_dir = Path(args.optuna_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    percentages_key = "_".join(map(str, label_percentages))
    study_name = args.optuna_study_name or (
        f"{base.DATASET_NAME}_fttransformer_v3_"
        f"p{percentages_key}_f{args.optuna_folds}"
    )
    storage = args.optuna_storage or (
        f"sqlite:///{(output_dir / 'study.db').resolve().as_posix()}"
    )
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=int(args.seed)),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=min(8, max(2, args.optuna_trials // 4)),
            n_warmup_steps=1,
        ),
        storage=storage,
        load_if_exists=True,
    )
    expected_attributes = {
        "classifier": CLASSIFIER_NAME,
        "label_percentages": list(label_percentages),
        "folds": int(args.optuna_folds),
        "seed": int(args.seed),
        "dependency_versions": dependency_versions(),
        "categorical_schema": {
            str(index): list(levels)
            for index, levels in zip(
                CKD_CATEGORICAL_FEATURE_INDICES,
                CKD_CATEGORICAL_LEVELS,
            )
        },
        "search_space_version": 3,
    }
    for name, expected_value in expected_attributes.items():
        existing_value = study.user_attrs.get(name)
        if existing_value is not None and existing_value != expected_value:
            raise ValueError(
                f"O estudo '{study.study_name}' foi criado com {name}="
                f"{existing_value!r}, mas a execução atual usa "
                f"{expected_value!r}. Use outro --optuna-study-name."
            )
        study.set_user_attr(name, expected_value)

    finished_states = {
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.PRUNED,
    }
    finished_trials = sum(
        item.state in finished_states for item in study.trials
    )
    remaining_trials = max(
        0,
        int(args.optuna_trials) - finished_trials,
    )
    if remaining_trials:
        logger.info(
            "Optuna: executando %s trial(s); alvo total=%s, existentes=%s.",
            remaining_trials,
            args.optuna_trials,
            finished_trials,
        )
        optuna_progress, optuna_task_id = (
            create_optuna_progress(
                args.optuna_trials,
                finished_trials,
                args.progress,
            )
        )
        optuna_live = (
            Live(
                optuna_progress,
                console=optuna_progress.console,
                refresh_per_second=8,
                transient=False,
            )
            if args.progress
            else nullcontext()
        )
        with optuna_live:
            study.optimize(
                build_optuna_objective(datasets, args),
                n_trials=remaining_trials,
                n_jobs=1,
                gc_after_trial=True,
                show_progress_bar=False,
                callbacks=[
                    make_optuna_progress_callback(
                        optuna_progress,
                        optuna_task_id,
                    )
                ],
            )
    else:
        logger.info(
            "Optuna: estudo já possui %s trial(s); reutilizando o melhor.",
            finished_trials,
        )

    complete_trials = [
        item
        for item in study.trials
        if item.state == optuna.trial.TrialState.COMPLETE
    ]
    if not complete_trials:
        raise RuntimeError("O estudo Optuna não concluiu nenhum trial válido.")

    payload = save_optuna_results(study, args, label_percentages)
    FT_TRANSFORMER_CONFIG.update(payload["best_params"])
    FTTransformerCKDClassifier(
        **FT_TRANSFORMER_CONFIG
    )._validate_hyperparameters()
    logger.info(
        "Configuração selecionada pelo Optuna: F1 OOF=%.4f | %s",
        payload["best_mean_f1"],
        payload["best_params"],
    )
    return payload


def fttransformer_config_signature():
    serialized = json.dumps(
        FT_TRANSFORMER_CONFIG,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:10]


def get_classifiers(classifier_suite="fttransformer", random_seed=42):
    del classifier_suite
    return {
        CLASSIFIER_NAME: FTTransformerCKDClassifier(
            **FT_TRANSFORMER_CONFIG,
            random_state=random_seed,
        )
    }


def build_source_variants(output_base_dir):
    return {
        method: {
            "display_name": config["display_name"],
            "synthetic_dir": config["synthetic_dir"],
            "output_dir": output_base_dir / method,
        }
        for method, config in base.SOURCE_VARIANTS.items()
    }

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Executa o mesmo pipeline do test_class.py usando "
            "FT-Transformer como classificador."
        )
    )
    parser.add_argument(
        "--method",
        choices=[*base.SOURCE_VARIANTS.keys(), "all"],
        default="c3_match",
        help=(
            "Por padrão avalia somente C3-Match; "
            "use all para recalcular todos."
        ),
    )
    parser.add_argument(
        "--label-pct",
        type=int,
        choices=base.LABEL_PERCENTAGES,
        help="Avalia somente um percentual de dados rotulados.",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help=(
            "Treina e avalia somente a baseline com dados reais, sem "
            "carregar ou exigir dados sintéticos. Sem --label-pct, usa 100%%."
        ),
    )
    comparison_group = parser.add_mutually_exclusive_group()
    comparison_group.add_argument(
        "--compare-label-pct",
        "--compare",
        dest="compare_label_pct",
        type=int,
        choices=base.LABEL_PERCENTAGES,
        help=(
            "Executa Pseudo-Labeling, FixMatch, FlexMatch e C3-Match "
            "neste percentual."
        ),
    )
    comparison_group.add_argument(
        "--compare-all",
        action="store_true",
        help=(
            "Executa Pseudo-Labeling, FixMatch, FlexMatch e C3-Match "
            "em todos os percentuais."
        ),
    )
    for percentage in base.LABEL_PERCENTAGES:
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
            "Executa somente Pseudo-Labeling, FixMatch e FlexMatch; "
            "sozinho, processa todos os percentuais."
        ),
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help=(
            "Número de execuções independentes por cenário; "
            "use 10 para reportar média e desvio-padrão."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente inicial; cada repetição usa seed + índice.",
    )

    model_group = parser.add_argument_group(
        "configuração do FT-Transformer oficial"
    )
    model_group.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    model_group.add_argument("--d-block", type=int, default=64)
    model_group.add_argument(
        "--attention-n-heads", type=int, default=4
    )
    model_group.add_argument("--n-blocks", type=int, default=2)
    model_group.add_argument(
        "--attention-dropout", type=float, default=0.20
    )
    model_group.add_argument(
        "--ffn-d-hidden-multiplier",
        type=float,
        default=4 / 3,
    )
    model_group.add_argument(
        "--ffn-dropout", type=float, default=0.10
    )
    model_group.add_argument(
        "--residual-dropout", type=float, default=0.0
    )
    model_group.add_argument(
        "--learning-rate", type=float, default=1e-3
    )
    model_group.add_argument(
        "--weight-decay", type=float, default=1e-5
    )
    model_group.add_argument(
        "--batch-size", type=int, default=64
    )
    model_group.add_argument(
        "--epochs",
        type=int,
        default=60,
        help=(
            "Épocas manuais quando --optuna-trials=0; com Optuna, "
            "o valor é selecionado somente no treino real."
        ),
    )
    model_group.add_argument(
        "--use-class-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    model_group.add_argument(
        "--verbose", type=int, choices=(0, 1), default=0
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Exibe progresso geral, tempo decorrido e ETA; "
            "use --no-progress para desativar."
        ),
    )

    optuna_group = parser.add_argument_group(
        "otimização de hiperparâmetros com Optuna"
    )
    optuna_group.add_argument(
        "--optuna-trials",
        type=int,
        default=20,
        help=(
            "Total de trials desejado no estudo (padrão: 20); "
            "use 0 para manter os parâmetros manuais."
        ),
    )
    optuna_group.add_argument(
        "--optuna-folds",
        type=int,
        default=3,
        help="Número máximo de folds estratificados no objetivo.",
    )
    optuna_group.add_argument(
        "--optuna-label-pcts",
        type=int,
        nargs="+",
        choices=base.LABEL_PERCENTAGES,
        help=(
            "Percentuais usados somente no objetivo do Optuna. "
            "Por padrão usa o percentual selecionado ou 20, 50 e 80 "
            "em uma execução completa."
        ),
    )
    optuna_group.add_argument(
        "--optuna-output-dir",
        type=Path,
        default=OPTUNA_OUTPUT_DIR,
        help="Diretório do estudo, parâmetros escolhidos e histórico.",
    )
    optuna_group.add_argument(
        "--optuna-study-name",
        help="Nome do estudo; o padrão identifica percentuais e folds.",
    )
    optuna_group.add_argument(
        "--optuna-storage",
        help=(
            "URL de storage do Optuna; o padrão usa study.db em "
            "--optuna-output-dir."
        ),
    )
    return parser.parse_args()


def configure_and_validate(args):
    if args.repetitions < 1:
        raise ValueError("--repetitions deve ser maior ou igual a 1.")
    if args.repetitions == 1:
        logger.warning(
            "Uma única execução não permite estimar desvio-padrão; "
            "para publicação, use --repetitions 10."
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
    if args.baseline_only and (
        args.compare_label_pct is not None
        or args.compare_all
        or args.basic
    ):
        raise ValueError("--baseline-only não pode ser combinado com comparações.")
    if args.optuna_trials < 0:
        raise ValueError("--optuna-trials não pode ser negativo.")
    if args.optuna_folds < 2:
        raise ValueError("--optuna-folds deve ser pelo menos 2.")
    if args.optuna_label_pcts is not None:
        args.optuna_label_pcts = sorted(
            set(args.optuna_label_pcts)
        )

    FT_TRANSFORMER_CONFIG.update({
        "d_block": args.d_block,
        "attention_n_heads": args.attention_n_heads,
        "n_blocks": args.n_blocks,
        "attention_dropout": args.attention_dropout,
        "ffn_d_hidden_multiplier": (
            args.ffn_d_hidden_multiplier
        ),
        "ffn_dropout": args.ffn_dropout,
        "residual_dropout": args.residual_dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "use_class_weights": args.use_class_weights,
        "device": args.device,
        "verbose": args.verbose,
    })
    FTTransformerCKDClassifier(
        **FT_TRANSFORMER_CONFIG
    )._validate_hyperparameters()


def main():
    args = parse_args()
    configure_and_validate(args)

    if args.baseline_only:
        comparison_mode = False
        comparison_methods = ()
        label_percentages = [args.label_pct or 100]
        selected_methods = ["real_baseline"]
    else:
        comparison_mode = (
            args.compare_label_pct is not None
            or args.compare_all
            or args.basic
        )
        comparison_methods = (
            base.BASIC_SSL_COMPARISON_METHODS
            if args.basic
            else base.SSL_COMPARISON_METHODS
        )
        label_percentages = (
            [args.compare_label_pct]
            if args.compare_label_pct is not None
            else [args.label_pct]
            if args.label_pct is not None
            else list(DEFAULT_LABEL_PERCENTAGES)
        )
        selected_methods = (
            list(comparison_methods)
            if comparison_mode
            else list(base.SOURCE_VARIANTS)
            if args.method == "all"
            else [args.method]
        )

    import_torch()
    import_ft_transformer()
    optimization_used = False
    if args.optuna_trials > 0:
        optimization_percentages = (
            args.optuna_label_pcts
            if args.optuna_label_pcts is not None
            else label_percentages
            if len(label_percentages) == 1
            else DEFAULT_OPTUNA_LABEL_PERCENTAGES
        )
        run_optuna_optimization(
            args, optimization_percentages
        )
        optimization_used = True

    output_base_dir = OUTPUT_ROOT
    if args.baseline_only:
        source_variants = {
            "real_baseline": {
                "display_name": "Baseline real",
                "synthetic_dir": None,
                "output_dir": output_base_dir / "baseline",
            }
        }
    else:
        source_variants = build_source_variants(output_base_dir)
    original_factory = base.get_classifiers
    original_evaluator = (
        base.evaluate_classifier_with_self_training
    )
    original_protocol = base.EVALUATION_PROTOCOL
    original_base_log_level = base.logger.level
    base.get_classifiers = get_classifiers
    tuning_mode = "optuna" if optimization_used else "manual"
    base.EVALUATION_PROTOCOL = (
        f"{original_protocol}_fttransformer_"
        f"{tuning_mode}_{fttransformer_config_signature()}"
    )

    scenarios_per_method = (
        1
        if args.baseline_only
        else len(base.SYNTHETIC_INCREMENTS) + 1
    )
    evaluations_per_label = (
        len(selected_methods)
        * scenarios_per_method
        * int(args.repetitions)
    )
    logger.info(
        "FT-Transformer | métodos=%s | percentuais=%s | "
        "repetições=%s | avaliações por percentual=%s",
        len(selected_methods),
        len(label_percentages),
        args.repetitions,
        evaluations_per_label,
    )

    progress_state = {
        "progress": None,
        "task_id": None,
    }

    def evaluate_with_progress(*call_args, **call_kwargs):
        try:
            return original_evaluator(
                *call_args, **call_kwargs
            )
        finally:
            if progress_state["progress"] is not None:
                progress_state["progress"].advance(
                    progress_state["task_id"]
                )

    base.evaluate_classifier_with_self_training = (
        evaluate_with_progress
    )
    base.logger.setLevel(logging.WARNING)

    method_results = {
        source_name: {}
        for source_name in selected_methods
    }
    try:
        for label_pct in label_percentages:
            label_progress, label_task_id = (
                create_label_progress(
                    label_pct,
                    evaluations_per_label,
                    args.progress,
                )
            )
            progress_state["progress"] = label_progress
            progress_state["task_id"] = label_task_id
            label_live = (
                Live(
                    label_progress,
                    console=label_progress.console,
                    refresh_per_second=8,
                    transient=False,
                )
                if args.progress
                else nullcontext()
            )
            with label_live:
                for source_name in selected_methods:
                    source_cfg = source_variants[source_name]
                    output_dir = source_cfg["output_dir"]
                    output_dir.mkdir(
                        parents=True, exist_ok=True
                    )
                    label_progress.update(
                        label_task_id,
                        method_name=source_cfg["display_name"],
                    )
                    if args.baseline_only:
                        real_datasets = base.load_real_datasets(label_pct)
                        labeled_train = real_datasets[0].loc[
                            real_datasets[0][base.LABEL_COLUMN].isin([0, 1])
                        ].copy()
                        datasets = (*real_datasets, labeled_train)
                    else:
                        datasets = base.load_ckd_datasets(
                            label_pct,
                            source_cfg["synthetic_dir"],
                        )
                    current_result = (
                        base.run_single_experiment(
                            df_train=datasets[0],
                            df_validation=datasets[1],
                            df_test=datasets[2],
                            df_synth=datasets[3],
                            output_dir=output_dir,
                            label_pct=label_pct,
                            source_name=source_name,
                            classifier_suite="fttransformer",
                            repetitions=args.repetitions,
                            base_seed=args.seed,
                            synthetic_increments=(
                                (0,) if args.baseline_only else None
                            ),
                            include_synthetic_only=not args.baseline_only,
                        )
                    )
                    method_results[source_name][
                        label_pct
                    ] = current_result
                    base.rebuild_method_summary(
                        output_dir, current_result
                    )

            progress_state["progress"] = None
            progress_state["task_id"] = None

        if comparison_mode:
            original_output_dir = base.OUTPUT_BASE_DIR
            original_variants = base.SOURCE_VARIANTS
            try:
                base.OUTPUT_BASE_DIR = output_base_dir
                base.SOURCE_VARIANTS = source_variants
                comparison_name = (
                    "fttransformer_ssl_basic"
                    if args.basic
                    else "fttransformer_ssl"
                )
                for label_pct in label_percentages:
                    base.build_ssl_comparison(
                        method_results,
                        label_pct,
                        classifier_name=CLASSIFIER_NAME,
                        comparison_methods=comparison_methods,
                        comparison_name=comparison_name,
                    )
            finally:
                base.OUTPUT_BASE_DIR = original_output_dir
                base.SOURCE_VARIANTS = original_variants
    finally:
        base.logger.setLevel(original_base_log_level)
        base.get_classifiers = original_factory
        base.evaluate_classifier_with_self_training = (
            original_evaluator
        )
        base.EVALUATION_PROTOCOL = original_protocol
        release_transformer_resources()

    logger.info("Avaliação com FT-Transformer concluída.")


if __name__ == "__main__":
    main()
