#!/usr/bin/env python3

import argparse
import gc
import json
import logging
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault(
    "TF_XLA_FLAGS",
    "--tf_xla_enable_xla_devices=false --tf_xla_auto_jit=0",
)

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from rich.live import Live
from rich.progress import (
    BarColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from tgan.model import TGANModel


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
logging.getLogger("tgan.model").setLevel(logging.WARNING)

LABEL_COLUMN = "CKD progression"
CONTINUOUS_COLUMNS = ["BMI", "Hb", "Alb", "Cr", "UPCR"]
LABEL_PERCENTAGES = list(range(100, 0, -10))
METHODS = ["pseudo_labeling", "fixmatch", "flexmatch", "c3_match"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrain one STTGAN using the saved Optuna winner."
    )
    parser.add_argument(
        "--label-pct", type=int, choices=LABEL_PERCENTAGES, required=True
    )
    parser.add_argument(
        "--method", choices=METHODS, default="pseudo_labeling"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epoch", type=int, default=80)
    parser.add_argument("--sample-size", type=int, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_best_parameters(method: str, label_pct: int) -> tuple[dict, dict, Path]:
    path = (
        PROJECT_ROOT
        / "output"
        / "results"
        / method
        / f"best_hyperparameters_{label_pct}.json"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Best Optuna parameters not found: {path}. Run train_optuna.py first."
        )

    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("method") != method or result.get("labeled_percentage") != label_pct:
        raise ValueError(f"Parameter file does not match {method} with {label_pct}% labels.")
    hyperparameters = result.get("hyperparameters")
    if not isinstance(hyperparameters, dict):
        raise ValueError(f"Missing hyperparameters in {path}")
    return result, hyperparameters, path


def create_epoch_progress(method: str, label_pct: int, max_epoch: int) -> tuple[Progress, int]:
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
        TextColumn("Epoch {task.completed:.0f}/{task.total:.0f}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )
    task_id = progress.add_task(f"{method_name} - {label_pct}%", total=max_epoch)
    return progress, task_id


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    result, best_hp, parameters_path = load_best_parameters(
        args.method, args.label_pct
    )
    train_path = PROJECT_ROOT / "data" / "ckd" / f"ckd_train_{args.label_pct}.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {train_path}")

    train_df = pd.read_csv(train_path)
    if LABEL_COLUMN not in train_df.columns:
        raise ValueError(f"Target column not found: {LABEL_COLUMN}")

    output_dir = PROJECT_ROOT / "output" / "results" / args.method / "test"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_config = {
        "continuous_columns": CONTINUOUS_COLUMNS,
        "label_column": LABEL_COLUMN,
        "output": str(output_dir),
        "max_epoch": args.max_epoch,
        "steps_per_epoch": None,
        "save_checkpoints": False,
        "save_diagnostics": False,
        "log_interval": 10,
        "optimizer": "Adam",
        "gen_steps": 1,
        "semi_supervised_method": args.method,
        "c3_fixed_step_budget": args.method == "c3_match",
        "pseudo_label_confidence": best_hp.get("pseudo_label_confidence", 0.85),
        "pseudo_label_interval": best_hp.get("pseudo_label_interval", 5),
        "pseudo_label_start_epoch": best_hp.get("pseudo_label_start_epoch", 5),
        "fixmatch_weak_strength": best_hp.get("fixmatch_weak_strength", 0.5),
        "fixmatch_strong_strength": best_hp.get("fixmatch_strong_strength", 1.0),
        "flexmatch_base_threshold": best_hp.get("flexmatch_base_threshold", 0.95),
        "flexmatch_warmup_epochs": best_hp.get("flexmatch_warmup_epochs", 5),
        "flexmatch_min_threshold_scale": best_hp.get("flexmatch_min_threshold_scale", 0.5),
        "flexmatch_ema_momentum": best_hp.get("flexmatch_ema_momentum", 0.99),
        "flexmatch_unsup_weight": best_hp.get("flexmatch_unsup_weight", 1.0),
        "c3_ema_momentum": best_hp.get("c3_ema_momentum", 0.995),
        "c3_teacher_blend": best_hp.get("c3_teacher_blend", 0.5),
        "c3_unsup_weight": best_hp.get("c3_unsup_weight", 1.0),
        "c3_confidence_center": best_hp.get("c3_confidence_center", 0.8),
        "c3_confidence_temperature": best_hp.get("c3_confidence_temperature", 0.08),
        "c3_disagreement_temperature": best_hp.get("c3_disagreement_temperature", 0.15),
        "c3_temporal_momentum": best_hp.get("c3_temporal_momentum", 0.9),
        "c3_auc_weight": best_hp.get("c3_auc_weight", 0.25),
        "c3_f1_weight": best_hp.get("c3_f1_weight", 0.25),
        "c3_mmd_weight": best_hp.get("c3_mmd_weight", 1.0),
        "c3_generator_utility_weight": best_hp.get("c3_generator_utility_weight", 0.5),
        **best_hp,
    }

    progress, task_id = create_epoch_progress(
        args.method, args.label_pct, args.max_epoch
    )

    def update_epoch(epoch: int, total_epochs: int) -> None:
        progress.update(task_id, completed=epoch, total=total_epochs)

    model_config["epoch_callback"] = update_epoch
    serializable_config = {
        key: value for key, value in model_config.items() if key != "epoch_callback"
    }

    logger.info(
        "Retraining %s with %s%% labels using Optuna trial %s.",
        args.method,
        args.label_pct,
        result.get("best_trial_id"),
    )
    model = None
    try:
        with Live(progress, refresh_per_second=8, transient=False):
            model = TGANModel(**model_config)
            model.fit(train_df)
        sample_size = args.sample_size or len(train_df)
        synthetic_data = model.sample(sample_size)

        synthetic_path = output_dir / f"synthetic_data_{args.label_pct}.csv"
        synthetic_data.to_csv(synthetic_path, index=False)

        metadata = {
            "method": args.method,
            "labeled_percentage": args.label_pct,
            "seed": args.seed,
            "source_best_hyperparameters": str(parameters_path),
            "source_best_trial_id": result.get("best_trial_id"),
            "synthetic_data": str(synthetic_path),
            "hyperparameters": serializable_config,
        }
        metadata_path = output_dir / f"training_config_{args.label_pct}.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        logger.info("Synthetic CSV saved: %s", synthetic_path)
        logger.info("Training configuration saved: %s", metadata_path)
    finally:
        model = None
        keras.backend.clear_session()
        gc.collect()


if __name__ == "__main__":
    main()
