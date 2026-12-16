#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import f1_score, roc_auc_score


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calcula SHAP e importancia por permutacao com CatBoost."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/ckd"),
    )
    parser.add_argument("--prefix", default="ckd")
    parser.add_argument("--target", default="CKD progression")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/feature_importance/ckd"),
    )
    return parser.parse_args()


def find_best_threshold(y_true, probabilities):
    thresholds = np.arange(0.10, 0.90, 0.01)
    scores = [
        f1_score(y_true, probabilities >= threshold, zero_division=0)
        for threshold in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def load_split(path, target, expected_columns=None):
    if not path.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
    frame = pd.read_csv(path)
    if target not in frame.columns:
        raise ValueError(f"Coluna alvo '{target}' ausente em {path}")
    if expected_columns is not None and list(frame.columns) != expected_columns:
        raise ValueError(f"Schema incompatível em {path}")
    if frame.isna().any().any():
        raise ValueError(f"Existem valores ausentes em {path}")
    return frame


def main():
    args = parse_args()
    if args.iterations < 1 or args.repeats < 1:
        raise ValueError("--iterations e --repeats devem ser positivos.")

    train_path = args.data_dir / f"{args.prefix}_train_100.csv"
    validation_path = args.data_dir / f"{args.prefix}_validation.csv"
    test_path = args.data_dir / f"{args.prefix}_test.csv"

    train = load_split(train_path, args.target)
    validation = load_split(
        validation_path,
        args.target,
        expected_columns=list(train.columns),
    )
    test = load_split(
        test_path,
        args.target,
        expected_columns=list(train.columns),
    )

    train = train.loc[train[args.target].isin([0, 1])].copy()
    feature_names = [column for column in train.columns if column != args.target]
    X_train = train[feature_names]
    y_train = train[args.target].astype(int)
    X_validation = validation[feature_names]
    y_validation = validation[args.target].astype(int)
    X_test = test[feature_names]
    y_test = test[args.target].astype(int)

    model = CatBoostClassifier(
        iterations=args.iterations,
        verbose=0,
        random_seed=args.seed,
        allow_writing_files=False,
    )
    model.fit(X_train, y_train)

    validation_probability = model.predict_proba(X_validation)[:, 1]
    threshold = find_best_threshold(y_validation, validation_probability)
    test_probability = model.predict_proba(X_test)[:, 1]
    baseline_auc = float(roc_auc_score(y_test, test_probability))
    baseline_f1 = float(
        f1_score(
            y_test,
            test_probability >= threshold,
            zero_division=0,
        )
    )

    native_importance = np.asarray(model.feature_importances_, dtype=float)
    shap_values = model.get_feature_importance(
        Pool(X_test, y_test),
        type="ShapValues",
    )[:, :-1]
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    shap_total = float(mean_abs_shap.sum())
    shap_percent = (
        mean_abs_shap / shap_total * 100.0
        if shap_total > 0
        else np.zeros_like(mean_abs_shap)
    )

    rng = np.random.default_rng(args.seed)
    rows = []
    for feature_index, feature_name in enumerate(feature_names):
        permuted_auc = []
        permuted_f1 = []
        for _ in range(args.repeats):
            permuted = X_test.copy()
            permuted[feature_name] = rng.permutation(
                permuted[feature_name].to_numpy()
            )
            probability = model.predict_proba(permuted)[:, 1]
            permuted_auc.append(roc_auc_score(y_test, probability))
            permuted_f1.append(
                f1_score(
                    y_test,
                    probability >= threshold,
                    zero_division=0,
                )
            )

        auc_drops = baseline_auc - np.asarray(permuted_auc)
        f1_drops = baseline_f1 - np.asarray(permuted_f1)
        rows.append({
            "feature": feature_name,
            "catboost_importance": float(native_importance[feature_index]),
            "mean_abs_shap": float(mean_abs_shap[feature_index]),
            "shap_percent": float(shap_percent[feature_index]),
            "permutation_auc_drop": float(np.mean(auc_drops)),
            "permutation_auc_drop_std": float(np.std(auc_drops)),
            "permutation_f1_drop": float(np.mean(f1_drops)),
            "permutation_f1_drop_std": float(np.std(f1_drops)),
        })

    importance = pd.DataFrame(rows).sort_values(
        ["permutation_auc_drop", "shap_percent"],
        ascending=False,
    ).reset_index(drop=True)
    importance.insert(0, "rank", np.arange(1, len(importance) + 1))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "feature_importance.csv"
    figure_path = args.output_dir / "feature_importance.png"
    importance.to_csv(csv_path, index=False)

    plot_data = importance.sort_values("permutation_auc_drop")
    figure, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].barh(
        plot_data["feature"],
        plot_data["permutation_auc_drop"],
        color="#2878B5",
    )
    axes[0].axvline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("Importancia por permutacao")
    axes[0].set_xlabel("Queda media de AUC")

    shap_plot = importance.sort_values("shap_percent")
    axes[1].barh(
        shap_plot["feature"],
        shap_plot["shap_percent"],
        color="#D95319",
    )
    axes[1].set_title("Importancia SHAP")
    axes[1].set_xlabel("SHAP medio absoluto (%)")
    figure.suptitle(
        f"CatBoost | AUC={baseline_auc:.4f} | F1={baseline_f1:.4f} "
        f"| threshold={threshold:.2f}"
    )
    figure.tight_layout()
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(
        f"Baseline: AUC={baseline_auc:.4f} | F1={baseline_f1:.4f} "
        f"| threshold={threshold:.2f}"
    )
    print("\nFeatures mais importantes:")
    print(
        importance[[
            "rank",
            "feature",
            "permutation_auc_drop",
            "permutation_f1_drop",
            "shap_percent",
        ]].to_string(index=False)
    )
    print(f"\nCSV salvo em: {csv_path}")
    print(f"Grafico salvo em: {figure_path}")


if __name__ == "__main__":
    main()
