#!/usr/bin/env python3

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

LABEL_COLUMN = "CKD progression"
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "ckd"
CKD_RESULTS_DIR = PROJECT_ROOT / "results" / "ckd"
OUTPUT_DIR = CKD_RESULTS_DIR / "output" / "pca_ckd"
ARTICLE_OUTPUT_DIR = OUTPUT_DIR / "article"
ARTICLE_PERCENTAGES = [20, 100]

SYNTHETIC_SOURCES = {
    "pseudo_labeling": {
        "label": "Pseudo-Labeling",
        "path": CKD_RESULTS_DIR / "output" / "results" / "pseudo_labeling",
    },
    "fixmatch": {
        "label": "FixMatch",
        "path": CKD_RESULTS_DIR / "output" / "results" / "fixmatch",
    },
    "flexmatch": {
        "label": "FlexMatch",
        "path": CKD_RESULTS_DIR / "output" / "results" / "flexmatch",
    },
}

LABEL_COLORS = {-1: "#8c8c8c", 0: "#1f77b4", 1: "#d62728"}
LABEL_NAMES = {-1: "Unlabeled", 0: "Class 0", 1: "Class 1"}


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Target column '{LABEL_COLUMN}' was not found in {path}")
    return df


def load_percent_datasets(percent: int) -> dict[str, pd.DataFrame]:
    real_path = DATA_DIR / "ckd_train_100.csv"
    logger.info("Loading real data: %s", real_path)
    datasets = {"real": load_csv(real_path)}
    for name, source in SYNTHETIC_SOURCES.items():
        path = source["path"] / f"synthetic_data_{percent}.csv"
        logger.info("Loading %s: %s", source["label"], path)
        datasets[name] = load_csv(path)
    return datasets


def prepare_pca(
    datasets: dict[str, pd.DataFrame],
) -> tuple[dict[str, np.ndarray], dict[str, pd.Series], np.ndarray]:
    real_df = datasets["real"]
    common_cols = [
        col
        for col in real_df.columns
        if col != LABEL_COLUMN and all(col in dataset.columns for dataset in datasets.values())
    ]
    if not common_cols:
        raise ValueError("There are no common columns available for PCA.")

    labels = {
        name: df[LABEL_COLUMN].astype(int).reset_index(drop=True)
        for name, df in datasets.items()
    }
    feature_frames = [df[common_cols].copy() for df in datasets.values()]
    combined = pd.concat(feature_frames, ignore_index=True)
    combined = pd.get_dummies(combined.fillna("missing"), dummy_na=False)
    scaled = StandardScaler().fit_transform(combined.astype(float))

    pca = PCA(n_components=2, random_state=42)
    transformed = pca.fit_transform(scaled)
    points: dict[str, np.ndarray] = {}
    start = 0
    for name, df in datasets.items():
        end = start + len(df)
        points[name] = transformed[start:end]
        start = end
    return points, labels, pca.explained_variance_ratio_


def get_axis_limits(points: dict[str, np.ndarray]) -> tuple[float, float, float, float]:
    all_points = np.vstack(list(points.values()))
    x_min, y_min = all_points.min(axis=0)
    x_max, y_max = all_points.max(axis=0)
    x_pad = max((x_max - x_min) * 0.08, 0.5)
    y_pad = max((y_max - y_min) * 0.08, 0.5)
    return x_min - x_pad, x_max + x_pad, y_min - y_pad, y_max + y_pad


def draw_labeled_pca(
    ax,
    points: np.ndarray,
    labels: pd.Series,
    variance_ratio: np.ndarray,
    title: str,
    axis_limits: tuple[float, float, float, float],
    show_ylabel: bool,
) -> None:
    for label_value in [-1, 0, 1]:
        mask = labels == label_value
        if not mask.any():
            continue
        ax.scatter(
            points[mask.to_numpy(), 0],
            points[mask.to_numpy(), 1],
            s=28 if label_value in [0, 1] else 20,
            c=LABEL_COLORS[label_value],
            alpha=0.66 if label_value in [0, 1] else 0.38,
            edgecolors="none",
            label=LABEL_NAMES[label_value],
        )

    other_mask = ~labels.isin([-1, 0, 1])
    if other_mask.any():
        ax.scatter(
            points[other_mask.to_numpy(), 0],
            points[other_mask.to_numpy(), 1],
            s=16,
            c="#444444",
            alpha=0.35,
            edgecolors="none",
            label="Other label",
        )

    x_min, x_max, y_min, y_max = axis_limits
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_title(title, fontsize=18, fontweight="bold", pad=10)
    ax.set_xlabel(
        f"PC1 ({variance_ratio[0] * 100:.1f}%)",
        fontsize=16,
        labelpad=7,
    )
    if show_ylabel:
        ax.set_ylabel(
            f"PC2 ({variance_ratio[1] * 100:.1f}%)",
            fontsize=16,
            labelpad=7,
        )
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.grid(True, alpha=0.25)


def save_article_figure(percent: int) -> Path:
    datasets = load_percent_datasets(percent)
    points, labels, variance_ratio = prepare_pca(datasets)
    axis_limits = get_axis_limits(points)
    panel_specs = [
        ("real", "(a) Real data\n100% labeled"),
        ("pseudo_labeling", f"(b) Synthetic\nPseudo-Labeling\n{percent}% labeled"),
        ("fixmatch", f"(c) Synthetic\nFixMatch\n{percent}% labeled"),
        ("flexmatch", f"(d) Synthetic\nFlexMatch\n{percent}% labeled"),
    ]
    fig, axes = plt.subplots(
        1,
        len(panel_specs),
        figsize=(15.5, 5.2),
        sharex=True,
        sharey=True,
    )
    for panel_index, (ax, (name, title)) in enumerate(zip(axes, panel_specs)):
        draw_labeled_pca(
            ax,
            points[name],
            labels[name],
            variance_ratio,
            title,
            axis_limits,
            show_ylabel=panel_index == 0,
        )

    handles_by_label = {}
    for ax in axes:
        handles, legend_labels = ax.get_legend_handles_labels()
        handles_by_label.update(dict(zip(legend_labels, handles)))
    legend_order = [label for label in ["Unlabeled", "Class 0", "Class 1"] if label in handles_by_label]
    fig.legend(
        [handles_by_label[label] for label in legend_order],
        legend_order,
        loc="lower center",
        ncol=len(legend_order),
        frameon=False,
        fontsize=15,
        markerscale=1.35,
    )
    fig.suptitle(
        f"CKD/STTGAN PCA: 100% real data vs. {percent}% labeled synthetic data",
        fontsize=20,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.11, 1, 0.90], w_pad=1.2)

    ARTICLE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = ARTICLE_OUTPUT_DIR / f"pca_article_{percent}.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info("PDF figure saved: %s", pdf_path)
    return pdf_path


def main() -> None:
    ARTICLE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for percent in ARTICLE_PERCENTAGES:
        save_article_figure(percent)
    logger.info("Completed. Main figures are available in: %s", ARTICLE_OUTPUT_DIR)


if __name__ == "__main__":
    main()
