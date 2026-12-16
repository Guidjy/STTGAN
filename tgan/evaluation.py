#!/usr/bin/env python

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def compare_statistics(real_data: pd.DataFrame,
                      generated_data: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 60)
    logger.info("STATISTICAL COMPARISON")
    logger.info("=" * 60)

    numeric_cols = generated_data.select_dtypes(include=[np.number]).columns

    comparison = []
    for col in numeric_cols:
        real_valid = real_data[col].dropna()
        real_valid = real_valid[np.isfinite(real_valid)]

        gen_valid = generated_data[col].dropna()
        gen_valid = gen_valid[np.isfinite(gen_valid)]

        if len(real_valid) == 0 or len(gen_valid) == 0:
            logger.warning(f"Skipping {col}: insufficient valid data")
            continue

        real_stats = {
            'Column': col,
            'Real_Mean': real_valid.mean(),
            'Real_Std': real_valid.std(),
            'Real_Min': real_valid.min(),
            'Real_Max': real_valid.max(),
        }

        gen_stats = {
            'Gen_Mean': gen_valid.mean(),
            'Gen_Std': gen_valid.std(),
            'Gen_Min': gen_valid.min(),
            'Gen_Max': gen_valid.max(),
        }

        bins = 30
        real_hist, bin_edges = np.histogram(real_valid, bins=bins, density=True)
        gen_hist, _ = np.histogram(gen_valid, bins=bin_edges, density=True)

        real_hist = np.maximum(real_hist, 1e-10)
        gen_hist = np.maximum(gen_hist, 1e-10)

        kl_div = np.sum(real_hist * (np.log(real_hist) - np.log(gen_hist)))

        stats = {**real_stats, **gen_stats, 'KL_Divergence': kl_div}
        comparison.append(stats)

    df_comparison = pd.DataFrame(comparison)

    logger.info("\nStatistic Comparison:\n")
    print(df_comparison.to_string(index=False))

    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY METRICS")
    logger.info("=" * 60)

    for col in numeric_cols:
        real_mean = real_data[col].mean()
        gen_mean = generated_data[col].mean()
        mean_diff = abs(real_mean - gen_mean) / (abs(real_mean) + 1e-10) * 100

        logger.info(f"\n{col}:")
        logger.info(f"  Real Mean: {real_mean:.4f} | Gen Mean: {gen_mean:.4f} | Diff: {mean_diff:.2f}%")
        logger.info(f"  Real Std:  {real_data[col].std():.4f} | Gen Std:  {generated_data[col].std():.4f}")

    return df_comparison


def plot_distributions(real_data: pd.DataFrame,
                      generated_data: pd.DataFrame,
                      output_path: str = 'comparison.png') -> None:
    logger.info(f"\nPlotting distributions to {output_path}...")

    numeric_cols = generated_data.select_dtypes(include=[np.number]).columns.tolist()
    if 'Anxiety' in numeric_cols:
        numeric_cols.remove('Anxiety')

    n_cols = min(len(numeric_cols), 5)
    fig, axes = plt.subplots(2, n_cols, figsize=(15, 8))
    axes = axes.flatten() if n_cols > 1 else [axes]

    for idx, col in enumerate(numeric_cols[:n_cols]):
        axes[idx].hist(real_data[col], bins=30, alpha=0.6, label='Real', density=True)
        axes[idx].hist(generated_data[col], bins=30, alpha=0.6, label='Generated', density=True)
        axes[idx].set_title(f'{col} Distribution')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Density')
        axes[idx].legend()
        axes[idx].grid(alpha=0.3)

    for idx in range(n_cols, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    logger.info(f"✓ Plot saved to {output_path}")
    plt.close()
