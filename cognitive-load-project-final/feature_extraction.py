"""
╔══════════════════════════════════════════════════════════╗
║  STEP 3 — FEATURE EXTRACTION & VISUALIZATION            ║
║  Context-Aware Cognitive Load Estimation                ║
║                                                          ║
║  Extracts, ranks, and visualizes features used          ║
║  by the fuzzy inference system                          ║
╚══════════════════════════════════════════════════════════╝
RUN: python feature_extraction.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
import os

LABEL_NAMES = ['Low Load', 'Medium Load', 'High Load']
COLORS      = ['#2ecc71', '#f39c12', '#e74c3c']
FEATURE_COLS = [
    'pupil_size_mm', 'pupil_change_rate', 'blink_rate_per_min',
    'gaze_fixation_ms', 'gaze_stability_score', 'task_error_rate', 'hrv_rmssd_ms'
]


def compute_feature_importance(df, feature_cols, label_col='label'):
    """
    Uses Random Forest to rank feature importance.
    Shows which signals matter most for cognitive load detection.
    """
    X = df[feature_cols].fillna(0)
    y = df[label_col]
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    return importances, rf


def plot_feature_distributions(df, feature_cols, label_col='label', save_dir='results'):
    """
    Plots distribution of each feature per cognitive load class.
    Visually shows how features differ across load levels.
    """
    os.makedirs(save_dir, exist_ok=True)
    n = len(feature_cols)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()
    fig.suptitle('Feature Distributions by Cognitive Load Level', fontsize=14, fontweight='bold')

    for i, col in enumerate(feature_cols):
        ax = axes[i]
        for label_idx, (lname, color) in enumerate(zip(LABEL_NAMES, COLORS)):
            vals = df[df[label_col] == label_idx][col].dropna()
            ax.hist(vals, bins=25, alpha=0.6, color=color, label=lname, density=True)
        ax.set_title(col.replace('_', ' ').title(), fontsize=9, fontweight='bold')
        ax.set_xlabel('Value')
        ax.set_ylabel('Density')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    # Hide unused subplot
    for j in range(len(feature_cols), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    path = os.path.join(save_dir, 'feature_distributions.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


def plot_feature_importance(importances, save_dir='results'):
    """
    Horizontal bar chart of feature importances from Random Forest.
    """
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(importances.index[::-1], importances.values[::-1],
                   color='#3498db', edgecolor='white', height=0.6)
    ax.set_title('Feature Importance for Cognitive Load Estimation\n(Random Forest baseline)',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Importance Score')
    ax.set_xlim(0, importances.max() * 1.2)
    for bar, val in zip(bars, importances.values[::-1]):
        ax.text(val + 0.003, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=9)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'feature_importance.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


def plot_correlation_matrix(df, feature_cols, save_dir='results'):
    """
    Heatmap of feature correlations.
    """
    os.makedirs(save_dir, exist_ok=True)
    corr = df[feature_cols + ['label']].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, cmap='RdYlGn', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels([c.replace('_', '\n') for c in corr.columns], fontsize=8)
    ax.set_yticklabels([c.replace('_', '\n') for c in corr.columns], fontsize=8)
    ax.set_title('Feature Correlation Matrix', fontsize=12, fontweight='bold')
    for i in range(len(corr)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center',
                    fontsize=7, color='black')
    plt.tight_layout()
    path = os.path.join(save_dir, 'correlation_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


def run_feature_extraction(data_path="dataset/preprocessed_data.csv"):
    print("="*55)
    print("  FEATURE EXTRACTION & ANALYSIS")
    print("="*55)

    if not os.path.exists(data_path):
        print(f"  ERROR: {data_path} not found.")
        print("  Run preprocessing.py first!\n")
        return

    df = pd.read_csv(data_path)
    available = [c for c in FEATURE_COLS if c in df.columns]

    print(f"\n  Features available: {available}")
    print(f"  Total samples    : {len(df)}\n")

    # Importance
    print("  Computing feature importance...")
    importances, _ = compute_feature_importance(df, available)
    print("\n  Feature Importance Ranking:")
    for feat, imp in importances.items():
        bar = '█' * int(imp * 60)
        print(f"    {feat:<28} {bar} {imp:.4f}")

    # Plots
    print("\n  Generating plots...")
    plot_feature_distributions(df, available)
    plot_feature_importance(importances)
    plot_correlation_matrix(df, available)

    print("\n  All charts saved to results/")
    print("="*55)
    print("\nSTEP 3 DONE — run fuzzy_model.py next\n")


if __name__ == "__main__":
    run_feature_extraction()
