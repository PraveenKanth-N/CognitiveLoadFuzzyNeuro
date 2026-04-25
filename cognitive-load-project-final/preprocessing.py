"""
╔══════════════════════════════════════════════════════════╗
║  STEP 2 — PREPROCESSING & CONTEXT NORMALIZATION         ║
║  Context-Aware Cognitive Load Estimation                ║
║                                                          ║
║  Key Innovation: Baseline normalization to remove        ║
║  environmental effects (CALM 2024 approach)             ║
╚══════════════════════════════════════════════════════════╝
RUN: python preprocessing.py
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os

# ── FEATURE COLUMNS ─────────────────────────────────────
FEATURE_COLS = [
    'pupil_size_mm',
    'pupil_change_rate',
    'blink_rate_per_min',
    'gaze_fixation_ms',
    'gaze_stability_score',
    'task_error_rate',
    'hrv_rmssd_ms'
    # Note: ambient_light_lux used only for compensation, not as direct feature
]

LABEL_COL = 'label'
LABEL_NAMES = {0: 'LOW', 1: 'MEDIUM', 2: 'HIGH'}


def compensate_for_lighting(df):
    """
    Context Normalization: Adjusts pupil_size_mm for ambient lighting.
    
    Research basis:
    - CALM (2024) shows that lighting significantly biases pupil measurements
    - We compute a light-correction factor and apply it to raw pupil readings
    
    Formula: corrected = raw_pupil * (reference_lux / ambient_lux) ^ 0.25
    """
    REFERENCE_LUX = 300.0   # Standard office/lab lighting
    df = df.copy()
    correction_factor = (REFERENCE_LUX / df['ambient_light_lux'].clip(50, 800)) ** 0.25
    df['pupil_size_mm'] = df['pupil_size_mm'] * correction_factor
    df['pupil_size_mm'] = df['pupil_size_mm'].clip(1.5, 8.0)
    return df


def baseline_normalize(df, baseline_window=10):
    """
    Baseline Normalization:
    Computes per-subject (here: first N rows as relaxed reference).
    Each feature is normalized relative to a resting baseline.
    
    Why: Removes individual physiological differences.
    Research: Dehais (2019), Van der Wel (2020) both recommend baseline subtraction.
    """
    df = df.copy()
    baseline = df[FEATURE_COLS].head(baseline_window).mean()
    for col in FEATURE_COLS:
        b = baseline[col] if baseline[col] != 0 else 1e-6
        df[f'{col}_normalized'] = (df[col] - b) / (abs(b) + 1e-6)
    return df


def scale_features(df, normalized_cols):
    """
    MinMax Scaling to [0, 1] for fuzzy inference compatibility.
    """
    scaler = MinMaxScaler()
    df = df.copy()
    df[normalized_cols] = scaler.fit_transform(df[normalized_cols])
    return df, scaler


def extract_features(df):
    """
    Derives additional useful features from raw signals.
    """
    df = df.copy()
    # Pupil asymmetry proxy (deviation from mean)
    df['pupil_deviation'] = abs(df['pupil_size_mm'] - df['pupil_size_mm'].mean())
    
    # Cognitive index: composite from task errors + gaze instability
    df['cognitive_index'] = (
        0.4 * df['task_error_rate'] +
        0.4 * (1 - df['gaze_stability_score']) +
        0.2 * df['pupil_change_rate']
    )
    return df


def preprocess_pipeline(input_path="dataset/cognitive_load_data.csv",
                         output_path="dataset/preprocessed_data.csv"):
    """
    Full preprocessing pipeline:
    1. Load raw data
    2. Compensate for ambient lighting
    3. Baseline normalize signals
    4. Feature engineering
    5. MinMax scale to [0,1]
    6. Save
    """
    print("="*55)
    print("  PREPROCESSING PIPELINE")
    print("="*55)

    if not os.path.exists(input_path):
        print(f"  ERROR: {input_path} not found.")
        print("  Please run download_dataset.py first!\n")
        return None, None

    # Step 1: Load
    df = pd.read_csv(input_path)
    print(f"\n  Loaded: {len(df)} samples, {len(df.columns)} columns")

    # Step 2: Lighting compensation
    df = compensate_for_lighting(df)
    print("  Lighting compensation applied (CALM 2024 method)")

    # Step 3: Feature engineering
    df = extract_features(df)
    print("  Derived features added (pupil_deviation, cognitive_index)")

    # Step 4: Baseline normalization
    df = baseline_normalize(df)
    print("  Baseline normalization applied")

    # Step 5: Collect all numerical features for scaling
    norm_cols = [c for c in df.columns if c.endswith('_normalized')] + \
                ['pupil_deviation', 'cognitive_index'] + FEATURE_COLS

    # Step 6: Scale
    df_scaled, scaler = scale_features(df, norm_cols)
    print("  MinMax scaling applied [0, 1]")

    # Save
    os.makedirs("dataset", exist_ok=True)
    df_scaled.to_csv(output_path, index=False)
    print(f"\n  Preprocessed data saved → {output_path}")
    print(f"  Final shape: {df_scaled.shape}")
    print("="*55)

    return df_scaled, scaler


if __name__ == "__main__":
    df, scaler = preprocess_pipeline()
    if df is not None:
        print("\nPreview (preprocessed):")
        print(df[FEATURE_COLS + [LABEL_COL]].head(6).to_string(index=False))
        print("\nSTEP 2 DONE — run feature_extraction.py next\n")
