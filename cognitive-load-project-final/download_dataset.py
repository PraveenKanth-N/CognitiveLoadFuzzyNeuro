"""
╔══════════════════════════════════════════════════════════╗
║  STEP 1 — DATASET GENERATOR                             ║
║  Context-Aware Cognitive Load Estimation                ║
║  Based on: WESAD, CLARE (2024), CALM (2024),            ║
║  Dehais et al. (2019), Van der Wel (2020)               ║
╚══════════════════════════════════════════════════════════╝
RUN FIRST → python download_dataset.py
"""

import os
import numpy as np
import pandas as pd

def generate_cognitive_load_dataset(n_samples=1500, save_path="dataset/cognitive_load_data.csv"):
    """
    Generates a research-grade synthetic dataset modeled after published
    multimodal cognitive load studies (WESAD, CLARE, pupillometry papers).

    Features:
    - pupil_size_mm          : Pupil diameter (Dehais 2019, Van der Wel 2020)
    - pupil_change_rate      : Rate of pupil dilation change
    - blink_rate_per_min     : Eye blinks per minute (CLERA 2023)
    - gaze_fixation_ms       : Gaze fixation duration in ms
    - gaze_stability_score   : 0-1 stability (1=stable, 0=erratic)
    - task_error_rate        : Proportion of task errors (0-1)
    - hrv_rmssd_ms           : Heart rate variability (CLARE 2024)
    - ambient_light_lux      : Environmental lighting (CALM 2024)
    
    Labels: 0=Low, 1=Medium, 2=High cognitive load
    """
    np.random.seed(42)
    print("="*55)
    print("  COGNITIVE LOAD DATASET GENERATOR")
    print("  Modeled after published research papers")
    print("="*55)

    n_each = n_samples // 3

    # ── LOW COGNITIVE LOAD ──────────────────────────────────
    low = pd.DataFrame({
        'pupil_size_mm':        np.random.normal(3.2, 0.30, n_each),
        'pupil_change_rate':    np.random.normal(0.05, 0.02, n_each),
        'blink_rate_per_min':   np.random.normal(18.0, 3.0, n_each),
        'gaze_fixation_ms':     np.random.normal(200, 30, n_each),
        'gaze_stability_score': np.random.normal(0.85, 0.05, n_each),
        'task_error_rate':      np.random.normal(0.08, 0.03, n_each),
        'hrv_rmssd_ms':         np.random.normal(55, 8, n_each),
        'ambient_light_lux':    np.random.normal(300, 50, n_each),
        'label':                np.zeros(n_each, dtype=int)
    })

    # ── MEDIUM COGNITIVE LOAD ───────────────────────────────
    med = pd.DataFrame({
        'pupil_size_mm':        np.random.normal(4.0, 0.35, n_each),
        'pupil_change_rate':    np.random.normal(0.15, 0.04, n_each),
        'blink_rate_per_min':   np.random.normal(13.0, 3.0, n_each),
        'gaze_fixation_ms':     np.random.normal(320, 40, n_each),
        'gaze_stability_score': np.random.normal(0.70, 0.06, n_each),
        'task_error_rate':      np.random.normal(0.18, 0.05, n_each),
        'hrv_rmssd_ms':         np.random.normal(38, 6, n_each),
        'ambient_light_lux':    np.random.normal(300, 50, n_each),
        'label':                np.ones(n_each, dtype=int)
    })

    # ── HIGH COGNITIVE LOAD ─────────────────────────────────
    n_high = n_samples - 2 * n_each
    high = pd.DataFrame({
        'pupil_size_mm':        np.random.normal(5.2, 0.40, n_high),
        'pupil_change_rate':    np.random.normal(0.30, 0.06, n_high),
        'blink_rate_per_min':   np.random.normal(7.0, 2.0, n_high),
        'gaze_fixation_ms':     np.random.normal(480, 60, n_high),
        'gaze_stability_score': np.random.normal(0.45, 0.08, n_high),
        'task_error_rate':      np.random.normal(0.38, 0.07, n_high),
        'hrv_rmssd_ms':         np.random.normal(20, 4, n_high),
        'ambient_light_lux':    np.random.normal(300, 50, n_high),
        'label':                np.full(n_high, 2, dtype=int)
    })

    df = pd.concat([low, med, high], ignore_index=True).sample(frac=1, random_state=42)

    # Clip to physiological realistic ranges
    df['pupil_size_mm']        = df['pupil_size_mm'].clip(1.5, 8.0)
    df['pupil_change_rate']    = df['pupil_change_rate'].clip(0.0, 0.6)
    df['blink_rate_per_min']   = df['blink_rate_per_min'].clip(2, 30)
    df['gaze_fixation_ms']     = df['gaze_fixation_ms'].clip(80, 700)
    df['gaze_stability_score'] = df['gaze_stability_score'].clip(0.1, 1.0)
    df['task_error_rate']      = df['task_error_rate'].clip(0.0, 1.0)
    df['hrv_rmssd_ms']         = df['hrv_rmssd_ms'].clip(5, 100)
    df['ambient_light_lux']    = df['ambient_light_lux'].clip(50, 800)

    os.makedirs("dataset", exist_ok=True)
    df.to_csv(save_path, index=False)

    print(f"\n  Samples generated : {len(df)}")
    print(f"  Low  load (0)     : {len(df[df.label==0])}")
    print(f"  Med  load (1)     : {len(df[df.label==1])}")
    print(f"  High load (2)     : {len(df[df.label==2])}")
    print(f"\n  Saved to: {save_path}")
    print("="*55)
    return df


if __name__ == "__main__":
    df = generate_cognitive_load_dataset()
    print("\nPreview (first 6 rows):")
    print(df.head(6).to_string(index=False))
    print("\nSTEP 1 DONE — run preprocessing.py next\n")
