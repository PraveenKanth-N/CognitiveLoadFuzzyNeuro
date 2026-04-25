"""
╔══════════════════════════════════════════════════════════╗
║  STEP 4 — TYPE-2 FUZZY LOGIC INFERENCE ENGINE           ║
║  Context-Aware Cognitive Load Estimation                ║
║                                                          ║
║  Core Innovation:                                        ║
║  - Type-2 Fuzzy Logic with interval membership          ║
║  - Uncertainty-aware reasoning                          ║
║  - Fully explainable rule-based inference               ║
║  - Hard vs Soft computing comparison                    ║
╚══════════════════════════════════════════════════════════╝
RUN: python fuzzy_model.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


# ══════════════════════════════════════════════════════════
# TYPE-2 FUZZY MEMBERSHIP FUNCTIONS
# ══════════════════════════════════════════════════════════

class Type2FuzzyMF:
    """
    Interval Type-2 Fuzzy Membership Function.
    
    Key difference from Type-1:
    - Has UPPER and LOWER membership functions
    - The uncertainty band between them models sensor noise
      and context variability
    
    Reference: Mendel (2007), "Type-2 Fuzzy Sets and Systems"
    """

    @staticmethod
    def triangular(x, a, b, c, uncertainty=0.08):
        """
        Triangular Type-2 MF.
        Returns (upper_MF, lower_MF) — the footprint of uncertainty (FOU).
        
        upper: standard triangular
        lower: narrower band by ±uncertainty
        """
        x = np.clip(x, 0, 1)

        # Upper membership function (wider)
        upper = np.where(
            x <= a, 0.0,
            np.where(x <= b, (x - a) / (b - a + 1e-9),
            np.where(x <= c, (c - x) / (c - b + 1e-9), 0.0))
        )

        # Lower membership function (narrower — models uncertainty)
        a2 = np.clip(a + uncertainty, 0, 1)
        c2 = np.clip(c - uncertainty, 0, 1)
        lower = np.where(
            x <= a2, 0.0,
            np.where(x <= b, (x - a2) / (b - a2 + 1e-9),
            np.where(x <= c2, (c2 - x) / (c2 - b + 1e-9), 0.0))
        )
        lower = np.minimum(lower, upper)  # Lower can't exceed upper
        return upper, lower

    @staticmethod
    def trapezoid(x, a, b, c, d, uncertainty=0.07):
        """
        Trapezoid Type-2 MF — for boundary regions.
        """
        x = np.clip(x, 0, 1)

        upper = np.where(
            x <= a, 0.0,
            np.where(x <= b, (x - a) / (b - a + 1e-9),
            np.where(x <= c, 1.0,
            np.where(x <= d, (d - x) / (d - c + 1e-9), 0.0)))
        )
        a2, d2 = np.clip(a + uncertainty, 0, 1), np.clip(d - uncertainty, 0, 1)
        lower = np.where(
            x <= a2, 0.0,
            np.where(x <= b, (x - a2) / (b - a2 + 1e-9),
            np.where(x <= c, 1.0,
            np.where(x <= d2, (d2 - x) / (d2 - c + 1e-9), 0.0)))
        )
        lower = np.minimum(lower, upper)
        return upper, lower


# ══════════════════════════════════════════════════════════
# LINGUISTIC VARIABLE DEFINITIONS
# ══════════════════════════════════════════════════════════

class CognitiveLoadFuzzySystem:
    """
    Full Type-2 Fuzzy Inference System for Cognitive Load Estimation.
    
    Input features → Fuzzification → Rule Evaluation →
    Centroid-of-Sets Defuzzification → Load Level
    """

    def __init__(self):
        self.mf  = Type2FuzzyMF()
        self.x   = np.linspace(0, 1, 200)   # Universe of discourse [0,1]

    # ── INPUT MEMBERSHIPS ──────────────────────────────────

    def pupil_mf(self, v):
        """Pupil size: low / medium / high"""
        low_u,  low_l  = self.mf.trapezoid(v, 0.0, 0.0, 0.25, 0.45)
        med_u,  med_l  = self.mf.triangular(v, 0.3, 0.5, 0.7)
        high_u, high_l = self.mf.trapezoid(v, 0.55, 0.75, 1.0, 1.0)
        return (low_u,low_l), (med_u,med_l), (high_u,high_l)

    def blink_mf(self, v):
        """Blink rate: normal / reduced / very_low"""
        norm_u, norm_l = self.mf.trapezoid(v, 0.0, 0.0, 0.3, 0.5)
        red_u,  red_l  = self.mf.triangular(v, 0.35, 0.55, 0.75)
        vlow_u, vlow_l = self.mf.trapezoid(v, 0.6, 0.8, 1.0, 1.0)
        return (norm_u,norm_l), (red_u,red_l), (vlow_u,vlow_l)

    def gaze_mf(self, v):
        """Gaze stability: stable / moderate / unstable"""
        stab_u, stab_l = self.mf.trapezoid(v, 0.6, 0.8, 1.0, 1.0)
        mod_u,  mod_l  = self.mf.triangular(v, 0.35, 0.55, 0.75)
        unst_u, unst_l = self.mf.trapezoid(v, 0.0, 0.0, 0.25, 0.45)
        return (stab_u,stab_l), (mod_u,mod_l), (unst_u,unst_l)

    def error_mf(self, v):
        """Task error rate: low / medium / high"""
        low_u,  low_l  = self.mf.trapezoid(v, 0.0, 0.0, 0.2, 0.4)
        med_u,  med_l  = self.mf.triangular(v, 0.25, 0.45, 0.65)
        high_u, high_l = self.mf.trapezoid(v, 0.5, 0.7, 1.0, 1.0)
        return (low_u,low_l), (med_u,med_l), (high_u,high_l)

    def hrv_mf(self, v):
        """Heart rate variability: high(relaxed) / medium / low(stressed)"""
        # Note: high HRV = relaxed = LOW cognitive load
        # So we invert: high v value = low HRV = high load
        high_u, high_l = self.mf.trapezoid(v, 0.0, 0.0, 0.25, 0.45)
        med_u,  med_l  = self.mf.triangular(v, 0.3, 0.5, 0.7)
        low_u,  low_l  = self.mf.trapezoid(v, 0.55, 0.75, 1.0, 1.0)
        return (high_u,high_l), (med_u,med_l), (low_u,low_l)

    # ── TYPE-2 DEFUZZIFICATION ─────────────────────────────

    def type_reduce(self, rule_strengths_upper, rule_strengths_lower, output_centroids):
        """
        Centroid-of-Sets (CoS) Type Reduction — Karnik-Mendel simplified.
        Combines upper and lower firing strengths to get an interval [yl, yr].
        Final crisp output = midpoint of interval.
        """
        wu = np.array(rule_strengths_upper)
        wl = np.array(rule_strengths_lower)
        c  = np.array(output_centroids)

        denom_u = wu.sum() + 1e-9
        denom_l = wl.sum() + 1e-9
        yr = np.dot(wu, c) / denom_u   # right end of interval
        yl = np.dot(wl, c) / denom_l   # left end of interval
        crisp = (yl + yr) / 2.0        # defuzzified output
        return crisp, (yl, yr)

    # ── RULE BASE ─────────────────────────────────────────

    def infer(self, pupil_val, blink_val, gaze_val, error_val, hrv_val):
        """
        Main inference method.
        
        Rules (human-readable, based on expert knowledge):
        R1:  IF pupil=HIGH   AND blink=LOW    → HIGH load
        R2:  IF pupil=HIGH   AND error=HIGH   → HIGH load
        R3:  IF gaze=UNSTBL  AND error=HIGH   → HIGH load
        R4:  IF hrv=LOW      AND pupil=HIGH   → HIGH load
        R5:  IF pupil=MED    AND blink=RED    → MEDIUM load
        R6:  IF gaze=MOD     AND error=MED    → MEDIUM load
        R7:  IF pupil=LOW    AND blink=NORM   → LOW load
        R8:  IF gaze=STABLE  AND error=LOW    → LOW load
        R9:  IF hrv=HIGH     AND error=LOW    → LOW load
        R10: IF gaze=UNSTBL  AND blink=RED    → MEDIUM-HIGH load
        """
        # Compute all memberships at scalar input values
        p_low,  p_med,  p_high = self.pupil_mf(pupil_val)
        b_norm, b_red,  b_vlow = self.blink_mf(blink_val)
        g_stab, g_mod,  g_unst = self.gaze_mf(gaze_val)
        e_low,  e_med,  e_high = self.error_mf(error_val)
        h_high, h_med,  h_low  = self.hrv_mf(hrv_val)

        def AND(a_u, a_l, b_u, b_l):
            """Type-2 fuzzy AND = min of intervals"""
            return min(a_u, b_u), min(a_l, b_l)

        # Output centroids: LOW=0.15, MEDIUM=0.50, HIGH=0.85
        rules = [
            # (firing_strength_upper, firing_strength_lower, output_centroid, rule_label)
            (*AND(p_high[0], p_high[1], b_vlow[0], b_vlow[1]), 0.85, "R1: Pupil↑ & Blink↓ → HIGH"),
            (*AND(p_high[0], p_high[1], e_high[0], e_high[1]), 0.85, "R2: Pupil↑ & Error↑ → HIGH"),
            (*AND(g_unst[0], g_unst[1], e_high[0], e_high[1]), 0.85, "R3: Gaze↓ & Error↑ → HIGH"),
            (*AND(h_low[0],  h_low[1],  p_high[0], p_high[1]), 0.85, "R4: HRV↓ & Pupil↑ → HIGH"),
            (*AND(p_med[0],  p_med[1],  b_red[0],  b_red[1]),  0.50, "R5: Pupil≈ & Blink↓ → MED"),
            (*AND(g_mod[0],  g_mod[1],  e_med[0],  e_med[1]),  0.50, "R6: Gaze≈ & Error≈ → MED"),
            (*AND(g_unst[0], g_unst[1], b_red[0],  b_red[1]),  0.65, "R10:Gaze↓ & Blink↓ → MED-HIGH"),
            (*AND(p_low[0],  p_low[1],  b_norm[0], b_norm[1]), 0.15, "R7: Pupil↓ & Blink✓ → LOW"),
            (*AND(g_stab[0], g_stab[1], e_low[0],  e_low[1]),  0.15, "R8: Gaze✓ & Error↓ → LOW"),
            (*AND(h_high[0], h_high[1], e_low[0],  e_low[1]),  0.15, "R9: HRV↑ & Error↓ → LOW"),
        ]

        upper_strengths = [r[0] for r in rules]
        lower_strengths = [r[1] for r in rules]
        centroids       = [r[2] for r in rules]
        labels          = [r[3] for r in rules]

        crisp_output, interval = self.type_reduce(upper_strengths, lower_strengths, centroids)

        # Map crisp output to label
        if crisp_output < 0.33:
            load_level, load_label = 0, "LOW"
        elif crisp_output < 0.66:
            load_level, load_label = 1, "MEDIUM"
        else:
            load_level, load_label = 2, "HIGH"

        # Find top fired rules (for explainability)
        top_rules = sorted(zip(upper_strengths, labels), reverse=True)[:3]
        explanation = [r[1] for r in top_rules if r[0] > 0.05]

        return {
            'crisp_output':  round(crisp_output, 4),
            'interval':      (round(interval[0],4), round(interval[1],4)),
            'load_level':    load_level,
            'load_label':    load_label,
            'explanation':   explanation
        }

    def predict_batch(self, df):
        """Run fuzzy inference on entire dataset."""
        results = []
        features = ['pupil_size_mm', 'pupil_change_rate', 'blink_rate_per_min',
                    'gaze_stability_score', 'task_error_rate', 'hrv_rmssd_ms']
        for _, row in df.iterrows():
            res = self.infer(
                pupil_val  = row.get('pupil_size_mm', 0.5),
                blink_val  = 1 - row.get('blink_rate_per_min', 0.5),  # invert: low blink = high val
                gaze_val   = row.get('gaze_stability_score', 0.5),
                error_val  = row.get('task_error_rate', 0.5),
                hrv_val    = 1 - row.get('hrv_rmssd_ms', 0.5)         # invert: low HRV = high val
            )
            results.append(res['load_level'])
        return np.array(results)


# ══════════════════════════════════════════════════════════
# VISUALIZATION
# ══════════════════════════════════════════════════════════

def plot_membership_functions(save_dir='results'):
    """
    Plots Type-2 fuzzy membership functions for each input.
    Shows the Footprint of Uncertainty (FOU) shaded region.
    """
    os.makedirs(save_dir, exist_ok=True)
    system = CognitiveLoadFuzzySystem()
    x = np.linspace(0, 1, 300)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    fig.suptitle('Type-2 Fuzzy Membership Functions\n(Shaded = Footprint of Uncertainty)',
                 fontsize=13, fontweight='bold')

    configs = [
        ('Pupil Size', system.pupil_mf,  ['Low', 'Medium', 'High'],   ['#2980b9','#8e44ad','#c0392b']),
        ('Blink Rate', system.blink_mf,  ['Normal','Reduced','V.Low'], ['#27ae60','#f39c12','#e74c3c']),
        ('Gaze Stability', system.gaze_mf, ['Stable','Moderate','Unstable'],['#27ae60','#f39c12','#e74c3c']),
        ('Task Error Rate', system.error_mf,['Low','Medium','High'],   ['#2ecc71','#e67e22','#c0392b']),
        ('HRV (inverted)', system.hrv_mf,  ['High-HRV','Med-HRV','Low-HRV'],['#2ecc71','#e67e22','#c0392b']),
    ]

    for idx, (title, mf_func, labels, colors) in enumerate(configs):
        ax = axes[idx]
        mfs = mf_func(x)
        for (upper, lower), label, color in zip(mfs, labels, colors):
            ax.plot(x, upper, color=color, linewidth=2, label=label)
            ax.fill_between(x, lower, upper, color=color, alpha=0.2)
        ax.set_title(title, fontweight='bold', fontsize=10)
        ax.set_xlabel('Normalized Value [0,1]')
        ax.set_ylabel('Membership Degree')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.05, 1.1)

    # Output MF
    ax = axes[5]
    ax.axvspan(0.0,  0.33, alpha=0.3, color='#2ecc71', label='LOW (0-0.33)')
    ax.axvspan(0.33, 0.66, alpha=0.3, color='#f39c12', label='MEDIUM (0.33-0.66)')
    ax.axvspan(0.66, 1.0,  alpha=0.3, color='#e74c3c', label='HIGH (0.66-1.0)')
    ax.set_title('Output: Cognitive Load Level', fontweight='bold', fontsize=10)
    ax.set_xlabel('Crisp Output Value')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, 'type2_membership_functions.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


def evaluate_and_plot(df, save_dir='results'):
    """
    Runs fuzzy inference on full dataset and plots accuracy vs true labels.
    """
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    os.makedirs(save_dir, exist_ok=True)
    system = CognitiveLoadFuzzySystem()

    print("\n  Running Type-2 Fuzzy Inference on dataset...")
    preds = system.predict_batch(df)
    true  = df['label'].values

    acc = accuracy_score(true, preds)
    print(f"\n  Type-2 Fuzzy Accuracy : {acc*100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(true, preds, target_names=['LOW','MEDIUM','HIGH']))

    # Confusion matrix
    cm = confusion_matrix(true, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0,1,2]); ax.set_yticks([0,1,2])
    ax.set_xticklabels(['LOW','MEDIUM','HIGH']); ax.set_yticklabels(['LOW','MEDIUM','HIGH'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title(f'Confusion Matrix — Type-2 Fuzzy\nAccuracy: {acc*100:.1f}%', fontweight='bold')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    fontsize=14, fontweight='bold',
                    color='white' if cm[i,j] > cm.max()//2 else 'black')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    path = os.path.join(save_dir, 'fuzzy_confusion_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved confusion matrix → {path}")

    return acc, preds


if __name__ == "__main__":
    print("="*55)
    print("  TYPE-2 FUZZY LOGIC INFERENCE ENGINE")
    print("="*55)

    # Demo single inference
    system = CognitiveLoadFuzzySystem()
    print("\n  [DEMO] Single Sample Inference:")
    result = system.infer(
        pupil_val=0.75, blink_val=0.8, gaze_val=0.3,
        error_val=0.7, hrv_val=0.8
    )
    print(f"  Crisp Output    : {result['crisp_output']}")
    print(f"  Interval        : {result['interval']}")
    print(f"  Cognitive Load  : {result['load_label']}")
    print(f"  Explanation     :")
    for rule in result['explanation']:
        print(f"    → {rule}")

    # Plot MFs
    print("\n  Generating membership function plots...")
    plot_membership_functions()

    # If data exists, evaluate
    if os.path.exists("dataset/preprocessed_data.csv"):
        df = pd.read_csv("dataset/preprocessed_data.csv")
        evaluate_and_plot(df)

    print("\nSTEP 4 DONE — run comparison.py next\n")
