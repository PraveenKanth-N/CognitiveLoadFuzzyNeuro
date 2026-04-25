# Cognitive Load Estimation — Complete Project Guide
### Context-Aware Cognitive Load Estimation Using Type-2 Fuzzy Logic

---

## FOLDER STRUCTURE

```
cognitive-load-project/
├── download_dataset.py      ← STEP 1: Generate dataset
├── preprocessing.py         ← STEP 2: Clean + normalize signals
├── feature_extraction.py    ← STEP 3: Feature importance + plots
├── fuzzy_model.py           ← STEP 4: Type-2 Fuzzy Logic engine
├── comparison.py            ← STEP 5: Fuzzy vs SVM vs RF
├── realtime_demo.py         ← STEP 6: Live webcam detection
├── main.py                  ← RUN ALL STEPS in one go
├── dataset/                 ← Auto-created by Step 1
└── results/                 ← All output charts & plots
```

---

## INSTALLATION

Open VS Code terminal and run:

```bash
pip install numpy pandas matplotlib scikit-learn scikit-fuzzy

# For real-time webcam (Step 6 only):
pip install opencv-python mediapipe
```

---

## HOW TO RUN

### Option A — Run Everything at Once (Recommended)
```bash
python main.py
```

### Option B — Run Step by Step

```bash
# Step 1: Generate research-grade dataset
python download_dataset.py

# Step 2: Preprocess (lighting compensation + normalization)
python preprocessing.py

# Step 3: Feature analysis and charts
python feature_extraction.py

# Step 4: Type-2 Fuzzy inference + evaluation
python fuzzy_model.py

# Step 5: Compare Fuzzy vs SVM vs Random Forest
python comparison.py

# Step 6: Real-time webcam cognitive load detection
# (requires: pip install opencv-python mediapipe)
python realtime_demo.py
```

---

## WHAT EACH FILE DOES

| File | What It Does |
|------|-------------|
| `download_dataset.py` | Creates a 1500-sample dataset modeled after WESAD, CLARE (2024), Dehais (2019) |
| `preprocessing.py` | Lighting compensation (CALM 2024 method) + baseline normalization |
| `feature_extraction.py` | Feature importance ranking, distribution plots, correlation matrix |
| `fuzzy_model.py` | Full Type-2 Fuzzy Inference System with 10 expert rules, explainability |
| `comparison.py` | Hard Threshold vs SVM vs RF vs Type-1 vs Type-2 comparison |
| `realtime_demo.py` | Live webcam — pupil estimation, blink detection, gaze tracking, fuzzy inference |
| `main.py` | Runs ALL steps + generates final dashboard |

---

## OUTPUT FILES (in results/)

- `feature_distributions.png` — How each feature varies across load levels
- `feature_importance.png` — Which signals matter most
- `correlation_matrix.png` — Feature relationships
- `type2_membership_functions.png` — Fuzzy MFs with Footprint of Uncertainty
- `fuzzy_confusion_matrix.png` — Accuracy of fuzzy system
- `accuracy_comparison.png` — All 5 methods side by side
- `multi_criteria_comparison.png` — Beyond accuracy: explainability, robustness
- `decision_boundary_comparison.png` — Why fuzzy beats hard threshold visually
- `FINAL_DASHBOARD.png` — Complete summary for presentation

---

## REALTIME WEBCAM CONTROLS

```
Press Q → Quit detection
```

Displays:
- Current cognitive load level (LOW / MEDIUM / HIGH)
- Crisp fuzzy output score + uncertainty interval
- Estimated pupil size
- Blink rate per minute
- Gaze stability score
- Attention state (FOCUSED / MODERATE / DISTRACTED)
- Active fuzzy rules firing (explainability)
- Red alert banner when HIGH load detected

---

## KEY INNOVATIONS

1. **Type-2 Fuzzy Logic** — uncertainty modeled within membership functions themselves
2. **Context Normalization** — ambient lighting compensation (CALM 2024 method)
3. **Baseline Normalization** — signals compared relative to individual resting state
4. **Multimodal Fusion** — pupil + blink + gaze + HRV combined
5. **Explainable Inference** — every decision backed by human-readable fuzzy rules
6. **Comprehensive Comparison** — evaluated against hard computing methods

---

## REFERENCES (Real Papers Used)

1. Dehais et al. (2019) — *Estimating Pilots' Cognitive Load from Ocular Parameters*
2. Van der Wel & Van Steenbergen (2020) — *Pupil dilation as cognitive load indicator*
3. Duchowski et al. (2021) — *Eye Tracking Metrics in Cognitive Processes* (Frontiers)
4. Aygun et al. (2022) — *Cognitive Workload via Eye Gaze and EEG* (ICMI)
5. Kwon et al. (2023) — *CLERA: Unified Model for Eye Region Analysis* (arXiv)
6. CLARE (2024) — *Cognitive Load Assessment in Realtime* (arXiv)
7. CALM (2024) — *Cognitive Assessment Using Light-Insensitive Model* (arXiv)
8. Sensors (2024) — *Cognitive Workload via Pupillometry and HRV*
