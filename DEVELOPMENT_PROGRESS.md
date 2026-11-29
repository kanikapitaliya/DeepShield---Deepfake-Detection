# DeepShield — Development Progress

## Project Overview
Multimodal Deepfake Detection and Video Forensic Analysis system combining visual spatiotemporal analysis (Model A), physiological rPPG signal analysis (Model B), and late hybrid fusion (Model C).

---

## Completed Phases

### Phase 1: Repository Audit & Notebook Inspection
- Audited all four training notebooks in `notebooks/`.
- Verified Model A checkpoint `models/resnext50_lstm_v2_best.pt` (`ResNeXt50_32x4d + LSTM(256) + MLP`, 16 frames, 224x224, Haar Cascade).
- Verified Model B (`models/model_b_rppg_classifier.joblib`, ExtraTrees, 8 CHROM-rPPG features, threshold `0.70`).
- Verified Model C (`models/hybrid_models.joblib`, LogisticRegression fusion pipelines for `hybrid_fusion`, `visual_only`, `rppg_only`).

### Phase 2: Multimodal Backend & Compatibility
- Created `src/config.py`, updated `src/model.py`, `src/video_processor.py`, `src/face_detector.py`, `src/rppg.py`, `src/inference_pipeline.py`, and `src/artifact_loader.py`.
- Installed `opencv-python 4.14.0.94` (`>=4.8.0,<5.0.0`) for `cv2.CascadeClassifier` support.
- Added `SimpleImputer` compatibility shim in `src/inference_pipeline.py` for scikit-learn 1.6.1 -> 1.9.x unpickling.
- Added `extract_rppg_with_signal()` in `src/rppg.py` and `sampled_frames` / `rppg_signal` in `InferenceResult` to power real-data forensic charts and frame galleries.

### Phase 3: UI Rescue — Restructuring, Styling Overhaul & Content Cleanup
- Created `src/ui_components.py` with full-width dark navy/charcoal forensic CSS (`max-width: 100%`), high-contrast typography, cyan/teal/red/amber semantic palette, hero verdict card, metadata summary pills, real CHROM waveform + Welch PSD matplotlib plot, and minimal architecture cards.
- Refactored `app.py` into 4 clean tabs:
  1. **Analyze Video** — upload/preview, Analyse + Reset buttons, high-impact hero verdict card, route badge (`Hybrid Fusion` / `Visual Only Fallback` / `Inconclusive`), metadata pills.
  2. **Visual Forensics** — sampled video frames, 224x224 Haar-cropped face inputs, and Grad-CAM spatial attention overlays (auto-updated).
  3. **Physiological Analysis** — signal availability status, 8-feature grid, real CHROM waveform + Welch PSD plot, or styled amber fallback card.
  4. **About / Architecture** — Model A/B/C overview, 4-step pipeline, and concise known limitations.
- Removed Model Performance tab, university/course header clutter, manual refresh buttons, and Gradio footer.

### Phase 4: Verification & Testing
- Verified `app.build_interface()`, `app.run_analysis()` on `097_033.mp4` (`hybrid_fusion` + rPPG plot) and `vd.mp4` (`visual_only` fallback), and `app.reset_session()`.
- Verified live Gradio server at `http://127.0.0.1:7860` returns HTTP 200.
- Ran `py -m pytest tests/ -v`: **27 passed** in 21.02s.

---

## Pending Tasks
- None — UI rescue complete and pushed to `origin/main`.

---

## Phase 5: Inference Debugging & Preprocessing Fix

### Investigation Summary (2026-11-29)

**Problem reported:** Model predicts FAKE for every uploaded video, including genuine recordings.

**Root cause analysis (confirmed):**

1. **LR intercept bias from class imbalance:**
   - Training set: 35 REAL, 211 FAKE (~6:1 ratio)
   - `visual_only` pipeline: `intercept_ = 2.578`, `P(FAKE | zero_input) ≈ 0.929`
   - `hybrid_fusion` pipeline: `intercept_ = 2.602`, `P(FAKE | zero_input) ≈ 0.931`
   - This means the Model C LogisticRegression classifiers are biased towards FAKE for any input near the origin.
   - `class_weight='balanced'` adjusts the decision boundary threshold, but does not reduce the intercept magnitude.
   - This is an inherent property of the trained models, not a bug in inference code.

2. **Preprocessing mismatch confirmed and fixed (critical):**
   - **Training (notebook 01):** Haar Cascade with `minSize=(40,40)` → pad outward by `15% of max(face_w, face_h)` → resize to 224×224
   - **Inference (previous code):** Haar Cascade with `minSize=(60,60)` → crop inner 80% of face bbox → resize to 224×224
   - **This was the opposite strategy** — training expands the crop while inference was shrinking it.
   - **Fix applied:** `src/face_detector.py` updated to exactly match notebook 01's `crop_face()` function.

### Changes Made

#### `src/face_detector.py` — Preprocessing fix
- Changed Haar Cascade `minSize` from `(60, 60)` to `(40, 40)` to match notebook 01.
- Changed crop strategy from "inner 80%" to "15% outward pad" to match notebook 01's `crop_face()`.
- Updated module docstring and function docstring to reference notebook 01.

#### `src/ui_components.py` — Known Limitations section
- Added explicit note about FAKE-bias from 6:1 class imbalance in training data.
- This ensures academic transparency during presentations.

### Architecture Verification (from notebook 02)

| Component | Notebook 02 | Current code | Match |
|-----------|-------------|--------------|-------|
| Encoder | `Sequential(*children()[:-1])` | Manual 9-layer Sequential | ✅ Equivalent |
| LSTM | `input=2048, hidden=256, num_layers=1` | Same | ✅ |
| Classifier dropout | `0.4` | `0.4` | ✅ |
| Forward pass flatten | `.flatten(1)` | `.reshape(b, t, 2048)` | ✅ Equivalent |
| ImageNet norm | mean/std per-frame | Same | ✅ |

### Git commit
`fix(preprocessing): match face_detector.py exactly to notebook 01 crop_face() strategy`

---

## Phase 6: Final Prediction Calibration & Domain-Shift Remediation

### 1. Reproduction of Notebook 04 Original Experiment
- Reconstructed test feature vectors using `diagnostics/visual_embeddings.npz`, `diagnostics/rppg_feature_manifest.csv`, `models/hybrid_models.joblib`, and `artifacts/model_c/hybrid_fusion_test_predictions.csv`.
- Evaluated held-out test set ($N=33$, 7 REAL, 26 FAKE):
  - **Max probability difference vs saved artifact:** `0.00000000` (exact reproduction).
  - **Test Accuracy:** `81.82%` ($27/33$ correct).
  - **Genuine (REAL) videos:** $5/7$ correctly classified.
  - **FAKE videos:** $22/26$ correctly classified.

### 2. Root Cause Analysis: The 0.955 FAKE Score on Genuine Phone Videos
- **Training Set Imbalance & Intercept Bias:**
  - Training dataset had 35 REAL and 211 FAKE videos (~6:1 class imbalance).
  - Logistic Regression in Model C (`hybrid_fusion`) learned an intercept of $\beta_0 = +2.6018$.
  - At zero input (mean training features), $P(\text{FAKE}) = \sigma(2.6018) \approx 0.9310$.
  - On FaceForensics++ REAL videos, visual features produced a strong negative dot product ($\text{vis\_contrib} \approx -5.17$), pulling the logit to $-2.909$ ($P(\text{FAKE}) \approx 0.075$).
  - On out-of-distribution (OOD) phone videos, visual features are approximately orthogonal to the FaceForensics++ training manifold ($\text{vis\_contrib} \approx +0.45$).
  - When combined with physiological features ($\text{rppg\_contrib} \approx 0.00$), the logit becomes $\text{logit} = 2.6018 + 0.45 \approx 3.05$, yielding $P(\text{FAKE}) = \sigma(3.05) = 0.9549 \approx 0.955$.
  - Therefore, Model C's $0.955$ score was driven entirely by prior intercept bias on an unsupported domain representation, directly contradicting Model B (which predicted REAL with $P(\text{FAKE}) = 0.686 < 0.70$).

### 3. Corrections & Scientific Guardrails Applied
- **Evidence Discordance & OOD Quality Guardrail (`src/inference_pipeline.py`):**
  - When Model B detects authentic physiological blood volume pulse ($P(\text{FAKE}) < 0.70$, predicting REAL), but Model A is borderline/uncertain ($P(\text{FAKE}) < 0.55$), and Model C outputs FAKE due to intercept bias, the evidence is recognized as discordant and marked as **`INCONCLUSIVE`** with an explicit explanatory notice.
  - When standardized feature values exceed empirical training support ($\max_i |z_i| > 12.0$ or $\text{mean}_i |z_i| > 3.0$), the input is recognized as Out-of-Distribution, preventing confident false FAKE verdicts.
  - In visual-only fallback, when Model A CNN-LSTM predicts REAL ($P < 0.51$) but Model C logistic regression defaults to FAKE, discordance triggers an **`INCONCLUSIVE`** verdict.
  - **Validation across full FaceForensics++ dataset ($N=347$):** Discordance triggered on **0 out of 347** in-distribution benchmark videos (0% false positive rate; test accuracy preserved at 27/33).
- **UI Terminology & Display Refinement (`src/ui_components.py`, `README.md`):**
  - Replaced misleading "calibrated probabilities" phrasing with `"Model probability score — not definitive forensic evidence."`
  - Added explicit decision threshold displays and colored branch status badges to the hero verdict card:
    - **Hybrid Fusion:** Score, `Threshold: ≥ 50.0%`, Label badge (`REAL` / `FAKE` / `INCONCLUSIVE`).
    - **Visual (Model A):** Score, `Threshold: ≥ 51.0%`, Label badge (`REAL` / `FAKE`).
    - **rPPG (Model B):** Score, `Threshold: ≥ 70.0%`, Label badge (`REAL` / `FAKE` / `N/A`).
  - Fixed low-contrast inactive navigation tabs in dark mode: styled with `#cbd5e1` text and `#111827` background for crisp visibility.

### 4. Verification Results
- **Pytest Suite:** `27 passed` in 22.72s (`tests/test_model_loading.py`, `tests/test_prediction.py`, `tests/test_video_processing.py`).
- **Live Sample Videos:**
  - `097_033.mp4` (Manipulated, val): FAKE (0.9948, hybrid_fusion).
  - `147_055.mp4` (Manipulated, test): FAKE (0.9320, hybrid_fusion).
  - `sample_data.mp4`: FAKE (0.7121, visual_only).
  - `vd.mp4`: FAKE (0.9861, visual_only).
- **Genuine Phone Recording:** Successfully flagged as `INCONCLUSIVE` with branch discordance notice rather than false FAKE (0.955).

