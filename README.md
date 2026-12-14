<div align="center">

# DeepShield

### Multimodal Deepfake Detection & Video Forensic Analysis

**Spatial Intelligence · Temporal Learning · Physiological Signal Analysis**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?style=flat-square&logo=opencv)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=flat-square&logo=scikitlearn)
![Gradio](https://img.shields.io/badge/Gradio-Interactive_UI-FF7C00?style=flat-square)

An intelligent video analysis system combining deep neural networks,
physiological signal processing and multimodal feature fusion for
deepfake detection.

</div>

---

## Overview

The rapid development of generative artificial intelligence has made
digitally manipulated videos increasingly realistic and difficult to
identify through human observation alone.

**DeepShield** addresses this challenge by integrating convolutional
neural networks, recurrent neural networks and physiological signal
analysis into a unified video forensic application.

Rather than relying exclusively on individual image frames, DeepShield
examines three complementary aspects of a video:

- **Spatial information:** Facial appearance, textures and visual patterns.
- **Temporal information:** Relationships between facial representations
  across video frames.
- **Physiological information:** Subtle pulse-related facial skin-colour
  variations extracted through remote photoplethysmography (rPPG).

The system combines these representations to generate a video-level
prediction while providing supporting visualisations and preliminary
reliability safeguards.

DeepShield is an academic research prototype designed to demonstrate
the practical application of neural networks and deep learning to
digital media authenticity screening.

---

## Project Highlights

| Component | Description |
|---|---|
| Spatial Learning | ResNeXt50 with grouped convolutions and residual connections |
| Temporal Learning | Single-layer LSTM with 256 hidden units |
| Physiological Analysis | CHROM-based remote photoplethysmography |
| Feature Fusion | 264-dimensional multimodal representation |
| Explainability | Sampled frames, face crops and Grad-CAM-style encoder visualisations |
| Adaptive Inference | Automatic visual-only fallback |
| Reliability | Preliminary evidence-disagreement and feature-distribution safeguards |
| Deployment | Interactive Gradio application |
| Benchmark Accuracy | **81.82% on 33 held-out videos** |

---

## System Architecture

DeepShield consists of three interconnected models. Each model
contributes a different form of information to the detection process.

```mermaid
flowchart TD
    I["Uploaded Video"] --> P["Video Validation"]

    P --> A1["Uniform Sampling: 16 Frames"]
    P --> B1["Continuous Video Frames"]

    subgraph A["Model A — Spatial-Temporal Deep Learning"]
        A1 --> A2["Haar Cascade Face Detection"]
        A2 --> A3["224 × 224 RGB Face Crops"]
        A3 --> A4["ResNeXt50-32x4d"]
        A4 --> A5["2048 Features per Frame"]
        A5 --> A6["LSTM: 256 Hidden Units"]
        A6 --> A7["256-D Visual Embedding"]
        A7 --> A8["Dense Classifier + Sigmoid"]
    end

    subgraph B["Model B — Physiological Analysis"]
        B1 --> B2["Facial ROI & RGB Extraction"]
        B2 --> B3["CHROM-rPPG"]
        B3 --> B4["Bandpass Filtering & Welch PSD"]
        B4 --> B5{"Signal Quality Passed?"}
        B5 -->|Yes| B6["8 Physiological Features"]
        B6 --> B7["ExtraTrees Classifier"]
    end

    A7 --> C1
    B6 --> C1

    subgraph C["Model C — Hybrid Feature Fusion"]
        C1["264-D Feature Vector"]
        C1 --> C2["Imputation & Standardisation"]
        C2 --> C3["Logistic Regression"]
    end

    B5 -->|No| F["Visual-Only Classifier"]
    A7 --> F

    C3 --> G["Preliminary Reliability Safeguards"]
    F --> G
    A8 -.-> G
    B7 -.-> G

    G --> R["REAL"]
    G --> D["FAKE"]
    G --> U["INCONCLUSIVE"]

    style A fill:#172b45,stroke:#38bdf8,color:#ffffff
    style B fill:#123b38,stroke:#2dd4bf,color:#ffffff
    style C fill:#252b48,stroke:#818cf8,color:#ffffff

    style R fill:#064e3b,stroke:#10b981,color:#ffffff
    style D fill:#450a0a,stroke:#ef4444,color:#ffffff
    style U fill:#422006,stroke:#f59e0b,color:#ffffff
```

---

## Model Architecture

### Model A — Spatial-Temporal Deep Learning

Model A combines a pretrained **ResNeXt50_32x4d CNN** with an
**LSTM network** to extract spatial and temporal representations
from facial video sequences.

The convolutional network learns visual representations from
individual frames, while the LSTM captures relationships across
the sampled sequence.

#### Network architecture

| Layer | Output Dimensions |
|---|---|
| Input video sequence | 16 × 3 × 224 × 224 |
| Initial Convolution | 64 × 112 × 112 |
| Max Pooling | 64 × 56 × 56 |
| Residual Stage 1 — 3 blocks | 256 × 56 × 56 |
| Residual Stage 2 — 4 blocks | 512 × 28 × 28 |
| Residual Stage 3 — 6 blocks | 1024 × 14 × 14 |
| Residual Stage 4 — 3 blocks | 2048 × 7 × 7 |
| Global Average Pooling | 2048 features per frame |
| Single-layer LSTM | 256-dimensional embedding |
| Fully Connected Layer + ReLU | 128 neurons |
| Output Layer | 1 logit |
| Sigmoid | FAKE probability score |

The ResNeXt network uses residual connections and grouped convolutions
with a cardinality of 32 to learn diverse feature transformations
efficiently.

#### Training configuration

| Parameter | Configuration |
|---|---|
| CNN Backbone | ResNeXt50_32x4d |
| Transfer Learning | Pretrained ImageNet weights |
| Fine-tuning | Final residual stage |
| Sequence Length | 16 frames |
| LSTM Layers | 1 |
| Hidden Size | 256 |
| Dropout | 0.4 |
| Loss Function | BCEWithLogitsLoss |
| Optimiser | AdamW |
| CNN Learning Rate | 0.00001 |
| LSTM & Classifier Learning Rate | 0.0001 |
| Batch Size | 2 |
| Maximum Epochs | 25 |
| Early Stopping Patience | 5 |
| Gradient Clipping | 1.0 |
| Imbalance Handling | Weighted random sampling |

The earlier CNN parameters are frozen during training, while the final
residual stage, LSTM and classification head are adapted to the
deepfake detection task.

<div align="center">

<img src="artifacts/model_a/training_history.png" width="85%"
alt="Model A training and validation history"/>

*Training and validation behaviour of the spatial-temporal model.*

</div>

**Standalone test accuracy: 70.73%**

---

### Model B — Physiological Signal Analysis

Model B investigates physiological information using
**Remote Photoplethysmography (rPPG)**.

Subtle variations in facial skin colour may contain pulse-related
information. The CHROM algorithm processes continuous RGB intensity
signals to obtain a physiological signal proxy.

Unlike Model A, this branch requires continuous video frames rather
than 16 uniformly distributed samples.

#### Signal extraction pipeline

```mermaid
flowchart LR
    A["Facial ROI"] --> B["RGB Time Series"]
    B --> C["CHROM"]
    C --> D["Bandpass Filter"]
    D --> E["Welch PSD"]
    E --> F["8 Features"]
    F --> G["ExtraTrees"]
```

The signal processing pipeline uses:

- Continuous facial ROI extraction.
- Windowed CHROM estimation with 3.2-second windows and 50% overlap.
- Third-order Butterworth bandpass filtering (0.7–3.0 Hz).
- Welch power spectral density estimation.
- Physiological signal quality assessment.

#### Extracted physiological features

| Feature | Purpose |
|---|---|
| Pulse Rate Proxy | Dominant frequency expressed in BPM |
| Band Power | Signal energy within the selected frequency band |
| Peak Power Ratio | Spectral energy concentration |
| Spectral Entropy | Frequency-domain energy distribution |
| Pulse Standard Deviation | Signal amplitude variability |
| Pulse RMS | Signal magnitude |
| Pulse Skewness | Signal asymmetry |
| Pulse Kurtosis | Sensitivity to extreme signal values |

An **ExtraTrees classifier containing 500 trees** was selected after
comparison with Random Forest using validation balanced accuracy.

<div align="center">

<img src="artifacts/model_b/model_b_feature_importance.png" width="70%"
alt="Physiological feature importance"/>

*Relative feature importance obtained from the trained ExtraTrees classifier.*

</div>

Physiological analysis requires adequate video duration, frame rate
and facial tracking coverage. Videos that fail these quality checks
are routed to the visual-only inference pipeline.

The rPPG branch provides complementary classification information.
It does not independently verify biological authenticity or provide
a medically validated heartbeat measurement.

**Standalone test accuracy: 57.58%**

---

### Model C — Hybrid Feature Fusion

Model C integrates the learned visual representation with the
engineered physiological feature vector.

```text
256-D Visual Embedding
          +
8-D Physiological Feature Vector
          ↓
264-D Multimodal Representation
          ↓
Median Imputation
          ↓
StandardScaler
          ↓
Regularised Logistic Regression
          ↓
Raw Binary Prediction
          ↓
Preliminary Reliability Safeguards
          ↓
REAL / FAKE / INCONCLUSIVE
```

The visual and physiological representations are concatenated at
the feature level rather than averaging their individual predictions.

The fitted logistic regression classifier generates a score using:

$$
P(\text{FAKE}) =
\sigma\left(b+\sum_{i=1}^{264}w_i z_i\right)
$$

where:

- $z_i$ represents a standardised input feature.
- $w_i$ represents a learned classifier coefficient.
- $b$ represents the fitted intercept.
- $\sigma$ represents the sigmoid function.

The trained CNN-LSTM feature extractor remains frozen during hybrid
classifier training.

Logistic regression was selected as a lightweight classification
approach suitable for the available dataset size and the already
learned nonlinear neural network representations.

When physiological features are unavailable, Model C automatically
switches to its separately trained 256-dimensional visual-only
classifier.

**Hybrid test accuracy: 81.82%**

---

## Dataset & Experimental Methodology

DeepShield was developed using a selected subset of the
[FaceForensics++](https://github.com/ondyari/FaceForensics)
benchmark dataset at c23 compression.

### Original Dataset

| Class | Number of Videos |
|---|---:|
| REAL | 100 |
| FAKE | 300 |
| **Total** | **400** |

### Dataset Processing

Out of 400 original videos, physiological feature extraction was
completed for 361 videos.

Fourteen processed videos failed physiological quality requirements,
resulting in 347 usable samples for Models B and C.

```mermaid
flowchart LR
    A["400 Original Videos"] --> B["361 Processed Videos"]
    B --> C["347 Usable Videos"]
    A --> D["39 Unprocessed"]
    B --> E["14 Quality Rejections"]

    style C fill:#064e3b,stroke:#10b981,color:#ffffff
```

### Dataset Splits

| Dataset | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| Model A | 285 | 74 | 41 | 400 |
| Models B & C | 246 | 68 | 33 | 347 |

The common hybrid training subset contained 35 genuine and 211
manipulated videos.

Class imbalance was addressed using weighted random sampling for
the neural network and class weighting for the classical classifiers.

Model selection and classification threshold tuning were performed
using validation data.

Video-group consistency was maintained across dataset partitions.
Complete actor-identity independence remains a limitation of the
experimental setup.

---

## Experimental Results

### Standalone Model Evaluation

| Metric | Model A — Visual | Model B — rPPG |
|---|---:|---:|
| Test Samples | 41 | 33 |
| Accuracy | 70.73% | 57.58% |
| Balanced Accuracy | 69.54% | 52.20% |
| Precision (FAKE) | 84.00% | 80.00% |
| Recall (FAKE) | 72.41% | 61.54% |
| F1-Score (FAKE) | 77.78% | 69.57% |
| ROC-AUC | 0.670 | 0.615 |

The standalone models were evaluated on different eligible test
subsets. Consequently, their results are not directly comparable.

### Controlled Feature-Fusion Comparison

To evaluate the contribution of each information source, three
logistic regression configurations were compared on the same
33 held-out videos.

| Configuration | Accuracy | Balanced Accuracy | F1 (FAKE) | ROC-AUC |
|---|---:|---:|---:|---:|
| Visual Only | 78.79% | 76.10% | 0.857 | 0.802 |
| rPPG Only | 69.70% | 54.67% | 0.808 | 0.676 |
| **Hybrid Fusion** | **81.82%** | **78.02%** | **0.880** | **0.802** |

<div align="center">

<img src="artifacts/model_c/model_comparison.png" width="85%"
alt="Visual, physiological and hybrid model comparison"/>

*Comparative evaluation of the three feature configurations.*

</div>

The hybrid configuration correctly classified one additional
manipulated video compared with the visual-only configuration.

Although feature fusion improved accuracy and balanced accuracy,
ROC-AUC remained unchanged. The results therefore indicate a modest
benefit rather than a statistically established superiority.

### Hybrid Model Performance

<div align="center">

| Accuracy | Balanced Accuracy | F1-Score (FAKE) | ROC-AUC |
|:---:|:---:|:---:|:---:|
| **81.82%** | **78.02%** | **88.00%** | **0.802** |

<img src="artifacts/model_c/hybrid_fusion_confusion_matrix.png"
width="48%" alt="Hybrid fusion confusion matrix"/>

</div>

Out of 33 held-out test videos:

- 5 genuine videos were correctly classified.
- 22 manipulated videos were correctly detected.
- 2 genuine videos were incorrectly flagged.
- 4 manipulated videos were missed.

These results represent benchmark performance, not guaranteed
accuracy on arbitrary real-world recordings.

Detailed evaluation metrics, classification reports, prediction
tables and plots are available in the [artifacts](artifacts/) directory.

---

## Reliability & Uncertainty Handling

A high classification score does not necessarily establish that a
prediction is reliable.

During deployment testing, DeepShield occasionally assigned high
FAKE scores to genuine phone recordings. This revealed practical
generalisation challenges associated with domain shift and limited
training diversity.

Instead of retraining the models or arbitrarily changing their
classification thresholds, preliminary reliability safeguards were
introduced.

### Decision Thresholds

| Model | FAKE Decision Threshold |
|---|---:|
| Model A — CNN-LSTM | 0.51 |
| Model B — ExtraTrees | 0.70 |
| Model C — Hybrid Fusion | 0.50 |
| Model C — Visual-Only Fallback | 0.52 |

### Reliability Safeguards

**Branch Discordance**

When hybrid fusion predicts FAKE but the visual score is borderline
and the physiological classifier does not corroborate that prediction,
the system can abstain from issuing a forced binary verdict.

**Out-of-Distribution Feature Checking**

Extreme standardised feature values are used as preliminary
indicators of potentially unfamiliar inputs. Under specific
conditions, these indicators trigger an inconclusive verdict.

**Visual-Only Discordance**

When physiological analysis is unavailable and the neural classifier
disagrees with a FAKE prediction from the visual-only logistic
regression classifier, the system can abstain.

### Example: Genuine Phone Recording

| Model | FAKE Score | Raw Interpretation |
|---|---:|---|
| Model A | 51.1% | Borderline FAKE |
| Model B | 68.6% | REAL at its 70% threshold |
| Model C | 95.5% | FAKE |

**Final guarded verdict: INCONCLUSIVE**

The original model score is preserved and displayed alongside the
reason for abstention.

### Final Decision Outcomes

| Outcome | Interpretation |
|---|---|
| REAL | Model predicts the video belongs to the genuine class |
| FAKE | Model predicts the video belongs to the manipulated class |
| INCONCLUSIVE | A preliminary safeguard abstained from a binary verdict |

INCONCLUSIVE is an inference-time outcome, not a third class learned
during training.

These safeguards are heuristic and require independent validation.
They do not establish improved real-world classification accuracy.

---

## Interactive Application

DeepShield is deployed as a Gradio-based video forensic application
with four main sections.

### 1. Analyze Video

The main analysis interface provides:

- Video upload and validation.
- Final guarded prediction.
- Individual model scores and decision thresholds.
- Hybrid or visual-only inference route.
- Video metadata and processing time.
- Explanations for inconclusive verdicts.

### 2. Visual Forensics

Provides visual insights into the neural network's input and
encoder representations:

- Uniformly sampled video frames.
- Extracted 224 × 224 facial regions.
- Grad-CAM-style spatial activation overlays.

The current overlays use the magnitude of CNN encoder features as
their gradient target. They are not class-specific explanations
of the final hybrid prediction or verified manipulation locations.

### 3. Physiological Analysis

Displays the extracted physiological signal and its corresponding
frequency-domain characteristics:

- CHROM pulse-related waveform.
- Welch power spectral density.
- Eight physiological feature values.
- Signal quality status.
- Independent rPPG classifier prediction.

### 4. About / Architecture

Provides an overview of the inference pipeline, individual models
and known limitations.

The application performs inference using saved model parameters.
Uploaded videos are not used to retrain the models.

---
### Application Preview

<div align="center">

<img width="1725" height="885" alt="image" src="https://github.com/user-attachments/assets/088240a0-d576-4372-b1fc-12bf9f9a3dc2" />


*REAL verdict — multimodal inference.*

<br>

<img width="1730" height="766" alt="image" src="https://github.com/user-attachments/assets/72528e1a-d06e-4acb-bb3a-654ba69324bf" />


*FAKE verdict — multimodal inference.*

<br>

<img width="1727" height="755" alt="image" src="https://github.com/user-attachments/assets/bfa52f15-2cd2-45ff-b7a4-f10859d968c6" />


*INCONCLUSIVE verdict — transparent uncertainty handling.*

</div>

### Visual and Physiological Forensics

<div align="center">

<img width="1730" height="871" alt="image" src="https://github.com/user-attachments/assets/4e41dc8c-a0db-4c5b-940b-00c39b9cad2c" />


*Sampled video frames, facial regions and encoder activation overlays.*

<br>

<img width="1728" height="897" alt="image" src="https://github.com/user-attachments/assets/0aaa5d75-0d6f-467c-955e-d8e2f365d9db" />


*CHROM-rPPG waveform, spectral analysis and extracted features.*

</div>

---

## How DeepShield Differs from Existing Approaches

Deepfake detection research includes spatial classifiers, temporal
networks and physiological signal-based approaches.

DeepShield integrates ideas from these complementary directions
into a modular application.

| Approach | Core Technique | DeepShield's Difference |
|---|---|---|
| Xception — FaceForensics++ | CNN-based facial image classification | Adds explicit LSTM sequence modelling and physiological feature fusion |
| CNN-LSTM Detectors | Spatial and temporal visual learning | Extends the visual representation with eight physiological descriptors |
| FakeCatcher | Biological signal-based forgery detection | Combines CHROM-rPPG features with a separately trained CNN-LSTM representation |
| LipForensics | Learned representations of natural mouth movements | Uses broader facial representations alongside physiological features |
| DeepShield | Spatial-temporal learning and physiological feature fusion | Integrates modular classifiers, visual-only fallback, diagnostic visualisations and preliminary abstention safeguards |

### Main Contributions

- Integration of learned neural network features and engineered
  physiological features.
- Controlled comparison of visual-only, physiological-only and
  hybrid classification.
- Adaptive inference when physiological information is unavailable.
- Transparent reporting of individual model scores and thresholds.
- Preliminary reliability safeguards for conflicting evidence and
  unfamiliar feature distributions.
- End-to-end implementation within an interactive application.

This comparison highlights architectural and implementation
differences. DeepShield does not claim state-of-the-art performance,
nor were these external models independently benchmarked under
identical experimental conditions.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | OpenCV |
| Signal Processing | SciPy |
| Machine Learning | Scikit-learn |
| Numerical Computing | NumPy |
| Visualisation | Matplotlib, Pillow |
| Model Serialisation | PyTorch Checkpoints, Joblib |
| Application Interface | Gradio |
| Model Development | Google Colab |
| Version Control | Git, GitHub |
| Software Testing | Pytest |

---

## Repository Structure

```text
DeepShield/
│
├── app.py
├── requirements.txt
├── README.md
├── DEVELOPMENT_PROGRESS.md
│
├── models/
│   ├── hybrid_models.joblib
│   └── model_b_rppg_classifier.joblib
│
├── artifacts/
│   ├── model_a/
│   │   ├── training_history.png
│   │   ├── confusion_matrix.png
│   │   ├── roc_curve.png
│   │   └── test_metrics.json
│   │
│   ├── model_b/
│   │   ├── model_b_feature_importance.png
│   │   ├── model_b_confusion_matrix.png
│   │   ├── model_b_roc_curve.png
│   │   └── model_b_metrics.json
│   │
│   └── model_c/
│       ├── model_comparison.png
│       ├── model_comparison_table.csv
│       ├── model_comparison_metrics.json
│       └── hybrid_fusion_confusion_matrix.png
│
├── src/
│   ├── config.py
│   ├── model.py
│   ├── face_detector.py
│   ├── video_processor.py
│   ├── rppg.py
│   ├── inference_pipeline.py
│   ├── explainability.py
│   ├── artifact_loader.py
│   └── ui_components.py
│
└── tests/
    ├── test_model_loading.py
    ├── test_video_processing.py
    └── test_prediction.py
```

Large PyTorch checkpoints, training notebooks, private sample
videos and diagnostic feature arrays are excluded from version
control.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/kanikapitaliya/DeepShield---Deepfake-Detection.git

cd DeepShield---Deepfake-Detection
```

### 2. Create a Virtual Environment

Python 3.12 is the environment used for local project verification.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
```

### 3. Install Dependencies

The following CPU versions were successfully tested in the local
Windows environment.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check for dependency conflicts:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

### 4. Configure Trained Model Files

The application requires the following trained model files for
full multimodal inference:

```text
models/
├── resnext50_lstm_v2_best.pt
├── model_b_rppg_classifier.joblib
└── hybrid_models.joblib
```

The two Joblib classifier files are included in the repository.

The ResNeXt50-LSTM PyTorch checkpoint must be obtained separately
from the original project training artifacts and placed inside
the `models/` directory.

Only load trusted model checkpoints and Joblib files.

### 5. Launch DeepShield

```powershell
.\.venv\Scripts\python.exe app.py
```

Open the application in your browser:

```text
http://127.0.0.1:7860
```

The application automatically selects CUDA when available and
otherwise runs on the CPU.

---

## Usage

1. Launch the DeepShield application.
2. Upload a supported video containing visible facial content.
3. Select **Analyse Video**.
4. Review the final verdict and individual model scores.
5. Open **Visual Forensics** to examine the visual processing outputs.
6. Open **Physiological Analysis** to inspect the available signal features.
7. Review the abstention explanation if the result is INCONCLUSIVE.

### Input Requirements

| Parameter | Specification |
|---|---|
| Supported Formats | MP4, AVI, MOV, MKV, WebM, M4V |
| Maximum File Size | 500 MB |
| Minimum Duration for rPPG | 8 seconds |
| Minimum Facial Tracking Coverage for rPPG | 80% |
| Visual Model Input | 16 sampled frames |

Processing time depends on hardware, video duration, resolution and
physiological feature extraction requirements.

---

## Testing & Verification

The project includes automated tests covering:

- Model loading.
- Video validation and frame sampling.
- Face preprocessing and tensor dimensions.
- Physiological quality rejection.
- End-to-end inference.
- Visual-only fallback.
- Evaluation artifact loading.

Install the testing dependency and run:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest

.\.venv\Scripts\python.exe -m pytest tests/ -v
```

The final development log reports **27 successfully passed tests**
in the local environment with the trained model files available.

During deployment diagnostics, all 33 original hybrid test
predictions were also reproduced using their saved feature vectors.

This confirms classifier-level reproducibility but does not establish
complete numerical equivalence across every live preprocessing path.

See [Development Progress](DEVELOPMENT_PROGRESS.md) for implementation
details, debugging findings and scientific verification notes.

---

## Limitations

DeepShield remains an experimental academic system.

- Limited training data and significant class imbalance.
- Incomplete actor-identity independence across dataset partitions.
- Limited generalisation to unfamiliar cameras, recording conditions
  and manipulation methods.
- Dependence on facial visibility and tracking quality.
- Sensitivity of physiological signals to motion, illumination,
  skin-colour representation and video compression.
- Possible recording-quality confounding in physiological features.
- Preliminary safeguards without extensive independent validation.
- Uncalibrated model probability scores.
- Encoder visualisations do not explain the complete temporal or
  hybrid decision process.

The application focuses on facial video manipulation and does not
perform audio deepfake detection.

---

## Future Enhancements

- Training on larger and more diverse datasets.
- Identity-disjoint dataset partitioning.
- Cross-dataset and unseen manipulation evaluation.
- Improved facial detection and multi-face tracking.
- Attention-based and transformer-based temporal architectures.
- End-to-end learnable multimodal fusion.
- Audio-visual deepfake detection.
- Probability calibration and independently validated uncertainty estimation.
- Faster and more efficient video inference.

---

## References

1. Rössler et al. (2019).
   [FaceForensics++: Learning to Detect Manipulated Facial Images](https://arxiv.org/abs/1901.08971).

2. Xie et al. (2017).
   [Aggregated Residual Transformations for Deep Neural Networks](https://arxiv.org/abs/1611.05431).

3. de Haan and Jeanne (2013).
   [Robust Pulse Rate from Chrominance-Based rPPG](https://doi.org/10.1109/TBME.2013.2266196).

4. Ciftci, Demir and Yin (2020).
   [FakeCatcher: Detection of Synthetic Portrait Videos Using Biological Signals](https://arxiv.org/abs/1901.02212).

5. Haliassos et al. (2021).
   [Lips Don't Lie: A Generalisable and Robust Approach to Face Forgery Detection](https://arxiv.org/abs/2012.07657).

6. Selvaraju et al. (2017).
   [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://arxiv.org/abs/1610.02391).

---

## Project Team

Developed as part of the **MSc Data Analytics — Neural Networks and
Deep Learning** academic project at **CHRIST (Deemed to be University)**.

| Team Member |
|---|
| Mohammed Owaiz Sherrif |
| Darshan Gowda |
| Pitaliya Kanika Shantilal |

---

## Disclaimer

DeepShield is intended for academic research, educational
demonstration and preliminary video authenticity screening.

Its predictions should not be treated as definitive forensic,
legal or medical evidence. Independent verification is required
before drawing conclusions about the authenticity of any video.

---

<div align="center">

### DeepShield

**Combining visual intelligence, temporal learning and physiological
insights for responsible deepfake detection.**

</div>
