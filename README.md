# 🧠 Early Screening of Autism in Children Through Eye-Gaze Analysis

> A two-stage deep learning pipeline for non-invasive, webcam-compatible ASD screening using eye-gaze heatmaps.

**Minor Project II** | Interdisciplinary Centre for Artificial Intelligence  
Zakir Husain College of Engineering and Technology, AMU  
**Authors:** Prakhar Saxena (GM7060) · Aryan Parashar (GM1666)  
**Supervisor:** Mr. Junaid Ali Reshi, Assistant Professor  

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Motivation](#motivation)
- [Objectives](#objectives)
- [Datasets](#datasets)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Preprocessing Pipelines](#data-preprocessing-pipelines)
- [Model Architecture](#model-architecture)
- [Experimental Results](#experimental-results)
- [File Structure](#file-structure)
- [Data Flow Pipeline](#data-flow-pipeline)
- [Key Findings](#key-findings)
- [Future Work](#future-work)
- [References](#references)

---

## Problem Statement

Autism Spectrum Disorder (ASD) is a complex neurodevelopmental condition characterised by persistent challenges in social communication and restricted, repetitive patterns of behaviour. In India, **approximately 1 in 65 children** aged 2–9 years are affected (~1.8–2 million children nationwide), yet:

- Average diagnosis age: **3–5 years**
- Formal assessment wait time: **6–12 months**
- Diagnosis method: **subjective clinical observation** — slow, specialist-dependent, inaccessible in rural settings

Research consistently shows that therapeutic intervention **before age 5** yields significantly better long-term outcomes. The critical diagnostic window is being missed.

---

## Motivation

Children with ASD exhibit measurably different visual attention patterns compared to Typically Developing (TD) peers:
- Avoid faces and eye regions
- Show atypical fixation distributions
- Less drawn to socially salient scene regions

These differences are quantifiable via eye-tracking and, when visualised as **heatmaps**, offer a rich 2D signal for ML-based classification. This project builds an objective, scalable, non-invasive ASD screening tool that works with a **standard webcam** — no specialised clinical hardware required.

---

## Objectives

1. **Gaze-Based ASD Classifier** — Build a two-stage deep learning pipeline using eye-gaze heatmaps to distinguish ASD from TD children.
2. **HSI Preprocessing Study** — Investigate how converting fixation images to Hue-Saturation-Intensity (HSI) space with serial preprocessing improves feature quality.
3. **Multi-Dataset Evaluation** — Evaluate on the public ASD Saliency Dataset and our custom GazeRecorder-collected data.
4. **Real-World Data Collection** — Collect gaze data from the autism community via webcam-based GazeRecorder (10 images × 3 sec = 30-second sessions).
5. **Pipeline Comparison** — Systematically compare three distinct preprocessing pipelines across seven cumulative stages.

---

## Datasets

### 1. ASD Saliency Dataset (Primary)

| Attribute | Details |
|-----------|---------|
| Source | Zenodo DOI: [10.5281/zenodo.2647418](https://doi.org/10.5281/zenodo.2647418) |
| Stimuli Images | 300 natural scene images |
| ASD Participants | 14 (clinically diagnosed) |
| TD Participants | 14 (typically developing controls) |
| Trial Duration | 3 seconds per image (free-viewing) |
| Eye-Tracking Data | Fixation maps + scanpaths (x, y, duration coordinates) |
| Total Heatmaps | **600** (300 ASD + 300 TD) |
| Split Usage | Training, Validation, and Testing |

Each child viewed all 300 stimulus images. Fixation data were averaged across participants within each group to yield one ASD heatmap and one TD heatmap per stimulus image.

### 2. Custom GazeRecorder Dataset (Supplementary)

Collected to introduce real-world variability not present in the controlled clinical dataset.

| Attribute | Details |
|-----------|---------|
| Tool | [GazeRecorder](https://gazerecorder.com) (browser-based, no hardware needed) |
| Recruitment | Reddit communities: r/autism, r/AutisticAdults |
| Session Duration | 30 seconds per participant |
| Protocol | 10 images × 3 seconds each |
| Stimuli | Local landmarks from AMU campus, Aligarh |
| Output | Gaze heatmap overlay per image–participant pair |
| Hosting | Google Drive (for reproducibility) |
| Purpose | Novel real-world test set; captures webcam quality variance, lighting conditions, demographic diversity |

---

## Exploratory Data Analysis

EDA was performed to verify that statistically meaningful differences exist between ASD and TD heatmaps before committing to a model architecture.

### Features Analysed

Seven heatmap-level features were computed across both groups:

| Feature | ASD Mean | TD Mean | Direction |
|---------|----------|---------|-----------|
| Shannon Entropy | 4.8083 | 4.7438 | ASD > TD |
| Mean Intensity | 0.3271 | 0.3126 | ASD > TD |
| Blob Spread | 51.8480 | 53.7431 | TD > ASD |
| Contrast (RMS) | 0.1554 | 0.1509 | ASD > TD |
| Mean Blob Size (px) | 1079.95 | 1033.40 | ASD > TD |
| Number of Hotspots | 10.4481 | 10.8585 | TD > ASD |
| Hot Area (%) | 24.9264 | 24.8876 | ASD > TD |

### Key Observations

- **Higher entropy in ASD**: More diffuse, less predictable gaze distributions (4.81 vs 4.74)
- **Larger blob size in ASD**: ASD fixation regions are broader and more spread out (1079 vs 1033 px)
- **More hotspots in TD**: TD children show more numerous but spatially distinct fixation clusters (10.86 vs 10.45)
- **Larger blob spread in TD**: Suggests more organised, socially-directed gaze

These differences, while subtle, are consistent with the literature and confirm that gaze heatmaps carry discriminative signal for ASD vs TD classification. Some very close facial images were dropped after EDA to reduce noise.

---

## Data Preprocessing Pipelines

All pipelines operate on heatmap images converted to HSI colour space. Each preprocessing operation was chosen to address a specific image quality challenge.

### Preprocessing Operations Pool

| Operation | Purpose |
|-----------|---------|
| **Bilateral Filter** | Edge-preserving smoothing; reduces noise while maintaining gaze region boundaries |
| **CLAHE** | Local contrast enhancement; improves visibility in low-contrast heatmap regions; clip limit prevents noise over-amplification |
| **Gaussian Blur** | Secondary spatial smoothing after bilateral filtering |
| **Min-Max Normalisation** | Scales intensity values to [0, 1] range |
| **Otsu Thresholding** | Global automatic binarization by minimising intra-class variance |
| **Adaptive Thresholding** | Local binarization effective under uneven lighting |
| **Morphological Operations** | Erosion, dilation, opening, closing — refines object boundaries |
| **Watershed Algorithm** | Region-based segmentation to separate overlapping fixation blobs |

### Pipeline 1 — Serial Pipeline (Cumulative)

Steps applied cumulatively in order:

```
Raw → Bilateral → +Gaussian → +CLAHE → +Binarize (Otsu) → +Adaptive Threshold → +Morphological → +Watershed
```

Each stage adds to all previous processing. Best stage: `bilateral + gaussian` at **80.77% accuracy**. Full 7-stage pipeline degrades to **65.38%**, demonstrating over-processing causes information loss.

### Pipeline 2 — Balanced Pipeline

Starts with contrast enhancement before smoothing:

```
Raw → CLAHE → +Bilateral → +Min-Max Norm → +Binarization
```

Best stage: `CLAHE + Bilateral` at **82.31% accuracy** with precision of 0.9375.

### Pipeline 3 — Best Overall Pipeline

Identical to Pipeline 2 but without the final binarization step, preserving continuous intensity information:

```
Raw → CLAHE → +Bilateral → +Min-Max Norm
```

Best stage: `CLAHE + Bilateral` at **83.08% accuracy** with F1=0.8136, Precision=0.9057.

---

## Model Architecture

The system uses a **two-stage deep learning pipeline**:

```
Input Images (Stimulus + ASD Heatmap + TD Heatmap)
        ↓
  HSI Preprocessing Pipeline
  (CLAHE → Gaussian → Min-Max Norm → Binarize)
        ↓
┌─────────────────────────────────────┐
│  Stage 1: GazePredictorUNet (M1)   │
│  U-Net + Squeeze-and-Excitation    │
│  Input:  [B, 3, 128, 128]          │
│  Output: [B, 2, 128, 128]          │
│  (ch0=ASD predicted, ch1=TD pred.) │
└─────────────────────────────────────┘
        ↓
  Overlay Construction:
  [actual_heatmap | M1_ASD_pred | actual × M1_ASD_pred]
        ↓
┌─────────────────────────────────────┐
│  Stage 2: OverlayClassifier (M2)   │
│  Residual CNN + Channel Attention  │
│  Input:  [B, 3, 128, 128]          │
│  Output: [B, 2] → ASD or TD       │
└─────────────────────────────────────┘
```

### Stage 1: GazePredictorUNet (Model 1)

A U-Net encoder-decoder augmented with Squeeze-and-Excitation (SE) attention blocks.

| Stage | Operation | Input Shape | Output Shape | Key Parameters |
|-------|-----------|-------------|--------------|----------------|
| Encoder Block 1 | Conv2d → BN → ReLU → SE → MaxPool | [B,3,128,128] | [B,48,64,64] | filters=48, kernel=3×3 |
| Encoder Block 2 | Conv2d → BN → ReLU → SE → MaxPool | [B,48,64,64] | [B,96,32,32] | filters=96 |
| Encoder Block 3 | Conv2d → BN → ReLU → SE → MaxPool | [B,96,32,32] | [B,192,16,16] | filters=192 |
| Encoder Block 4 | Conv2d → BN → ReLU → SE → MaxPool | [B,192,16,16] | [B,384,8,8] | filters=384 |
| Bottleneck | Conv2d → BN → ReLU → Dropout2d(0.2) | [B,384,8,8] | [B,768,8,8] | filters=768 |
| Decoder Blocks 4–1 | ConvTranspose2d → Cat(skip) → Conv2d | — | [B,48,128,128] | skip connections |
| Output | Conv2d (1×1) → Sigmoid | [B,48,128,128] | [B,2,128,128] | 2 channels: ASD + TD map |

**SE Block:** Globally average-pools each channel → two FC layers with sigmoid gate → recalibrates feature responses, focusing on diagnostically informative channels.

**Training Loss (Composite):**
```
L_M1 = MSE + 0.1 × KL_Divergence + 0.05 × (1 - Pearson r)
```
- MSE: per-pixel reconstruction error
- KL Divergence: distributional shape mismatch
- Pearson r: spatial correlation (most clinically meaningful)

### Stage 2: OverlayClassifier (Model 2)

A residual CNN with Channel Attention. The 3-channel overlay input is:
- **Channel 0**: Actual patient heatmap
- **Channel 1**: M1's predicted ASD region
- **Channel 2**: ch0 × ch1 (product — activates only where patient gaze coincides with predicted ASD region)

| Stage | Operation | Input Shape | Output Shape |
|-------|-----------|-------------|--------------|
| Residual Block 1 | Conv2d + Channel Attention + Skip | [B,3,128,128] | [B,64,64,64] |
| Residual Block 2 | Conv2d + Channel Attention + Skip | [B,64,64,64] | [B,128,32,32] |
| Residual Block 3 | Conv2d + Channel Attention + Skip | [B,128,32,32] | [B,256,16,16] |
| Residual Block 4 | Conv2d + Channel Attention + Skip | [B,256,16,16] | [B,256,8,8] |
| Global Avg Pool | AdaptiveAvgPool2d (4×4) | [B,256,8,8] | [B,256,4,4] |
| FC Layer 1 | Linear → BN → ReLU → Dropout(0.4) | [B,4096] | [B,512] |
| FC Output | Linear → BCE Loss | [B,512] | [B,2] |

**Training Loss:** Binary Cross-Entropy with label smoothing (ε=0.1) to prevent overconfidence on the small dataset.

---

## Experimental Results

### Evaluation Metrics

| Metric | Formula |
|--------|---------|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1-Score | 2 × (Precision × Recall) / (Precision + Recall) |
| Specificity | TN / (TN + FP) |

### Pipeline 1 Results

| Stage | Cumulative Steps | Acc (%) | F1 | Precision | Recall |
|-------|-----------------|---------|-----|-----------|--------|
| 0 | raw | 80.00 | 0.7797 | 0.8679 | 0.7077 |
| 1 | bilateral | 80.00 | 0.7719 | 0.8980 | 0.6769 |
| 2 | + gaussian | **80.77** | 0.7967 | 0.8448 | 0.7538 |
| 3 | + clahe | 67.69 | 0.6818 | 0.6716 | 0.6923 |
| 4 | + binarized | 70.77 | 0.6545 | 0.8000 | 0.5538 |
| 5 | + adaptive | 66.92 | 0.6767 | 0.6618 | 0.6923 |
| 6 | + morphological | 72.31 | 0.7231 | 0.7231 | 0.7231 |
| 7 | + watershed | 65.38 | 0.6565 | 0.6515 | 0.6615 |

### Pipeline 2 Results

| Stage | Cumulative Steps | Acc (%) | F1 | Precision | Recall |
|-------|-----------------|---------|-----|-----------|--------|
| 0 | raw | 77.69 | 0.7339 | 0.9091 | 0.6154 |
| 1 | clahe | 80.77 | 0.7967 | 0.8448 | 0.7538 |
| 2 | + bilateral | **82.31** | 0.7965 | **0.9375** | 0.6923 |
| 3 | + min_max_norm | 80.00 | 0.7833 | 0.8545 | 0.7231 |
| 4 | + binarized | 73.85 | 0.7018 | 0.8163 | 0.6154 |

### Pipeline 3 Results (Best Overall)

| Stage | Cumulative Steps | Acc (%) | F1 | Precision | Recall |
|-------|-----------------|---------|-----|-----------|--------|
| 0 | raw | 79.23 | 0.7805 | 0.8276 | 0.7385 |
| 1 | clahe | 82.31 | 0.8130 | 0.8621 | 0.7692 |
| 2 | + bilateral | **83.08** | **0.8136** | **0.9057** | 0.7385 |
| 3 | + min_max_norm | 79.23 | 0.7907 | 0.7969 | 0.7846 |

### Final Pipeline Comparison

| Pipeline | Steps Included | Accuracy (%) | F1-Score | Precision | Recall | Test Loss |
|----------|---------------|-------------|---------|-----------|--------|-----------|
| Pipeline 1 | Bilateral+Gaussian+CLAHE+Adaptive+Morphology+Watershed | 61.36 | 0.5854 | 0.6316 | 0.5455 | 0.6845 |
| Pipeline 2 | CLAHE+Bilateral+MinMaxNorm+Binarized | 73.85 | 0.7018 | 0.8163 | 0.6154 | 0.5809 |
| **Pipeline 3** | **CLAHE+Bilateral+MinMaxNorm** | **83.08** | **0.8136** | **0.9057** | 0.7846 | **0.4814** |

### Best Model Confusion Matrix (Pipeline 3 — CLAHE + Bilateral)

```
                 Pred: TD    Pred: ASD
   True: TD       60 (TN)      5 (FP)
   True: ASD      17 (FN)     48 (TP)

Accuracy  = (60+48)/130 = 83.08%
Precision = 48/(48+5)   = 0.9057
Recall    = 48/(48+17)  = 0.7385
F1-Score  = 0.8136
```

The **90.57% precision** is particularly important for a screening tool — it means very few TD children are falsely flagged as ASD, avoiding unnecessary alarm for families.

---

## File Structure

```
Minor_Project2/
│
├── README.md
│
├── data/
│   ├── ASD_Saliency_Dataset/          # Public dataset (Zenodo DOI: 10.5281/zenodo.2647418)
│   │   ├── images/                    # 300 stimulus images
│   │   ├── ASD_heatmaps/              # 300 ASD fixation heatmaps
│   │   └── TD_heatmaps/               # 300 TD fixation heatmaps
│   └── GazeRecorder_Dataset/          # Custom collected data (Google Drive)
│       └── *.png                      # Heatmap overlays per participant-image pair
│
├── notebooks/                         # Google Colab notebooks
│   ├── 01_DataLoading_RawImages.ipynb           # Load and display raw data
│   ├── 02_ASD_DataLoading_Preprocessing.ipynb   # HSI preprocessing for ASD images
│   ├── 03_ASD_code_RoughModels.ipynb            # Early model experiments
│   ├── 04_Without_DataAugmentation.ipynb        # First structured model (data leakage fixed; TestAcc=62.5%)
│   ├── 05_ASD_EDA_FeatureExtraction.ipynb       # EDA + feature analysis
│   └── [pipeline_variants]/                     # Other experimental variants
│
├── models/
│   ├── M1_GazePredictorUNet.py        # U-Net + SE Attention (Stage 1)
│   ├── M2_OverlayClassifier.py        # Residual CNN + Channel Attention (Stage 2)
│   └── saved/
│       ├── M1_pipeline3.pth           # Best M1 weights
│       └── M2_pipeline3.pth           # Best M2 weights
│
├── preprocessing/
│   ├── pipeline1_serial.py            # Bilateral→Gaussian→CLAHE→...→Watershed
│   ├── pipeline2_balanced.py          # CLAHE→Bilateral→MinMaxNorm→Binarize
│   ├── pipeline3_best.py              # CLAHE→Bilateral→MinMaxNorm (optimal)
│   └── hsi_utils.py                   # HSI colour space conversion utilities
│
├── results/
│   ├── pipeline1_results.csv
│   ├── pipeline2_results.csv
│   ├── pipeline3_results.csv
│   └── confusion_matrices/
│
├── reports/
│   ├── Final_Report_Autism.pdf        # Full project report
│   └── ASD1.pptx                      # Presentation slides
│
└── requirements.txt
```

---

## Data Flow Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│                        INPUT                                 │
│   ASD Saliency Dataset (600 heatmaps) + GazeRecorder data   │
└───────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────┐
│                  EDA & DATA CLEANING                         │
│   Compute 7 statistical features (entropy, blob size, etc.) │
│   Drop very close facial images (from EDA findings)         │
│   Verify ASD vs TD distributional differences               │
└───────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────┐
│              HSI PREPROCESSING PIPELINE                      │
│   RGB → HSI colour space conversion                          │
│   Apply pipeline (CLAHE → Bilateral → Min-Max Norm)         │
│   Applied to: stimulus images, ASD heatmaps, TD heatmaps    │
└───────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────┐
│           STAGE 1: GazePredictorUNet (M1)                   │
│   Input:  Preprocessed stimulus image [B,3,128,128]         │
│   U-Net Encoder (Conv→BN→ReLU→SE→MaxPool) × 4 stages       │
│   Bottleneck at 8×8 spatial resolution                       │
│   U-Net Decoder (ConvTranspose + skip connections) × 4      │
│   Output: [B,2,128,128] → predicted ASD map + TD map        │
│   Loss: MSE + 0.1×KL + 0.05×(1-Pearson r)                  │
└───────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────┐
│               OVERLAY CONSTRUCTION                           │
│   ch0 = actual patient heatmap                               │
│   ch1 = M1 predicted ASD region                              │
│   ch2 = ch0 × ch1 (focused discriminative signal)           │
│   Stack → [B, 3, 128, 128]                                   │
└───────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────┐
│           STAGE 2: OverlayClassifier (M2)                   │
│   Input:  3-channel overlay [B,3,128,128]                   │
│   Residual Blocks × 4 (Conv + Channel Attention + Skip)     │
│   Global Average Pooling → Flatten                           │
│   FC(4096→512) → Dropout(0.4) → FC(512→2)                  │
│   Output: Binary logits [B,2] → ASD (1) or TD (0)          │
│   Loss: Binary Cross-Entropy with label smoothing (ε=0.1)   │
└───────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────┐
│                       OUTPUT                                 │
│   Classification: ASD or TD                                  │
│   Confidence scores per class                                │
│   Best Result: 83.08% Acc | 0.9057 Prec | 0.8136 F1        │
└──────────────────────────────────────────────────────────────┘
```

---

## Key Findings

1. **CLAHE is essential** — Consistently improves performance across all pipelines; should always be the first preprocessing step.

2. **Order matters** — Bilateral filtering works best when applied *after* CLAHE, combining contrast enhancement with edge-preserving noise reduction.

3. **Less is more** — Minimal preprocessing (2 steps: CLAHE + Bilateral) outperformed complex 7-stage pipelines (61.36%). Over-processing destroys the spatial gaze features essential for classification.

4. **Binarization hurts** — Converting continuous heatmaps to binary masks removes the smooth intensity gradients that carry the most discriminative gaze information.

5. **Watershed and morphological ops are harmful** — They fragment fixation blobs in ways that confuse the downstream classifier.

6. **High precision is the right metric** — Precision of 90.57% means very few TD children are falsely flagged as ASD — critical for a screening tool to avoid unnecessarily alarming parents.

7. **Product channel is key** — The ch0 × ch1 channel in M2's overlay activates strongly only where actual gaze coincides with predicted ASD regions, providing the most focused discriminative signal.

---

## Future Work

1. **Adaptive Pipeline Selection** — ML model that automatically selects optimal preprocessing steps based on input image characteristics.

2. **Deep Learning-Based Preprocessing** — Replace manual preprocessing with CNN-based enhancement models (U-Net/Autoencoder) learned end-to-end.

3. **Hyperparameter Tuning** — Grid Search or Bayesian Optimisation for CLAHE clip limit, bilateral filter sigma, and other parameters.

4. **Dataset Generalisation** — Test on additional public ASD eye-tracking datasets for robustness across demographics and noise levels.

5. **Clinical Validation** — Prospective clinical trials with ASD-diagnosed children in Indian paediatric settings, validated against gold-standard clinical diagnosis.

6. **Multimodal Integration** — Incorporate sensory signal data (auditory processing, tactile sensitivity) alongside eye-gaze for a more comprehensive screening profile.

---

## Setup & Requirements

```bash
# Clone the repository
git clone https://github.com/[your-repo]/Minor_Project2.git
cd Minor_Project2

# Install dependencies
pip install -r requirements.txt

# Main dependencies
# torch, torchvision, opencv-python, numpy, matplotlib, scipy, scikit-learn, pillow
```

**Dataset Setup:**
1. Download the ASD Saliency Dataset from [Zenodo](https://doi.org/10.5281/zenodo.2647418) and place under `data/ASD_Saliency_Dataset/`
2. Custom GazeRecorder data available on Google Drive (see Colab notebooks for link)

**Run Preprocessing + Training:**
```bash
python preprocessing/pipeline3_best.py   # Apply optimal CLAHE+Bilateral pipeline
python models/M1_GazePredictorUNet.py    # Train Stage 1
python models/M2_OverlayClassifier.py    # Train Stage 2
```

---

## Acknowledgements

We sincerely thank **Mr. Junaid Ali Reshi** (Assistant Professor, ICAI, ZHCET, AMU) for his invaluable guidance throughout this project.

We are grateful to the autism community on Reddit (r/autism, r/AutisticAdults) for voluntarily participating in our custom eye-tracking data collection.

We acknowledge the creators of the [ASD Saliency Dataset](https://zenodo.org/record/2647418) and the [GazeRecorder](https://gazerecorder.com) platform.

---

## References

- [1] APA. *Diagnostic and Statistical Manual of Mental Disorders, Fifth Edition (DSM-5)*. 2013.
- [2] CDC. *Autism Spectrum Disorder Data & Statistics*. 2022.
- [5] Bhardwaj et al. "Unravelling the Spectrum: A Comprehensive Review of ASD in India," *Cureus*, 2024.
- [6] Arora et al. "Neurodevelopmental disorder in children aged 2–9 years," *PLOS Medicine*, 2018.
- [7] ASD Saliency Dataset. Zenodo DOI: 10.5281/zenodo.2647418.
- [8] Arapakis et al. "Enhancing Autism Detection Through Gaze Analysis," *Sensors*, 2023.
- [18] Ronneberger et al. "U-Net: Convolutional Networks for Biomedical Image Segmentation," *MICCAI*, 2015.
- [19] Hu et al. "Squeeze-and-Excitation Networks," *CVPR*, 2018.
- [20] Woo et al. "CBAM: Convolutional Block Attention Module," *ECCV*, 2018.
- [21] He et al. "Deep Residual Learning for Image Recognition," *CVPR*, 2016.

---

*This project was developed as Minor Project II at the Interdisciplinary Centre for Artificial Intelligence, ZHCET, AMU — April 2026.*
