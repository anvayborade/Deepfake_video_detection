# Deepfake Video Detection Pipeline

An end-to-end PyTorch pipeline for binary deepfake video detection using **RGB face crops + FFT frequency features**, **pretrained image backbones**, **temporal Transformer modeling**, and **logit-level ensembling**.

This project is designed for practical experimentation on labeled `real/` and `fake/` videos. It includes dataset indexing, cleaning, grouped train/validation/test splitting, InsightFace-based face-crop caching, model training, validation with ROC-AUC and threshold calibration, ensemble evaluation, and a one-batch overfit debug mode.

---

## Highlights

- **End-to-end video pipeline** from raw videos to trained deepfake detector
- **Dual-stream modeling** using:
  - RGB face crops
  - FFT magnitude images for frequency-domain artifacts
- **Pretrained backbones**:
  - EfficientNet-B0 / B1 / B2
  - ConvNeXt-Tiny
- **Temporal Transformer encoder** over sampled frame-level features
- **Attention pooling** to emphasize artifact-rich frames
- **InsightFace caching** for better face crops, especially in small or wide shots
- **Multi-clip validation** for more stable evaluation
- **Logit-averaging ensemble validation** across two checkpoints
- **Best-threshold selection by F1** with confusion matrix and classification report
- **Gated RGB–FFT fusion** so the FFT branch does not dominate training too early
- **FFT warmup option** to freeze FFT features during early epochs
- **Debug overfit mode** to quickly verify whether the model can learn on a single batch

---

## Problem Setup

The pipeline expects a binary dataset organized as:

```text
data_root/
  real/
    *.mp4
  fake/
    *.mp4
```

The goal is to classify each video as either:

- `REAL (0)`
- `FAKE (1)`

The training and evaluation logic is **video-level**, while the model itself operates on **sampled face crops from multiple frames** per video.

---

## Model Overview

### 1. Face-Crop Caching
Raw videos are first converted into cached face crops using **InsightFace**. If face detection fails, the pipeline falls back to a center square crop.

Each cached folder is labeled explicitly:

```text
REAL_<video_name>
FAKE_<video_name>
```

This avoids ambiguity and keeps the cache split-safe.

### 2. Dual-Stream Input
For each sampled frame, the pipeline builds two inputs:

- **RGB image**: captures semantic facial content and visual artifacts
- **FFT magnitude image**: captures frequency-domain anomalies often associated with synthesis and compression artifacts

### 3. Feature Extraction
The RGB stream uses a pretrained visual backbone:

- `efficientnet_b0`
- `efficientnet_b1`
- `efficientnet_b2`
- `convnext_tiny`

The FFT stream uses a lightweight CNN encoder.

### 4. Gated Fusion
The two streams are fused using a **gated fusion mechanism**:

```text
z = z_rgb + gate(z_rgb) * z_fft
```

This helps prevent the FFT branch from overwhelming the RGB branch early in training.

### 5. Temporal Modeling
Frame-level fused features are passed through a **Transformer encoder** to capture temporal inconsistencies across the clip.

### 6. Attention Pooling + Classification
An attention layer learns which frames are most informative, then pools them into a single video representation for final binary classification.

---

## Pipeline Stages

### `env_check`
Checks FFmpeg, Torch, CUDA, GPU, OpenCV, and Torchvision setup.

### `build_index_folders`
Scans `real/` and `fake/` folders and builds an index CSV.

### `clean_index`
Removes unreadable or low-quality videos based on frame availability and minimum frame count.

### `split`
Creates grouped train/validation/test splits so videos remain isolated across splits.

### `cache_faces`
Extracts and stores face crops for faster downstream training.

### `train`
Trains a dual-stream RGB+FFT model with temporal Transformer modeling.

### `validate`
Evaluates a single checkpoint on the validation set, with optional:

- ROC-AUC
- best-threshold selection by F1
- confusion matrix
- classification report

### `ensemble_validate`
Loads two checkpoints and evaluates the average of their logits.

### `debug_overfit_one_batch`
Sanity-check mode to confirm that the training loop can overfit a single batch.

---

## Installation

Install the main dependencies:

```bash
pip install numpy pandas scikit-learn tqdm opencv-python pillow albumentations torch torchvision
```

For face detection, install InsightFace and an ONNX runtime backend:

```bash
pip install insightface
pip install onnxruntime-gpu
```

If GPU ONNX is unavailable, you can use:

```bash
pip install onnxruntime
```

---

## Repository Structure

A typical working layout may look like this:

```text
project/
│
├── deepfake_pipeline.py
├── data/
│   ├── real/
│   └── fake/
├── splits/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── cache_faces/
│   ├── REAL_video1/
│   ├── FAKE_video2/
│   └── ...
├── checkpoints/
│   ├── best.pt
│   └── last.pt
└── README.md
```

---

## Full Workflow

### 1. Environment check

```bash
python deepfake_pipeline.py env_check
```

### 2. Build video index

```bash
python deepfake_pipeline.py build_index_folders \
  --data_root data \
  --index_csv index.csv
```

### 3. Clean the index

```bash
python deepfake_pipeline.py clean_index \
  --index_csv index.csv \
  --clean_csv index_clean.csv \
  --min_frames 64 \
  --sample_k 10
```

### 4. Create train/val/test splits

```bash
python deepfake_pipeline.py split \
  --index_csv index_clean.csv \
  --splits_dir splits \
  --val_ratio 0.1 \
  --test_ratio 0.1 \
  --seed 42
```

### 5. Cache face crops for each split

```bash
python deepfake_pipeline.py cache_faces \
  --split_csv splits/train.csv \
  --cache_dir cache_faces \
  --frames_per_video 48 \
  --img_size 224
```

Repeat for validation and test splits if needed.

---

## Training

### Example: EfficientNet-B2 model

```bash
python deepfake_pipeline.py train \
  --train_csv splits/train.csv \
  --val_csv splits/val.csv \
  --cache_dir cache_faces \
  --ckpt_dir checkpoints_effb2 \
  --backbone efficientnet_b2 \
  --frames 16 \
  --img_size 224 \
  --batch_size 6 \
  --epochs 15 \
  --lr 2e-4 \
  --weight_decay 0.02 \
  --tf_layers 2 \
  --tf_heads 8 \
  --d_model 768 \
  --fft_dim 256 \
  --dropout 0.35 \
  --fft_gate_init -2.5 \
  --fft_warmup_epochs 1 \
  --val_clips 1 \
  --workers 4
```

### Example: ConvNeXt-Tiny model

```bash
python deepfake_pipeline.py train \
  --train_csv splits/train.csv \
  --val_csv splits/val.csv \
  --cache_dir cache_faces \
  --ckpt_dir checkpoints_convnext \
  --backbone convnext_tiny \
  --frames 16 \
  --img_size 224 \
  --batch_size 6 \
  --epochs 15
```

---

## Validation

### Single-checkpoint validation

```bash
python deepfake_pipeline.py validate \
  --val_csv splits/val.csv \
  --cache_dir cache_faces \
  --ckpt checkpoints_effb2/best.pt \
  --backbone efficientnet_b2 \
  --frames 16 \
  --img_size 224 \
  --batch_size 6 \
  --val_clips 9 \
  --report_auc \
  --report_best_thr
```

This can report:

- validation accuracy
- ROC-AUC
- mean predicted fake probability
- percentage predicted fake at threshold 0.5
- best threshold by F1
- confusion matrix
- classification report

---

## Ensemble Validation

The pipeline can average logits from two different checkpoints, such as an EfficientNet-B2 model and a ConvNeXt-Tiny model.

```bash
python deepfake_pipeline.py ensemble_validate \
  --val_csv splits/val.csv \
  --cache_dir cache_faces \
  --ckpt_a checkpoints_effb2/best.pt \
  --ckpt_b checkpoints_convnext/best.pt \
  --backbone_a efficientnet_b2 \
  --backbone_b convnext_tiny \
  --frames 16 \
  --img_size 224 \
  --batch_size 6 \
  --val_clips 9 \
  --report_auc
```

---

## Debugging / Sanity Check

To verify that the model and optimization loop are wired correctly, run:

```bash
python deepfake_pipeline.py debug_overfit_one_batch \
  --train_csv splits/train.csv \
  --cache_dir cache_faces \
  --backbone convnext_tiny \
  --batch_size 4 \
  --debug_steps 50
```

If the pipeline is working correctly, the loss should decrease substantially on that one batch.

---

## Important Training Details

- **Optimizer:** AdamW
- **Scheduler:** CosineAnnealingLR
- **Loss:** BCEWithLogitsLoss
- **Class imbalance support:** automatic or manual `pos_weight`
- **Mixed precision:** enabled by default on CUDA, can be disabled with `--no_amp`
- **Validation strategy:** supports single-clip or multi-clip averaging
- **Performance tweaks:** pinned memory, persistent workers, channels-last memory format on CUDA

---

## Key CLI Options

### Backbone selection

```text
--backbone efficientnet_b0 | efficientnet_b1 | efficientnet_b2 | convnext_tiny
```

### FFT stabilization

```text
--fft_gate_init       Initial gate bias for FFT fusion
--fft_warmup_epochs   Freeze FFT encoder/projector for early epochs
```

### Evaluation

```text
--report_auc          Report ROC-AUC
--report_best_thr     Search best threshold by F1 and print diagnostics
--val_clips           Number of validation samplings to average
```

### Imbalance handling

```text
--pos_weight          Manual BCE positive-class weighting; 0 enables auto mode
```

---

## Example Results

On a constrained dataset, the project achieved approximately:

- **~0.87 ROC-AUC**
- **~82.5% validation accuracy** under multi-clip evaluation

These numbers will vary depending on the dataset, split strategy, preprocessing quality, face-detection success rate, and chosen backbone/ensemble.

---

## Why RGB + FFT?

Deepfake artifacts can appear in two complementary forms:

- **Spatial / semantic cues** captured by RGB features
- **Frequency-domain irregularities** captured by FFT magnitude images

The dual-stream design aims to combine both while using **gated fusion** to prevent unstable training dynamics.

---

## Limitations

- Performance depends heavily on the quality of face detection and cached crops
- FFT features can destabilize learning if fused too aggressively
- Results may vary significantly across datasets and compression settings
- The current code targets binary classification only (`real` vs `fake`)
- Validation metrics are video-level and only as good as the split quality and dataset labeling

---

## Future Improvements

- Support for more advanced temporal models
- Stronger augmentation for compression and codec artifacts
- Hard-negative mining
- Better calibration and test-time augmentation
- Explainability tools for frame importance visualization
- Support for more than two ensemble members
- Test-set evaluation and export utilities

---

## Author Note

This project was built as a hands-on exploration of deepfake video detection with a focus on:

- practical data preparation
- robust face-crop extraction
- dual-stream RGB + frequency modeling
- temporal reasoning across frames
- evaluation beyond simple accuracy

It is intended both as a research-style prototype and as a reusable foundation for further deepfake detection experiments.
