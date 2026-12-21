# Dogs vs. Cats — CNN Binary Classification

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

A convolutional neural network (CNN) built from scratch in **TensorFlow / Keras** for binary image classification on the **Kaggle Dogs vs. Cats** dataset, comparing a baseline CNN against a regularized model with **Data Augmentation** and **Dropout**.

---

## Architecture & Regularization

- **Input:** `180 × 180 × 3` RGB images rescaled to `[0, 1]`
- **Backbone:** 5 convolutional blocks (`32 → 64 → 128 → 256 → 512` filters, `3×3` kernels, ReLU, `2×2` MaxPooling)
- **Classifier Head:** `GlobalAveragePooling2D` → `Dropout(0.5)` → `Dense(1, activation="sigmoid")`
- **Data Augmentation (training only):**
  - `RandomFlip("horizontal")`
  - `RandomRotation(0.1)`
  - `RandomZoom(0.2)`
- **Optimization:** `Adam`, `binary_crossentropy`, `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)`, and `ModelCheckpoint`.

---

## Results (`reports/`)

| Experiment | Epochs Trained | Best Val Accuracy | Best Val Loss | Saved Model |
| :--- | :---: | :---: | :---: | :--- |
| Baseline CNN (no augmentation) | 10 | **67.20%** | 0.6159 | `models/cats_vs_dogs.keras` |
| Augmented CNN + `Dropout(0.5)` | 72 (early stop) | **85.10%** | **0.3701** | `models/cats_vs_dogs_augmented.keras` |

Adding online data augmentation and dropout increased validation accuracy by **+17.9 percentage points** while cutting validation loss from `0.6159` to `0.3701`.

### Training Curves

| Baseline | Augmented + Dropout |
| :---: | :---: |
| ![Baseline curves](plots/Figure_1.png) | ![Augmented curves](plots/Figure_2.png) |

---

## Repository Structure

```text
dogs_cats_cv/
├── download.py    # Downloads dataset via kagglehub
├── data.py        # tf.data image pipeline (180×180, batch size 32, prefetching)
├── model.py       # Baseline 5-block CNN definition
├── train.py       # Augmented CNN training loop, checkpointing & JSON history export
├── predict.py     # Single-image inference script
├── plot.py        # Plots accuracy & loss curves from reports/*.json
├── models/        # Trained .keras checkpoints
├── reports/       # Training histories (history.json, history_augmented.json)
└── plots/         # Saved training/validation curve plots
```

---

## Getting Started

```bash
# Install dependencies (using uv)
uv sync

# Download dataset
uv run python download.py

# Train the augmented CNN
uv run python train.py

# Plot training curves
uv run python plot.py
```
