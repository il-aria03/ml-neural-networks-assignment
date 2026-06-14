# 🧠 Deep Learning with Neural Networks — Regression, Classification & Clustering

> *Three datasets. Three tasks. One framework: exploring how PCA and AutoEncoders shape neural network performance.*

This project is the second assignment for the **Machine Learning** course — Engineering in Computer Science and Artificial Intelligence, Sapienza University of Rome (A.Y. 2025/2026).

It covers three fundamental machine learning tasks — **regression**, **image classification**, and **unsupervised clustering** — each solved with three architectural variants: a standard neural network, a **PCA-based** pipeline, and an **AutoEncoder-based** pipeline. The goal is to compare how dimensionality reduction techniques affect model performance across different types of data and tasks.

---

## 📑 Table of Contents

- [Overview](#overview)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Task 1 — Regression (Abalone)](#task-1--regression-abalone)
- [Task 2 — Image Classification (RealWaste)](#task-2--image-classification-realwaste)
- [Task 3 — Clustering (Dry Bean)](#task-3--clustering-dry-bean)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Author](#author)

---

## Overview

Each of the three tasks follows the same experimental structure:

```
For each task:
├── Dataset analysis (EDA)
├── Preprocessing (standardisation, encoding, splitting)
├── Model A — Standard neural network (FNN or CNN)
├── Model B — PCA → neural network
├── Model C — AutoEncoder → neural network
└── Comparative evaluation
```

This structure allows a direct comparison of the impact of dimensionality reduction on accuracy, generalisation, and training efficiency.

---

## Datasets

| # | Dataset | Task | Instances | Features | Source |
|---|---|---|---|---|---|
| 1 | **Abalone** | Regression | 4,177 | 8 | [UCI](https://archive.ics.uci.edu/dataset/1/abalone) |
| 2 | **RealWaste** | Image Classification | ~4,752 images | — (64×64 RGB) | [UCI](https://archive.ics.uci.edu/dataset/908/realwaste) |
| 3 | **Dry Bean** | Clustering | 13,611 | 16 | [UCI](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) |

> ⚠️ **The datasets are not included in this repository.** Please download them manually from the UCI links above before running the notebook. See [How to Run](#how-to-run) for details.

---

## Project Structure

```
.
├── notebook-definitivo.ipynb   # Full notebook: all three tasks
├── report.pdf                  # Written report with methodology and results
└── README.md
```

The notebook is organised into three independent sections, one per task. Each section is self-contained and can be run separately after the datasets are placed in the correct location.

---

## Task 1 — Regression (Abalone)

**Goal:** Predict the age of an abalone from physical measurements. Age is defined as `Rings + 1.5` and is traditionally estimated by counting shell rings under a microscope — a costly and time-consuming process that machine learning can replace.

### Features

| Feature | Type | Description |
|---|---|---|
| `Sex` | Categorical (M/F/I) | Male, Female, Infant — one-hot encoded |
| `Length` | Continuous (mm) | Longest shell measurement |
| `Diameter` | Continuous (mm) | Perpendicular to length |
| `Height` | Continuous (mm) | With meat in shell |
| `Whole_weight` | Continuous (g) | Whole abalone |
| `Shucked_weight` | Continuous (g) | Weight of meat |
| `Viscera_weight` | Continuous (g) | Gut weight after bleeding |
| `Shell_weight` | Continuous (g) | After being dried |

### Models

| Model | Architecture | Input |
|---|---|---|
| **FNN Original** | Dense(64) → Dense(128) → Dense(64) → output · Dropout 30% · L2 reg | 10 standardised features |
| **FNN + PCA** | Dense(32) → Dense(64) → Dense(64) → Dense(32) → output | 6 PCA components |
| **FNN + AutoEncoder** | Encoder (32 → 6) → Decoder (6 → 32) · FNN trained on latent space | 6 AE latent features |

All models use **Adam (lr=0.001)**, **MSE loss**, **100 training epochs**, and a **20% validation split**.

### Evaluation Metrics
MAE · MSE · R² · Training time · Learning curves · Prediction error distribution

---

## Task 2 — Image Classification (RealWaste)

**Goal:** Classify images of real waste into different material categories (e.g. cardboard, glass, metal, plastic). This is a multi-class image classification task using convolutional neural networks.

### Dataset Setup

- Images resized to **64×64 pixels**
- Split: **75% train / 15% validation / 10% test** (stratified)
- Pixel values normalised to [0, 1] via `Rescaling(1./255)`
- Batch size: 32

### Models

| Model | Architecture | Input |
|---|---|---|
| **CNN Original** | Conv2D → MaxPool → Conv2D → MaxPool → GlobalAvgPool → Dense (softmax) | 64×64 RGB images |
| **CNN + PCA** | StandardScaler → PCA (128 components) → Conv1D → Dense (softmax) | 128 PCA components |
| **CNN + AutoEncoder** | Conv2D AE (encoder → latent dim 128) → Conv1D → Dense (softmax) | 128 AE latent features |

All models use **Adam**, **sparse categorical cross-entropy loss**, and **100 training epochs**.

### Evaluation
Accuracy · Precision · Recall · F1-Score · ROC-AUC (per class) · Confusion matrices · Learning curves

---

## Task 3 — Clustering (Dry Bean)

**Goal:** Discover natural groupings in the Dry Bean dataset using **unsupervised K-Means clustering**. Although the dataset has known class labels (7 bean varieties), labels are ignored during training and used only for post-hoc evaluation.

### Features
16 continuous geometric and shape features extracted from high-resolution images: `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `roundness`, `Compactness`, `ShapeFactor1–4`.

### Models

| Model | Dimensionality Reduction | Clustering |
|---|---|---|
| **K-Means Original** | None (16 standardised features) | K-Means |
| **K-Means + PCA** | PCA → 2 components | K-Means |
| **K-Means + AutoEncoder** | Dense AE (16 → 2 latent dim) | K-Means |

### Model Selection
The optimal number of clusters `k` is chosen for each variant by combining:
- **Elbow method** (SSE vs. k, range 2–15)
- **Silhouette score** (range 4–15)

### Evaluation
Silhouette score · Decision boundary plots (2D PCA space) · AutoEncoder reconstruction quality

---

## Requirements

- Python 3.8+
- TensorFlow / Keras 2.x
- scikit-learn
- numpy
- pandas
- matplotlib
- seaborn
- openpyxl *(for reading the Dry Bean `.xlsx` file)*

Install all dependencies with:

```bash
pip install tensorflow scikit-learn numpy pandas matplotlib seaborn openpyxl
```

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/ilaria-casolino/<repo-name>.git
cd <repo-name>
```

### 2. Download the datasets

Download each dataset manually from UCI and place the files as described below.

**Abalone** — [UCI link](https://archive.ics.uci.edu/dataset/1/abalone)
```
abalone.data      →  place in the root directory
```

**RealWaste** — [UCI link](https://archive.ics.uci.edu/dataset/908/realwaste)
```
RealWaste/        →  place the full folder in the root directory
├── Cardboard/
├── Food Organics/
├── Glass/
├── Metal/
├── Miscellaneous Trash/
├── Paper/
├── Plastic/
├── Textile Trash/
└── Vegetation/
```

**Dry Bean** — [UCI link](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
```
Dry_Bean_Dataset.xlsx   →  place in the root directory
```

### 3. Install dependencies

```bash
pip install tensorflow scikit-learn numpy pandas matplotlib seaborn openpyxl
```

### 4. Run the notebook

```bash
jupyter notebook notebook-definitivo.ipynb
```

> ⚠️ **Computational note:** Training CNNs on image data (Task 2) is significantly more intensive than the other tasks. Running on a GPU is recommended for the RealWaste section. The AutoEncoder training for the Dry Bean task (Task 3) requires the encoding dimension to be set to 2 for the visualisation of decision boundaries to work correctly.

---

## Author

**Ilaria Casolino** — [GitHub](https://github.com/ilaria-casolino)

Engineering in Computer Science and Artificial Intelligence
Sapienza University of Rome — A.Y. 2025/2026

---

*Datasets: UCI Machine Learning Repository — Abalone (1994) · RealWaste (2023) · Dry Bean (2020)*
