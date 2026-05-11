<div align="center">

# Quantum-ViT-LLM

**Quantum-Enhanced Vision Transformer with LLM Fusion for Explainable Medical Image Diagnosis**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange?logo=pytorch)
![PennyLane](https://img.shields.io/badge/PennyLane-0.35-blueviolet)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

*Mogulluri Karthikeya Venkata Raghava · Upendra Surya Narayana Jonnalagadda · Amritpal Singh*
*Lovely Professional University, Punjab, India*

</div>

---

## Overview

This repository contains the full implementation for the paper:

> **"Quantum-Enhanced Vision Transformer with LLM Fusion for Explainable Medical Image Diagnosis"**

We present a hybrid quantum-classical architecture that replaces classical modules in a multimodal ViT-LLM pipeline with 6-qubit PennyLane variational circuits. The model is benchmarked against a structurally identical classical baseline on the **Indiana University Chest X-Ray (IU X-Ray)** dataset.

---

## Results

| Model | Accuracy | Precision | Recall | F1 | AUC | Params | GPU (GB) |
|-------|:--------:|:---------:|:------:|:--:|:---:|:------:|:--------:|
| **Quantum-ViT-LLM** | **97.52%** | 97.49% | **98.57%** | **98.43%** | **96.65%** | 88.4M | 1.79 |
| Classical-ViT-LLM | 97.52% | 97.49% | 98.28% | 98.38% | 96.42% | 88.4M | 1.79 |

The quantum model achieves **competitive accuracy and superior recall** — critical for clinical use where missing a disease (false negative) is more costly than a false alarm.

---

## Architecture

```
Chest X-ray (224x224)                  Radiology Report (text)
      |                                          |
ViT-Small/16 (pretrained)            DistilBERT [CLS] token
      |                                          |
QuantumFeatureEncoder                            |
      |                                          |
   img_proj (256) ────────────────────────── txt_proj (256)
      |                                          |
      └──── QuantumCrossAttention ───────────────┘
      └──── QuantumGatedFusion ──────────────────┘
                     |
               fused (256)
                     |
             QuantumFusion
                     |
       QuantumPositionalEncoding
                     |
           QuantumAttention
                     |
            Linear(256 → 2)
                     |
            Normal / Abnormal
```

### Quantum modules (5 total)

| Module | Role | Replaces |
|--------|------|----------|
| `QuantumFeatureEncoder` | Encode ViT features through qubit space | Classical MLP encoder |
| `QuantumCrossAttention` | Cross-modal image ↔ text interaction | MultiheadAttention |
| `QuantumGatedFusion` | Sigmoid gate blending image and text | Learned sigmoid gate |
| `QuantumFusion` | Refine fused representation | MLP fusion |
| `QuantumAttention` | Self-attention via PauliZ expectation scores | MultiheadAttention |

Each quantum circuit: `AngleEmbedding` → `StronglyEntanglingLayers(n_layers=2)` → `PauliZ` expectation values. Backend: `lightning.qubit` (3–5× faster than `default.qubit`, identical results).

---

## Project Structure

```
quantum-vit-llm/
├── run.py                          # Entry point — trains and evaluates both models
├── requirements.txt
│
├── models/
│   ├── quantum_circuits.py         # PennyLane QNode definitions
│   ├── quantum_model.py            # QuantumModel (5 quantum modules)
│   └── classical_model.py         # ClassicalModel (identical structure, no quantum)
│
├── dataset/
│   ├── dataset.py                  # XrayDataset + load_data()
│   └── transforms.py              # ViT image preprocessing
│
├── training/
│   ├── config.py                   # Hyperparameters, paths, device
│   └── train.py                   # train_model(), evaluate(), run_benchmark()
│
├── explainability/
│   ├── gradcam.py                  # GradCAM heatmaps for chest X-rays
│   └── shap_explainer.py          # SHAP token attribution for radiology reports
│
├── utils/
│   └── metrics.py                 # Confusion matrix, ROC curve, loss plots
│
└── results/                        # Saved plots and CSV (git-ignored by default)
```

---

## Setup

### 1. Install dependencies

```bash
git clone https://github.com/UpendraSurya/quantum-vit-llm.git
cd quantum-vit-llm

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Get the dataset

Download the **Indiana University Chest X-Ray** dataset from Kaggle:
```
https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university
```

Update `DATA_DIR` in `training/config.py` to point to the downloaded folder.

On Kaggle, the default path is already set:
```
/kaggle/input/datasets/raddar/chest-xrays-indiana-university
```

---

## Usage

### Train both models and run explainability

```bash
python run.py
```

### Train quantum model only

```bash
python run.py --model quantum
```

### Train classical model only

```bash
python run.py --model classical
```

### Skip explainability (faster run)

```bash
python run.py --skip-explainability
```

### Custom dataset path

```bash
python run.py --data-dir /path/to/iu-xray
```

All outputs (confusion matrix, ROC curve, GradCAM PNG, SHAP HTML) are saved to `results/`.

---

## Explainability

### GradCAM — image attribution

Highlights which regions of the chest X-ray the model focuses on.
Applies GradCAM to the last ViT block's LayerNorm with a reshape transform
that converts ViT token sequences into 14×14 spatial heatmaps.

### SHAP — text attribution

Shows which words in the radiology report most influence the Abnormal prediction.
Uses `shap.maskers.Text` with the DistilBERT tokenizer for token-level attribution.

---

## Dataset

| Property | Value |
|----------|-------|
| Name | Indiana University Chest X-Ray |
| Samples | 7,466 (image + radiology report pairs) |
| Classes | Normal (0) / Abnormal (1) |
| Split | 80% train / 20% test (stratified) |
| Label source | `Problems` column — "normal" → 0, anything else → 1 |

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Quantum circuits | PennyLane 0.35, lightning.qubit |
| Image backbone | ViT-Small/16 via timm (pretrained ImageNet) |
| Text backbone | DistilBERT-base-uncased via HuggingFace |
| Training | PyTorch 2.0, Adam, CrossEntropyLoss |
| Explainability | pytorch-grad-cam, SHAP |
| Metrics | scikit-learn |

---

## Citation

```bibtex
@article{quantum_vit_llm_2026,
  title   = {Quantum-Enhanced Vision Transformer with LLM Fusion for Explainable Medical Image Diagnosis},
  author  = {Mogulluri, Karthikeya Venkata Raghava and Jonnalagadda, Upendra Surya Narayana and Singh, Amritpal},
  journal = {IEEE Conference},
  year    = {2026}
}
```

---

<div align="center">

Lovely Professional University · School of AI and Emerging Technologies

</div>
