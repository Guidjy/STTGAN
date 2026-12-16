<div align="center">

# STTGAN

**Semi-Supervised Tabular Transformer GAN**

Synthetic tabular data generation with GANs, Transformers and semi-supervised learning

[![Paper](https://img.shields.io/badge/Paper-ERAMIA--RS%202025-1f6feb)](https://sol.sbc.org.br/index.php/eramiars/article/view/39427)
[![DOI](https://img.shields.io/badge/DOI-10.5753%2Feramiars.2025.16622-blue)](https://doi.org/10.5753/eramiars.2025.16622)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)

**English** | [Português](README.pt-BR.md)

</div>

---

## Publication

This repository resulted in the publication of the paper (in Portuguese):

> **Integração de Redes Adversárias Generativas, Transformers e Aprendizado Semi-Supervisionado para Geração de Dados Tabulares Sintéticos**
> *(Integrating Generative Adversarial Networks, Transformers and Semi-Supervised Learning for Synthetic Tabular Data Generation)*
>
> Rafael A. Costa, Rafael C. Pregardier, Isabel C. Reinheimer, Carlos E. Poli-de-Figueiredo, Luis A. L. Silva
>
> *Proceedings of the 1st Regional School on Machine Learning and Artificial Intelligence of the South Region (ERAMIA-RS)*, Porto Alegre/RS, Brazilian Computer Society (SBC), 2025, pp. 244–247.
>
> [Paper](https://sol.sbc.org.br/index.php/eramiars/article/view/39427) · [DOI 10.5753/eramiars.2025.16622](https://doi.org/10.5753/eramiars.2025.16622)

## About

STTGAN generates synthetic tabular data when only a few labels are available.
It combines three ideas:

- a **GAN** to learn the distribution of the real data;
- a **Transformer** (attention) to model the relationships between columns;
- **semi-supervised learning** with **Pseudo-Labeling** to make use of
  unlabeled records.

The focus is clinical data, in particular chronic kidney disease (CKD)
progression. The utility of the generated data is measured by training
classifiers on real plus synthetic data and evaluating them on a real test set.

## Repository structure

```text
STTGAN/
├── tgan/                 # STTGAN model, data handling, training and evaluation
├── preprocess/           # preprocessing and train/validation/test splits
├── data/ckd/             # chronic kidney disease (CKD) dataset and splits
├── tests/                # unit tests
├── train_optuna.py       # hyperparameter search with Optuna
├── train.py              # retrains the best model found
├── test_class.py         # utility evaluation (CatBoost / FT-Transformer)
├── analyze_feature_importance.py
├── pca.py                # PCA projections of real and synthetic data
└── overleaf.py           # builds the LaTeX results table
```

## Installation

```bash
git clone https://github.com/Rafalvesc/STTGAN.git
cd STTGAN
python3 -m venv venv
source venv/bin/activate
pip install tensorflow scikit-learn pandas numpy catboost matplotlib seaborn boruta
pip install -r requirements-fttransformer.txt
```

Training runs well on CPU. To force CPU usage:

```bash
export CUDA_VISIBLE_DEVICES=""
```

## Usage

### 1. Preprocessing

Builds the training, validation and test sets and the labeled fractions
from 10% to 100%:

```bash
python3 preprocess/pre_ckd.py
```

### 2. Hyperparameter search

```bash
# a single labeled-data percentage
python3 train_optuna.py --method pseudo_labeling --label-pct 10

# all percentages, from 10% to 100%
python3 train_optuna.py --method pseudo_labeling
```

### 3. Retraining the best model

```bash
python3 train.py --method pseudo_labeling --label-pct 20 --seed 42
```

### 4. Utility evaluation

```bash
# a single labeled-data percentage
python3 test_class.py --method pseudo_labeling --label-pct 10 --repetitions 10 --seed 42

# all percentages
python3 test_class.py --method pseudo_labeling --repetitions 10 --seed 42
```

The proportion of synthetic data is selected by validation F1, with validation
AUC as the tie-breaker. The test set takes no part in this choice.

### 5. Figures and tables

```bash
python3 pca.py        # PCA projections
python3 overleaf.py   # LaTeX table
```

Results are written to `output/`, which is not versioned.

## Tests

```bash
python3 -m pytest tests
```

## Citation

```bibtex
@inproceedings{costa2025sttgan,
  title     = {Integração de Redes Adversárias Generativas, Transformers e Aprendizado Semi-Supervisionado para Geração de Dados Tabulares Sintéticos},
  author    = {Costa, Rafael A. and Pregardier, Rafael C. and Reinheimer, Isabel C. and Poli-de-Figueiredo, Carlos E. and Silva, Luis A. L.},
  booktitle = {Anais da I Escola Regional de Aprendizado de Máquina e Inteligência Artificial da Região Sul (ERAMIA-RS)},
  address   = {Porto Alegre, RS},
  publisher = {Sociedade Brasileira de Computação},
  year      = {2025},
  pages     = {244--247},
  doi       = {10.5753/eramiars.2025.16622}
}
```
