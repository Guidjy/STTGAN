<div align="center">

# STTGAN

**Semi-Supervised Tabular Transformer GAN**

Geração de dados tabulares sintéticos com GANs, Transformers e aprendizado semi-supervisionado

[![Artigo](https://img.shields.io/badge/Artigo-ERAMIA--RS%202025-1f6feb)](https://sol.sbc.org.br/index.php/eramiars/article/view/39427)
[![DOI](https://img.shields.io/badge/DOI-10.5753%2Feramiars.2025.16622-blue)](https://doi.org/10.5753/eramiars.2025.16622)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)

[English](README.md) | **Português**

</div>

---

## Publicação

Este repositório resultou na publicação do artigo:

> **Integração de Redes Adversárias Generativas, Transformers e Aprendizado Semi-Supervisionado para Geração de Dados Tabulares Sintéticos**
>
> Rafael A. Costa, Rafael C. Pregardier, Isabel C. Reinheimer, Carlos E. Poli-de-Figueiredo, Luis A. L. Silva
>
> *Anais da I Escola Regional de Aprendizado de Máquina e Inteligência Artificial da Região Sul (ERAMIA-RS)*, Porto Alegre/RS, SBC, 2025, p. 244–247.
>
> [Artigo](https://sol.sbc.org.br/index.php/eramiars/article/view/39427) · [DOI 10.5753/eramiars.2025.16622](https://doi.org/10.5753/eramiars.2025.16622)

## Sobre

A STTGAN gera dados tabulares sintéticos quando há poucos rótulos disponíveis.
Ela combina três ideias:

- **GAN** para aprender a distribuição dos dados reais;
- **Transformer** (atenção) para modelar as relações entre as colunas;
- **Aprendizado semi-supervisionado** com **Pseudo-Labeling** para aproveitar
  os registros sem rótulo.

O foco são dados clínicos, em especial a progressão da doença renal crônica
(CKD). A utilidade dos dados gerados é medida treinando classificadores com
dados reais e sintéticos e avaliando-os em um conjunto de teste real.

## Estrutura

```text
STTGAN/
├── tgan/                 # modelo STTGAN, dados, treinamento e avaliação
├── preprocess/           # pré-processamento e divisões de treino, validação e teste
├── data/ckd/             # base de doença renal crônica (CKD) e divisões
├── tests/                # testes unitários
├── train_optuna.py       # busca de hiperparâmetros com Optuna
├── train.py              # retreina o melhor modelo encontrado
├── test_class.py         # avaliação de utilidade (CatBoost / FT-Transformer)
├── analyze_feature_importance.py
├── pca.py                # projeções PCA dos dados reais e sintéticos
└── overleaf.py           # gera a tabela LaTeX de resultados
```

## Instalação

```bash
git clone https://github.com/Rafalvesc/STTGAN.git
cd STTGAN
python3 -m venv venv
source venv/bin/activate
pip install tensorflow scikit-learn pandas numpy catboost matplotlib seaborn boruta
pip install -r requirements-fttransformer.txt
```

O treinamento roda bem em CPU. Para forçar o uso da CPU:

```bash
export CUDA_VISIBLE_DEVICES=""
```

## Como usar

### 1. Pré-processamento

Cria os conjuntos de treino, validação e teste e as frações rotuladas
de 10% a 100%:

```bash
python3 preprocess/pre_ckd.py
```

### 2. Busca de hiperparâmetros

```bash
# um percentual de dados rotulados
python3 train_optuna.py --method pseudo_labeling --label-pct 10

# todos os percentuais, de 10% a 100%
python3 train_optuna.py --method pseudo_labeling
```

### 3. Retreino do melhor modelo

```bash
python3 train.py --method pseudo_labeling --label-pct 20 --seed 42
```

### 4. Avaliação de utilidade

```bash
# um percentual de dados rotulados
python3 test_class.py --method pseudo_labeling --label-pct 10 --repetitions 10 --seed 42

# todos os percentuais
python3 test_class.py --method pseudo_labeling --repetitions 10 --seed 42
```

A proporção de dados sintéticos é escolhida pelo F1 de validação, com AUC de
validação como desempate. O conjunto de teste não participa da escolha.

### 5. Figuras e tabelas

```bash
python3 pca.py        # projeções PCA
python3 overleaf.py   # tabela LaTeX
```

Os resultados são gravados em `output/`, que não é versionada.

## Testes

```bash
python3 -m pytest tests
```

## Como citar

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
