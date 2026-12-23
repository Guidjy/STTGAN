# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

STTGAN (Semi-Supervised Tabular Transformer GAN) generates synthetic tabular data when few labels are available. The main dataset is CKD (chronic kidney disease progression). Synthetic data is judged by its *utility*: classifiers are trained on real + synthetic data and scored on a real test set that is never touched during selection. This is a research codebase, and most logs, CLI help and result column names are in Portuguese. Python 3.12, TensorFlow 2.x / Keras.

## Commands

Run everything from the repo root. Scripts use relative paths (`data/ckd/...`, `output/...`), and tests do `import train_optuna` / `import test_class` from the root.

```bash
pip install -r requirements.txt                 # all deps (use Python 3.12 for TensorFlow)
export CUDA_VISIBLE_DEVICES=""                  # CPU is fine/preferred

python3 preprocess/pre_ckd.py                                   # build splits + ckd_train_{10..100}.csv
python3 train_optuna.py --method pseudo_labeling --label-pct 10 # one Optuna scenario (50 trials)
python3 train_optuna.py --basic                                 # PL/FixMatch/FlexMatch × 10..100%
python3 train_optuna.py --method pseudo_labeling --label-pct 10 --seed 43 --output-dir output/seeds/seed_43
python3 train.py --method pseudo_labeling --label-pct 20 --seed 42
python3 test_class.py --method pseudo_labeling --label-pct 10 --repetitions 10 --seed 42
python3 test_class.py ... --synthetic-root output/seeds/seed_43 --output-root output/seeds/seed_43/classification
bash train_optuna.sh                                            # 10 seeds: train_optuna.py + test_class.py per seed
python3 test_class_trans.py ...                                 # FT-Transformer variant; reuses test_class as `base`
python3 pca.py; python3 overleaf.py                             # figures / LaTeX table

python3 -m pytest tests                                         # all tests
python3 -m pytest tests/test_flexmatch.py::FlexMatchStateTests::test_flexmatch_initializes_curriculum_state
```

There is no linter or build configuration.

## Data conventions

- Label column `CKD progression`. In training CSVs, **`-1` marks an unlabeled row**, and `0`/`1` are known labels. Continuous columns are `BMI, Hb, Alb, Cr, UPCR`. Every other feature is categorical.
- `pre_ckd.py` splits only the labeled rows into test (20%) and validation (12.5% of the remainder). The originally unlabeled rows all go to train. `ckd_train_{pct}.csv` hides labels per class with a fixed seed (42), so lower percentages are nested subsets of higher ones. Validation and test always have full labels.
- Protocol invariant (enforced in `test_class.py` and covered by `tests/test_test_class.py`): the synthetic proportion and the threshold are chosen by **validation** F1, with validation AUC as the tie-breaker. The test set must never influence selection, so don't introduce test-based model or epoch selection.

## Architecture

**`tgan/`: the model library.**
- `data.py`: `LabelAwarePreprocessor` wraps `Preprocessor`. Continuous columns use a mode-specific GMM normalization (`MultiModalNumberTransformer`, with optional skew correction). Categoricals are one-hot encoded. The label is separated out, and `metadata` describes each column's output shape for the generator heads.
- `model.py` (~2300 lines, the core):
  - `TransformerGenerator` maps noise plus a label to a transformer stack, then per-column `OutputHead`s (gumbel-softmax for categoricals).
  - `TGANDiscriminator` is an MLP with minibatch discrimination and **two heads**: `out_rf` (real/fake, WGAN-GP) and `out_cls` (2-class auxiliary classifier). The classifier head is what the semi-supervised methods train on unlabeled rows.
  - `TGANModel` is the user-facing class (`fit(df)`, `sample(n, label=None)`, `save/load`). `semi_supervised_method` selects `pseudo_labeling | fixmatch | flexmatch | c3_match | none`. Each method's hyperparameters are constructor kwargs with a method prefix (`pseudo_label_*`, `fixmatch_*`, `flexmatch_*`, `c3_*`). C3-Match is the most complex: an EMA/tabular teacher, soft-F1 and pairwise-AUC losses, and class-conditional MMD.
  - Custom Keras layers use `get_config/from_config` plus module-level deserialization metadata for save/load.
- `trainer.py` and `evaluation.py` are thin wrappers (distribution strategy, stat comparisons).

**Top-level pipeline scripts** (each one hardcodes its own copy of the dataset constants):
1. `train_optuna.py`: Optuna TPE search, `N_TRIALS=50`. `DATASET_CONFIGS` lists ckd/diabetes/cardiovascular/heart, but only `data/ckd` and `preprocess/pre_ckd.py` exist, and `ACTIVE_DATASET` is hardcoded. Batch mode re-invokes itself as a **subprocess per (method, pct)** (`--isolated-scenario`, hidden flags) to isolate TF memory. `objective()` is a large function with several generations of validation schemes (`v3`…`v9`, `c3_*` helpers, constraint functions). Look at which ones `objective` actually calls before editing. Writes `output/results/<method>/best_hyperparameters_<pct>.json` and `synthetic_data_<pct>.csv`. `--seed` and `--output-dir` are read at import time (module globals, function defaults), so `main()` re-execs the script with `STTGAN_SEED` / `STTGAN_OUTPUT_DIR` set, and the child processes inherit them. With `--output-dir`, everything goes into that folder, including `provenance/<run>/` (git commit, diff, pip freeze, copies and sha256 of the real splits). GAN weights are never saved (`save_checkpoints: False`).
2. `train.py` reads that JSON, retrains one model, and writes to `output/results/<method>/test/`.
3. `test_class.py` evaluates CatBoost (or `--classifier-suite transfer`: SVM/KNN/NB) with a `SelfTrainingClassifier`, over synthetic increments of 0–100% and N repetitions. The dataset comes from the `STTGAN_DATASET` env var (default `ckd`). It reads synthetic data from `DATASET_CONFIG["synthetic_root"]/<method>/synthetic_data_<pct>.csv`, which for ckd is `output/results/ckd/output/results/<method>`. That is **not** the directory the training scripts write to, so pass `--synthetic-root` (and `--output-root`) when running end-to-end. `test_class_trans.py` (FT-Transformer via `rtdl_revisiting_models`) imports `test_class` as `base`.
4. `pca.py`, `overleaf.py` and `analyze_feature_importance.py` read from fixed paths under `output/`.

`output/`, `output_optuna_*/`, model files (`*.keras`, `*.pt`) and `*.db` are gitignored.
