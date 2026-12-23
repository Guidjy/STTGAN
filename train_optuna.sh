#!/usr/bin/env bash
# One synthetic dataset per seed (train_optuna.py), then the classifier on
# real + that dataset with the same seed (test_class.py).
# Everything for seed S ends up in output/seeds/seed_S/:
#   <method>/synthetic_data_<pct>.csv, <method>/best_hyperparameters_<pct>.json,
#   optuna_work/, provenance/ (git commit, pip freeze, real data used),
#   classification/<method>/ (classifier results)
#
# To reproduce one seed's classifier results, re-run only its test_class.py line.
set -euo pipefail

METHOD=${METHOD:-pseudo_labeling}
PCT=${PCT:-10}

for SEED in $(seq 42 51); do
  OUT=output/seeds/seed_$SEED
  python3 train_optuna.py --method "$METHOD" --label-pct "$PCT" --seed "$SEED" --output-dir "$OUT"
  python3 test_class.py --method "$METHOD" --label-pct "$PCT" --repetitions 1 --seed "$SEED" \
    --synthetic-root "$OUT" --output-root "$OUT/classification"
done
