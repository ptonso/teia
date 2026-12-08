#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

python prepare/tabular_cls.py data/tabular-cls
python prepare/tabular_cls_folds.py data/tabular-cls ${FOLDS:-5}

teia train \
  task=tabular-cls \
  project=demo \
  experiment=cv-linear-probe \
  run_name=tabular-cls \
  epochs=${EPOCHS:-20} \
  data_root=data/tabular-cls \
  folds=folds.csv \
  runtime.n_runs=${RUNS:-1} \
  "$@"
