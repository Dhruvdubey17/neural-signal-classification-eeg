#!/usr/bin/env bash
# Full pipeline: download -> features -> train -> evaluate -> export.
# Equivalent to `make run`, for environments without make.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"

if [ ! -x "$PYTHON" ]; then
    echo "no interpreter at $PYTHON - run 'make setup' first, or set PYTHON=..." >&2
    exit 1
fi

step() { printf '\n=== %s ===\n' "$1"; }

step "1/5 download and epoch (cached downloads are reused)"
"$PYTHON" -m src.data_loading

step "2/5 band-power features and fixed split"
"$PYTHON" -m src.features

step "3/5 train cnn, random forest and svm"
"$PYTHON" -m src.train

step "4/5 5-fold cross-validated comparison"
"$PYTHON" -m src.evaluate

step "5/5 export best model to onnx and verify parity"
"$PYTHON" -m src.export_onnx

printf '\ndone. see results/REPORT.md, results/model_comparison.csv and models/model.onnx\n'
