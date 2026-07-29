PYTHON ?= .venv/bin/python
PIP    ?= .venv/bin/pip
VENV   ?= .venv

EPOCHS   := data/processed/epochs.npz
FEATURES := data/processed/features.npz
SPLITS   := data/processed/splits.npz
COMPARE  := results/model_comparison.csv
ONNX     := models/model.onnx

.PHONY: all run setup data features train evaluate export test test-unit test-integration clean distclean

all: run

## run: full pipeline, download -> features -> train -> evaluate -> export
run: export

$(VENV):
	python3 -m venv $(VENV)

## setup: create the virtualenv and install pinned dependencies
setup: $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

## data: fetch the .edf files and build the epoch tensor (cached downloads)
data $(EPOCHS):
	$(PYTHON) -m src.data_loading

## features: Welch band powers plus the fixed train/val/test split
features $(FEATURES) $(SPLITS): $(EPOCHS)
	$(PYTHON) -m src.features

## train: fit all three models on the fixed split and save artefacts
train: $(FEATURES)
	$(PYTHON) -m src.train

## evaluate: 5-fold CV comparison, writes csv, png and REPORT.md
evaluate $(COMPARE): $(FEATURES)
	$(PYTHON) -m src.evaluate

## export: export the winning model to ONNX and verify inference parity
export $(ONNX): train $(COMPARE)
	$(PYTHON) -m src.export_onnx

## test: unit tests only (fast, no network)
test test-unit:
	$(PYTHON) -m pytest -v -m "not integration"

## test-integration: end-to-end pipeline over one subject
test-integration:
	$(PYTHON) -m pytest -v -m integration

## test-all: everything
test-all:
	$(PYTHON) -m pytest -v

## clean: drop derived artefacts but keep the downloaded .edf cache
clean:
	rm -rf data/processed/*.npz results/*.csv results/*.png results/*.json results/REPORT.md
	rm -rf models/*.onnx models/*.pt models/*.joblib .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

## distclean: also delete the raw download cache
distclean: clean
	rm -rf data/raw/MNE-eegbci-data
