# Motor imagery classification from EEG

Four-class motor imagery decoding on the PhysioNet EEG Motor Movement/Imagery
dataset, comparing a 1D convolutional network on raw multichannel windows
against Random Forest and RBF-SVM baselines on hand-crafted band-power
features. The winning model is exported to ONNX and verified against its
native predictions.

Classes: `left_fist`, `right_fist`, `both_fists`, `both_feet` (chance = 0.25).

## Result

5-fold stratified CV over 900 epochs from 10 subjects (chance = 0.250):

| Model | Trial-level macro-F1 | Subject-held-out macro-F1 |
|---|---|---|
| SVM (RBF) on band power | **0.551 ± 0.024** | 0.237 ± 0.027 |
| 1D CNN on raw epochs | 0.482 ± 0.027 | **0.279 ± 0.048** |
| Random Forest on band power | 0.450 ± 0.014 | 0.211 ± 0.039 |

**No — the CNN does not beat the classical baselines**, in the setting people
usually quote. The RBF SVM on hand-crafted band power wins by 0.069 macro-F1.

The reason is that band power is not a neutral feature set: it hard-codes the
mu/beta sensorimotor prior the task actually turns on. The CNN has to learn
that prior from ~900 labelled epochs, and everything that made it work —
spatial mixing, depthwise band-pass-like kernels, log-power pooling — moves it
*towards* the baseline's representation rather than past it.

The ranking reverses when whole subjects are held out, where the CNN leads and
degrades least. Band-power columns are indexed by electrode, and per-electrode
resting power varies several-fold across people; the CNN's learned spatial
combinations plus per-epoch standardisation transfer better. All
subject-independent numbers sit near chance though, so treat that as a
directional finding about representations, not a working cross-subject
decoder. Full discussion in [`results/REPORT.md`](results/REPORT.md).

## Quick start

```bash
make setup      # virtualenv + pinned dependencies
make run        # download -> features -> train -> evaluate -> export
make test       # unit tests (fast, no network)
```

`make run` is idempotent: `.edf` files already in `data/raw/` are never
re-downloaded. `scripts/run_all.sh` does the same thing without `make`.

Outputs:

| Path | What |
|---|---|
| `results/model_comparison.csv` | 5-fold CV accuracy and macro-F1 per model, both fold schemes |
| `results/model_comparison.png` | bar chart with fold standard deviation |
| `results/REPORT.md` | findings, per-class metrics, confusion matrices, discussion |
| `results/cv_results.json` | full per-fold scores |
| `results/onnx_parity.json` | native-vs-ONNX agreement report |
| `models/model.onnx` | the exported winner |

## Pipeline

```
data_loading.py   .edf -> notch -> 1-40 Hz band-pass -> common average
                  -> cue-locked epochs        -> data/processed/epochs.npz
features.py       Welch PSD -> log band power  -> data/processed/features.npz
                  fixed stratified 60/20/20    -> data/processed/splits.npz
train.py          fit all three on the fixed split -> models/
evaluate.py       5-fold CV on identical folds -> results/
export_onnx.py    best model -> models/model.onnx + parity check
```

Subjects, runs, filters, bands and the epoch window all live in
`src/config.py`; every stage reads from there, so the band-power table and the
raw epoch tensor always describe the same recordings. Dataset details are in
[`data/README.md`](data/README.md).

## Models

**1D CNN** (PyTorch) — two stacked `Conv1d` + `BatchNorm1d` blocks, global
pooling, dropout, dense head. Trained with AdamW and early stopping on
validation loss. 4.1k parameters.

- **Spatial block**: `Conv1d(64, 32, kernel_size=1)` mixes the electrodes into
  32 components — the learned analogue of CSP.
- **Temporal block**: depthwise `Conv1d(32, 64, kernel_size=25, groups=32)`,
  two band-pass-like filters per component. Kernel 25 at 160 Hz spans ~156 ms,
  enough to resolve a mu/beta cycle.
- **Global pooling**: `log(mean(x²))` over time — the log band power of each
  feature map.
- **Head**: dropout, then a linear classifier.

Two design choices matter more than depth here, and both are enforced by tests:

*Both convolution stages stay linear* (batch norm, no rectifier). A spatial
filter for oscillatory power is a signed weighted sum of electrodes and a
band-pass is a signed FIR kernel; a rectifier between them destroys the
cancellation both rely on. The squaring inside the pooling layer supplies the
non-linearity. Inserting an ELU collapses the validation-loss minimum onto
epoch 3.

*Capacity is the binding constraint.* An earlier version with a dense
`Conv1d` over all 64 channels (128k parameters) drove training accuracy to
0.79 while validation sat at 0.34, and validation loss diverged from the first
epoch — early stopping then returned an untrained network at chance. The
spatial/temporal factorisation is what makes the model fit ~900 epochs at all.

Per-epoch, per-channel standardisation happens *inside* `forward`, so the
exported ONNX graph takes raw volts and there is no train/serve skew from a
separate scaler.

**Random Forest** — 500 trees on the 320-column band-power table,
`max_features="sqrt"` to decorrelate trees across highly correlated channels.
No scaler: trees split on thresholds.

**SVM (RBF)** — `StandardScaler` + `SVC(kernel="rbf")` in a `Pipeline`, so
fold-local scaling statistics are used and the test fold is never seen during
fitting.

### Why PyTorch only

The CNN is implemented once, in PyTorch. Building a second TensorFlow copy
would double the surface area to maintain and test while answering no question
the comparison poses — the interesting axis here is *learned representation vs.
hand-crafted band power*, not framework choice. `torch.onnx.export` also gives
a single, well-trodden path to the ONNX artefact.

## Features

Welch PSD (1 s segments, ~1 Hz resolution) per channel per epoch, integrated
with the trapezoid rule over five bands so the result is independent of the
frequency resolution:

| Band | Hz |
|---|---|
| delta | 1-4 |
| theta | 4-8 |
| alpha (mu) | 8-13 |
| beta | 13-30 |
| low gamma | 30-40 |

64 channels x 5 bands = **320 features**. Powers are log-scaled: EEG band power
is roughly log-normal and spans orders of magnitude, and the log brings it
close enough to Gaussian for the RBF kernel's isotropic distance to be
meaningful.

Low gamma stops at 40 Hz rather than the more usual 45 Hz because that is where
the band-pass corner sits — anything above it is filter roll-off, not signal.

## Evaluation

5-fold stratified cross-validation. Fold indices are generated once and handed
to all three models, so differences reflect the model rather than a luckier
partition. Two schemes are reported:

- **trial-level** (`StratifiedKFold`) — trials from a subject appear in both
  train and test. This is the subject-dependent, calibrated-BCI setting, and it
  is the headline number.
- **subject-level** (`StratifiedGroupKFold` on subject id) — no subject is ever
  in train and test at once. Harder, and the number that matters if the model
  must work on someone it has never seen.

Both are in `results/model_comparison.csv`; the gap between them is discussed
in `results/REPORT.md`.

## ONNX export

`src/export_onnx.py` reads the winner from `results/model_comparison.csv`
rather than hard-coding it, then exports via `torch.onnx.export` (CNN) or
`skl2onnx` (classical) and runs the held-out test set through an
`onnxruntime` session. Labels must match the native model **exactly**; CNN
logits must additionally agree within `1e-4`. A mismatch raises, so a broken
export cannot pass silently.

The graph has a dynamic batch axis and needs no Python-side preprocessing
beyond the epoching itself:

```python
import numpy as np, onnxruntime as ort
session = ort.InferenceSession("models/model.onnx")
name = session.get_inputs()[0].name
logits = session.run(None, {name: window.astype(np.float32)})[0]  # (batch, 64, 560)
```

## Tests

```bash
make test              # unit: features, CNN, pipelines, ONNX parity
make test-integration  # end-to-end over one subject
make test-all
```

`tests/test_integration.py` runs the whole pipeline on subject S001 —
download-or-skip, epoching, features, all three models on small budgets,
cross-validation, comparison artefacts, ONNX export and parity — so
`pytest -m integration` exercises the assembled system, not just the parts. It
skips rather than fails if the download cache is cold and the network is
unavailable.

## Layout

```
src/
  config.py         subjects, runs, filters, bands, split settings
  data_loading.py   fetch, preprocess, epoch
  features.py       Welch band power, fixed splits
  models/cnn.py     EEGCNN + training loop with early stopping
  models/classical.py  RF and SVM pipelines
  train.py          fit all three on the fixed split
  evaluate.py       cross-validated comparison, chart, report
  export_onnx.py    ONNX export + parity validation
tests/              unit tests + one end-to-end integration test
data/README.md      subjects, runs, montage, re-download instructions
```

## Requirements

Python 3.10+. The numeric stack is pinned below NumPy 2 because the last
x86_64 macOS PyTorch build (2.2.x) is compiled against the NumPy 1.x C ABI; on
arm64 or Linux those ceilings in `requirements.txt` can be raised.
