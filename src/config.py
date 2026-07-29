"""Shared paths and signal-processing constants.

Every stage reads its parameters from here so the band-power table, the raw
epoch tensor and the CV splits are guaranteed to describe the same recordings.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

EPOCHS_NPZ = DATA_PROCESSED / "epochs.npz"
FEATURES_NPZ = DATA_PROCESSED / "features.npz"
SPLITS_NPZ = DATA_PROCESSED / "splits.npz"

SUBJECTS = list(range(1, 11))  # S001-S010

# BCI2000 run numbering. Only the imagery runs are used; the matching runs
# 3/7/11 and 5/9/13 are executed movement and would leak real EMG.
RUNS_FIST = [4, 8, 12]  # imagine left fist vs. imagine right fist
RUNS_FEET = [6, 10, 14]  # imagine both fists vs. imagine both feet
RUNS = sorted(RUNS_FIST + RUNS_FEET)

# Annotation T1/T2 mean different things depending on the run, so the label
# map is keyed by (run, annotation). T0 is rest and is dropped.
CLASS_NAMES = ["left_fist", "right_fist", "both_fists", "both_feet"]
LABEL_MAP = {
    **{(r, "T1"): 0 for r in RUNS_FIST},
    **{(r, "T2"): 1 for r in RUNS_FIST},
    **{(r, "T1"): 2 for r in RUNS_FEET},
    **{(r, "T2"): 3 for r in RUNS_FEET},
}

SFREQ = 160.0  # native rate of the eegmmidb recordings
L_FREQ, H_FREQ = 1.0, 40.0  # band-pass corners
NOTCH_FREQ = 60.0  # US mains frequency of the original BCI2000 recordings
MONTAGE = "standard_1005"

# Cue-locked window. The BCI2000 task cue lasts 4.1 s; the first 0.5 s is
# dropped because it carries the visual evoked response to the cue rather
# than sustained imagery.
TMIN, TMAX = 0.5, 4.0
EPOCH_SAMPLES = int(round((TMAX - TMIN) * SFREQ))  # 560

# Upper edge stays at H_FREQ: anything above the band-pass corner is filter
# roll-off, not signal, so "low gamma" is 30-40 Hz here rather than 30-45 Hz.
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 40.0),
}

SEED = 42
N_FOLDS = 5
