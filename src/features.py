"""Band-power features via Welch's method.

Turns the (n_epochs, n_channels, n_samples) epoch tensor into a flat
(n_epochs, n_channels * n_bands) table for the classical baselines, and writes
the fixed train/val/test split every model is required to reuse.
"""

import argparse

import numpy as np
from scipy.signal import welch
from sklearn.model_selection import train_test_split

from src import config


def band_power(x: np.ndarray, sfreq: float = config.SFREQ, bands=None, nperseg: int | None = None):
    """Absolute band power per channel per epoch.

    ``x`` is (n_epochs, n_channels, n_samples). Returns
    (n_epochs, n_channels * n_bands) with bands varying fastest, alongside the
    matching feature names.

    Power is integrated over each band with the trapezoid rule rather than
    summed, so the result is independent of the Welch frequency resolution.
    """
    bands = config.BANDS if bands is None else bands
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected (n_epochs, n_channels, n_samples), got {x.shape}")

    n_samples = x.shape[-1]
    # 1 s segments give ~1 Hz resolution, enough to separate delta from theta
    # while still averaging several segments per epoch to cut variance.
    nperseg = min(int(sfreq), n_samples) if nperseg is None else min(nperseg, n_samples)

    freqs, psd = welch(x, fs=sfreq, nperseg=nperseg, axis=-1)

    feats = []
    for low, high in bands.values():
        mask = (freqs >= low) & (freqs <= high)
        if not mask.any():
            raise ValueError(f"band {low}-{high} Hz has no bins at {sfreq} Hz / nperseg={nperseg}")
        feats.append(np.trapz(psd[..., mask], freqs[mask], axis=-1))

    # (n_bands, n_epochs, n_channels) -> (n_epochs, n_channels, n_bands)
    out = np.stack(feats, axis=0).transpose(1, 2, 0)
    names = [f"ch{c}_{b}" for c in range(x.shape[1]) for b in bands]
    return out.reshape(x.shape[0], -1).astype(np.float32), names


def log_band_power(x, **kwargs):
    """Log-scaled band power.

    EEG power is roughly log-normal and spans orders of magnitude across bands;
    the log makes the feature distribution far closer to Gaussian, which is
    what the RBF kernel's isotropic distance assumes.
    """
    power, names = band_power(x, **kwargs)
    return np.log(power + 1e-20).astype(np.float32), names


def make_splits(y, groups, seed: int = config.SEED):
    """Stratified 60/20/20 trial-level split, saved once and reused by every model."""
    idx = np.arange(len(y))
    train_idx, hold_idx = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=0.5, stratify=y[hold_idx], random_state=seed
    )
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def main() -> None:
    parser = argparse.ArgumentParser(description="extract band-power features and splits")
    parser.add_argument("--epochs", type=str, default=str(config.EPOCHS_NPZ))
    parser.add_argument("--out", type=str, default=str(config.FEATURES_NPZ))
    parser.add_argument("--splits", type=str, default=str(config.SPLITS_NPZ))
    args = parser.parse_args()

    data = np.load(args.epochs, allow_pickle=False)
    x, y, groups = data["x"], data["y"], data["groups"]

    features, names = log_band_power(x, sfreq=float(data["sfreq"]))
    np.savez_compressed(
        args.out,
        x=features,
        y=y,
        groups=groups,
        feature_names=np.array(names),
        class_names=data["class_names"],
    )

    train_idx, val_idx, test_idx = make_splits(y, groups)
    np.savez_compressed(args.splits, train=train_idx, val=val_idx, test=test_idx)

    print(f"features {features.shape} -> {args.out}")
    print(f"split sizes train/val/test: {len(train_idx)}/{len(val_idx)}/{len(test_idx)} -> {args.splits}")


if __name__ == "__main__":
    main()
