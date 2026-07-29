"""Download, preprocess and epoch the eegmmidb motor imagery recordings.

Produces ``data/processed/epochs.npz`` holding the cue-locked time-series
tensor (n_epochs, n_channels, n_samples) in volts, its integer labels, and the
subject id of every epoch so folds can be grouped by subject later.
"""

import argparse
import re

import mne
import numpy as np

from src import config


def fetch_subject(subject: int, runs=None) -> list:
    """Return local .edf paths for one subject, downloading only what is missing.

    ``mne.datasets.eegbci.load_data`` skips files already present on disk, so
    repeated calls hit the cache under ``data/raw`` instead of PhysioNet.
    """
    runs = config.RUNS if runs is None else runs
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    return mne.datasets.eegbci.load_data(
        subjects=subject, runs=runs, path=str(config.DATA_RAW), update_path=False, verbose="ERROR"
    )


def preprocess_raw(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Apply the montage, notch, band-pass and common-average reference."""
    mne.datasets.eegbci.standardize(raw)  # 'Fcz.' -> 'FCz' etc.
    raw.set_montage(config.MONTAGE, on_missing="warn", verbose="ERROR")
    raw.load_data(verbose="ERROR")

    if raw.info["sfreq"] != config.SFREQ:
        # A handful of eegmmidb subjects were recorded at 128 Hz; resampling
        # keeps the epoch tensor a fixed width across the whole cohort.
        raw.resample(config.SFREQ, verbose="ERROR")

    # Notch first: removing the mains line before the band-pass keeps the
    # 40 Hz roll-off region from smearing residual line energy downwards.
    if config.NOTCH_FREQ < raw.info["sfreq"] / 2:
        raw.notch_filter(config.NOTCH_FREQ, verbose="ERROR")
    raw.filter(config.L_FREQ, config.H_FREQ, fir_design="firwin", verbose="ERROR")

    # Average reference approximates a reference-free montage; it is applied
    # after filtering so drift in one channel cannot contaminate all of them.
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    return raw


def epochs_from_run(path: str, run: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Cut labelled imagery epochs out of a single run file.

    Returns the epoch tensor, its labels, and the channel names as they stand
    after ``standardize`` renaming.
    """
    raw = preprocess_raw(mne.io.read_raw_edf(path, preload=True, verbose="ERROR"))
    channels = list(raw.ch_names)

    wanted = {desc: code for (r, desc), code in config.LABEL_MAP.items() if r == run}
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    selected = {desc: eid for desc, eid in event_id.items() if desc in wanted}
    if not selected:
        return np.empty((0, len(channels), config.EPOCH_SAMPLES)), np.empty(0, dtype=int), channels

    epochs = mne.Epochs(
        raw,
        events,
        event_id=selected,
        tmin=config.TMIN,
        # tmax is inclusive in MNE; step back one sample for an exact width.
        tmax=config.TMAX - 1.0 / config.SFREQ,
        baseline=None,
        preload=True,
        verbose="ERROR",
    )
    x = epochs.get_data(copy=True)[:, :, : config.EPOCH_SAMPLES]
    codes = {eid: wanted[desc] for desc, eid in selected.items()}
    y = np.array([codes[e] for e in epochs.events[:, 2]], dtype=int)
    return x.astype(np.float32), y, channels


def build_dataset(subjects=None, runs=None):
    """Assemble the epoch tensor, labels and subject ids across all subjects."""
    subjects = config.SUBJECTS if subjects is None else subjects
    runs = config.RUNS if runs is None else runs

    xs, ys, groups, channels = [], [], [], None
    for subject in subjects:
        for path in fetch_subject(subject, runs):
            # Read the run number back off the filename (S001R04.edf) rather
            # than trusting the fetcher to preserve the requested order; T1/T2
            # mean different classes per run, so a mismatch silently mislabels.
            run = int(re.search(r"R(\d+)\.edf$", str(path)).group(1))
            x, y, run_channels = epochs_from_run(path, run)
            if len(y) == 0:
                continue
            if channels is None:
                channels = run_channels
            elif channels != run_channels:
                raise RuntimeError(f"channel names differ in {path}")
            xs.append(x)
            ys.append(y)
            groups.append(np.full(len(y), subject, dtype=int))

    if not xs:
        raise RuntimeError("no epochs extracted; check subject/run selection")

    # Guard against a subject whose channel count differs from the cohort.
    widths = {a.shape[1] for a in xs}
    if len(widths) != 1:
        raise RuntimeError(f"inconsistent channel counts across runs: {sorted(widths)}")

    return (
        np.concatenate(xs).astype(np.float32),
        np.concatenate(ys),
        np.concatenate(groups),
        channels,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="build the epoch tensor")
    parser.add_argument("--subjects", type=int, nargs="+", default=config.SUBJECTS)
    parser.add_argument("--out", type=str, default=str(config.EPOCHS_NPZ))
    args = parser.parse_args()

    x, y, groups, channels = build_dataset(args.subjects)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        x=x,
        y=y,
        groups=groups,
        channels=np.array(channels),
        class_names=np.array(config.CLASS_NAMES),
        sfreq=config.SFREQ,
    )
    counts = {config.CLASS_NAMES[c]: int((y == c).sum()) for c in np.unique(y)}
    print(f"epochs {x.shape} from {len(np.unique(groups))} subjects -> {args.out}")
    print(f"class counts: {counts}")


if __name__ == "__main__":
    main()
