# Dataset

**PhysioNet EEG Motor Movement/Imagery Dataset (eegmmidb), v1.0.0**
<https://physionet.org/content/eegmmidb/1.0.0/>

Recorded with the BCI2000 system: 64 scalp electrodes, 160 Hz, 109 volunteers.
This project uses a 10-subject subset.

## Subjects

`S001`-`S010` (10 subjects). Set in `SUBJECTS` in `src/config.py`.

## Runs

Only the **motor imagery** runs are used. The matching executed-movement runs
(3/7/11 and 5/9/13) are deliberately excluded: real movement contaminates the
EEG with EMG and movement artefact, which inflates accuracy without measuring
imagery.

| Runs | Task | `T1` means | `T2` means |
|---|---|---|---|
| 4, 8, 12 | imagine opening/closing left or right fist | `left_fist` | `right_fist` |
| 6, 10, 14 | imagine opening/closing both fists or both feet | `both_fists` | `both_feet` |

`T0` is the rest period between cues and is discarded, giving a 4-class problem
(chance = 0.25). Note that `T1`/`T2` denote **different classes depending on the
run**, so `src/data_loading.py` reads the run number back off the filename
rather than trusting fetch ordering.

Per subject: 6 runs x ~15 cued trials = ~90 epochs. Across S001-S010: ~900
epochs, near-balanced across the four classes.

## Channel montage

All 64 channels, in the modified combinatorial nomenclature of the extended
10-10 system used by BCI2000. Channel labels in the raw `.edf` carry trailing
dots (`Fc5.`, `Cz..`); `mne.datasets.eegbci.standardize` rewrites them to
standard capitalisation and they are then matched against MNE's
`standard_1005` montage.

Channel order as stored in `data/processed/epochs.npz` under the `channels` key:

```
Fc5 Fc3 Fc1 Fcz Fc2 Fc4 Fc6  C5  C3  C1  Cz  C2  C4  C6
Cp5 Cp3 Cp1 Cpz Cp2 Cp4 Cp6  Fp1 Fpz Fp2 Af7 Af3 Afz Af4
Af8  F7  F5  F3  F1  Fz  F2   F4  F6  F8 Ft7 Ft8  T7  T8
 T9 T10 Tp7 Tp8  P7  P5  P3   P1  Pz  P2  P4  P6  P8 Po7
Po3 Poz Po4 Po8  O1  Oz  O2  Iz
```

No channels are dropped. The sensorimotor electrodes that carry the mu/beta
desynchronisation (`C3`, `Cz`, `C4` and the surrounding `Fc*`/`Cp*` ring) are
included along with everything else; no spatial selection is applied, so any
channel weighting is learned rather than imposed.

## Preprocessing applied before storage

Defined in `src/config.py`, applied in `src/data_loading.py`:

1. Standardise channel names, apply the `standard_1005` montage.
2. Resample to 160 Hz if needed (a few eegmmidb subjects were recorded at
   128 Hz; not the case for S001-S010, but the guard keeps the epoch tensor a
   fixed width for any subject selection).
3. **Notch** at 60 Hz (the US mains frequency of the original recordings),
   applied *before* the band-pass so residual line energy is not smeared
   downwards by the 40 Hz roll-off.
4. **Band-pass** 1-40 Hz, FIR, `firwin` design.
5. **Common-average reference**, applied after filtering.
6. Epoch from **+0.5 s to +4.0 s** relative to each cue (560 samples). The
   first 0.5 s is dropped because it carries the visual evoked response to the
   cue rather than sustained imagery.

## Re-running the download

Files land in `data/raw/MNE-eegbci-data/files/eegmmidb/1.0.0/S0XX/`.
`mne.datasets.eegbci.load_data` checks for each file on disk first, so
**nothing already downloaded is fetched again** — re-running is cheap and
offline-safe once the cache is warm.

```bash
make setup          # once: virtualenv + dependencies
make data           # download (if needed) and build data/processed/epochs.npz
```

Or directly, with an explicit subject list:

```bash
python -m src.data_loading --subjects 1 2 3
```

To fetch with `wget` instead of MNE (same layout, ~1.2 GB for 10 subjects if
you take all runs):

```bash
for s in $(seq -w 1 10); do
  for r in 04 06 08 10 12 14; do
    wget -x -nc -P data/raw/wget \
      "https://physionet.org/files/eegmmidb/1.0.0/S0$s/S0${s}R${r}.edf"
  done
done
```

`-nc` (no-clobber) is what makes the `wget` route skip existing files.

To wipe the cache and start over: `make distclean`.

## Generated artefacts

`data/raw/` and `data/processed/` are git-ignored; both are rebuilt by
`make run`.

| File | Contents |
|---|---|
| `processed/epochs.npz` | `x` (n_epochs, 64, 560) float32 volts, `y`, `groups` (subject id per epoch), `channels`, `class_names`, `sfreq` |
| `processed/features.npz` | `x` (n_epochs, 320) log band power, `y`, `groups`, `feature_names`, `class_names` |
| `processed/splits.npz` | `train` / `val` / `test` index arrays — the fixed 60/20/20 stratified split every model reuses |

## Citation

Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR. BCI2000: A
General-Purpose Brain-Computer Interface (BCI) System. *IEEE Trans Biomed Eng*
51(6):1034-1043, 2004.

Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and
PhysioNet. *Circulation* 101(23):e215-e220, 2000.
