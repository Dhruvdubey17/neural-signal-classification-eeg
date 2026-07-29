# EEG Motor Imagery Classification — Complete Learning Guide

This document teaches everything behind this repository, starting from "you know Python" and
building up to every concept a tech interviewer could reasonably ask about, given this project
on your resume: neuroscience basics, digital signal processing, classical machine learning,
deep learning internals, experiment design, model deployment, and software engineering practice.

**How to use this**: read it top to bottom once, then use Part L as a cram sheet before an
interview. Every number quoted here is real — pulled from the actual code and the actual
5-fold cross-validation run — not a textbook placeholder. Where useful, actual code from the
repo is reproduced so you can point at a specific file and line if asked "show me."

---

## Table of contents

- [Part 0 — The 30-second mental model](#part-0)
- [Part A — Neuroscience: what EEG and motor imagery actually are](#part-a)
- [Part B — Digital signal processing fundamentals](#part-b)
- [Part C — The data pipeline in this repo](#part-c)
- [Part D — Classical machine learning fundamentals](#part-d)
- [Part E — Deep learning fundamentals, from tensors to backprop](#part-e)
- [Part F — This project's CNN, line by line](#part-f)
- [Part G — Experiment design and evaluation methodology](#part-g)
- [Part H — ONNX and model deployment](#part-h)
- [Part I — Software engineering practices used here](#part-i)
- [Part J — The result, and why it came out this way](#part-j)
- [Part K — Numbers to know cold](#part-k)
- [Part L — Interview Q&A drill](#part-l)
- [Glossary](#glossary)

---

<a name="part-0"></a>
## Part 0 — The 30-second mental model

Before any detail, hold this shape in your head — everything below is an elaboration of one of
these six boxes.

```
raw .edf files (PhysioNet)
        │  mne: filter, re-reference, cut into labelled windows
        ▼
epoch tensor (900, 64, 560)   ── raw voltage, channels × time, per trial
        │
        ├──────────────────────────────┐
        │ Welch PSD → band power        │ (fed to CNN directly, untouched)
        ▼                                │
feature table (900, 320)                 │
   64 channels × 5 bands, log-scaled     │
        │                                │
        ▼                                ▼
  Random Forest / SVM (RBF)         1D CNN (PyTorch)
        │                                │
        └───────────── same 5 folds ─────┘
                        │
                        ▼
        cross-validated comparison (accuracy, macro-F1)
                        │
                        ▼
        best model → ONNX export → verified against native predictions
```

The one sentence that explains almost every design decision in this repo: **the classical
pipeline hand-installs a strong domain prior (band power in known frequency bands), and the CNN
has to earn the right to beat that prior using a few hundred examples per class.** Every
architecture choice in the CNN either respects that constraint or gets punished by it — you'll
see this play out concretely below.

---

<a name="part-a"></a>
## Part A — Neuroscience: what EEG and motor imagery actually are

### A1. What EEG measures

EEG (electroencephalography) records electrical activity of the brain using electrodes placed
on the scalp. What each electrode picks up is not the firing of a single neuron — it's the
*summed, synchronized* postsynaptic potentials of thousands to millions of cortical pyramidal
neurons underneath it, conducted through the skull and scalp (which act as a low-pass filter and
attenuator — this is why EEG amplitude at the scalp is tiny). Typical scalp EEG amplitude is on
the order of **microvolts to tens of microvolts** (1 µV = 1e-6 V). In this repo you'll see the
code assert `np.abs(x_raw).max() < 1e-2` (i.e. under 10 mV) as a sanity check that preprocessed
data is still in a physiologically plausible voltage range — real signal is far smaller than
that ceiling; the ceiling just catches gross errors like an accidental unit conversion.

Because it's a summed, volume-conducted signal, EEG has:
- **Excellent temporal resolution** (milliseconds — you can see an event-related change appear
  right after a cue).
- **Poor spatial resolution** (you cannot resolve individual cortical columns; you're seeing a
  blurred sum of a patch of cortex, further blurred by the skull).

This tradeoff explains a lot of what the feature engineering and the CNN's spatial layer are
trying to do — see below.

### A2. The electrode montage — the 10-10 system

Electrodes are placed at standardized scalp positions so recordings are comparable across labs
and subjects. The classic scheme is the **10-20 system** (named because electrode spacing is
10% or 20% of skull landmark distances); this dataset uses the denser **10-10 system** with 64
channels. Position names encode approximate underlying lobe:

- `F` = frontal, `C` = central, `P` = parietal, `O` = occipital, `T` = temporal.
- `Fp` = frontal pole, `AF`, `FC`, `CP`, `PO` = "between" positions (e.g. `FC` sits between
  frontal and central).
- Odd numbers = left hemisphere, even numbers = right hemisphere, `z` (zero) = midline.
- Lower numbers are closer to the midline; higher numbers are further out (more lateral).

The channel most relevant to this project is **`C3`** (left central, over left-hemisphere
motor/sensorimotor cortex) and **`C4`** (right central, over right-hemisphere motor cortex), with
**`Cz`** at the vertex, over the midline motor cortex that controls the feet. This repo keeps
**all 64 channels** and lets the models learn which ones matter rather than hand-picking `C3`/
`C4`/`Cz` — see `data/README.md` for the full channel list as actually stored in
`epochs.npz["channels"]`.

### A3. Motor imagery and ERD/ERS — the actual signal being classified

Here is the physiological effect the entire pipeline exists to detect.

When a person moves (or **imagines** moving) a body part, the sensorimotor cortex area
controlling that body part shows a measurable *drop* in oscillatory power in the **mu band
(8–13 Hz, same frequency range as alpha but recorded over motor cortex)** and the **beta band
(13–30 Hz)**, starting shortly after movement onset or imagery cue and lasting through the
movement/imagery period. This is called **event-related desynchronization (ERD)** — the neurons
go from a synchronized idle rhythm to more desynchronized, task-engaged firing, and that shows
up as *less* power in that frequency band, not more. When the movement/imagery ends, power
typically rebounds above baseline — **event-related synchronization (ERS)**, sometimes called
the "beta rebound."

Crucially, this effect is **contralateral**: imagining moving your **right** hand desynchronizes
mu/beta power over the **left** (`C3`) hemisphere, and vice versa. This is exactly why
left-fist vs. right-fist is a learnable classification problem from EEG at all — there's a
genuine, well-replicated spatial and spectral signature, not just noise.

This is the single most important fact in the whole project: **band power in the mu/beta range,
localized to the correct hemisphere, is not an arbitrary feature choice — it is *the*
established biomarker for motor imagery.** Every result in `results/REPORT.md` should be read
through this lens: the classical pipeline is not a naive baseline, it is *the domain-standard
feature*, and the CNN's job is to discover something at least as good from raw voltage with a
few hundred training examples.

### A4. The dataset: PhysioNet eegmmidb / BCI2000

This project uses the **PhysioNet EEG Motor Movement/Imagery Database**, recorded with the
**BCI2000** system: 109 subjects, 64 channels, 160 Hz sampling, each subject performing 14 runs
of different tasks. Only 10 subjects (S001–S010) and 6 of the 14 runs are used here
(`src/config.py`):

```python
SUBJECTS = list(range(1, 11))              # S001-S010
RUNS_FIST = [4, 8, 12]   # imagine opening/closing left or right fist
RUNS_FEET = [6, 10, 14]  # imagine opening/closing both fists or both feet
```

Each run is a recording during which the subject sees a cue and responds. Cues are encoded as
**annotations** `T0`, `T1`, `T2` embedded in the `.edf` file:
- `T0` = rest (dropped — not one of the 4 classes here).
- `T1`/`T2` mean **different things depending on which run they're in** — this is a real gotcha:
  in runs 4/8/12, `T1` = imagine left fist, `T2` = imagine right fist; in runs 6/10/14, `T1` =
  imagine both fists, `T2` = imagine both feet. `src/config.py` encodes this explicitly as a
  `(run, annotation) -> class` dictionary (`LABEL_MAP`) precisely so this ambiguity can't
  silently produce wrong labels.

Runs 3/7/11 and 5/9/13 (the **executed**-movement counterparts of the runs used here) are
deliberately excluded. Real movement contaminates EEG with **EMG (muscle electrical activity)**
and motion artifact, which is much larger in amplitude than the cortical signal and would let a
model "cheat" by detecting muscle twitch rather than imagined movement — inflating accuracy
without actually measuring what the project is supposed to measure.

**Why exactly these 10 subjects and 6 runs, and not all 109 subjects / 14 runs?** Practicality —
the task specification asked for "at minimum S001–S010" and this repo took the minimum, which
keeps the pipeline fast to run and test end-to-end. `results/REPORT.md` is explicit that this is
a small-data regime and that the CNN-vs-classical ranking is a statement about *this* data size,
not a universal claim — published work that shows CNNs beating band-power baselines on this
exact dataset typically uses all 109 subjects.

---

<a name="part-b"></a>
## Part B — Digital signal processing fundamentals

This is the part most software engineers haven't seen before. Take it slowly — it underpins
both the classical feature pipeline *and* half of what the CNN's architecture is doing.

### B1. Sampling and the Nyquist theorem

EEG is a continuous physical voltage; a digital recorder measures it at discrete time points —
here, **160 times per second (160 Hz)**. This means each channel of a 3.5-second epoch is
represented by `3.5 × 160 = 560` numbers — exactly `config.EPOCH_SAMPLES = 560`.

The **Nyquist–Shannon sampling theorem** says: to faithfully represent a signal with frequency
content up to `f_max`, you must sample at least at `2 × f_max` (the **Nyquist rate**). At 160 Hz
sampling, the highest frequency this system can represent without **aliasing** (higher
frequencies folding back and masquerading as lower ones) is the **Nyquist frequency = 80 Hz**.
That's why the band-pass filter's upper edge is 40 Hz, not 80 Hz — filters aren't perfectly
sharp, so you want headroom below Nyquist for the filter's roll-off, and because everything of
neurophysiological interest for this task (delta through low-gamma) sits well under 40 Hz
anyway.

### B2. What a filter is, and the two filters used here

A **filter** is an operation that changes the relative amplitude of different frequency
components of a signal while (ideally) leaving their timing alone. Two are applied, in this
order (`src/data_loading.py::preprocess_raw`):

```python
if config.NOTCH_FREQ < raw.info["sfreq"] / 2:
    raw.notch_filter(config.NOTCH_FREQ, verbose="ERROR")     # 60 Hz notch
raw.filter(config.L_FREQ, config.H_FREQ, fir_design="firwin", verbose="ERROR")  # 1-40 Hz band-pass
```

1. **Notch filter at 60 Hz** — removes electrical mains interference. Power lines in the US
   (where BCI2000 was recorded) run at 60 Hz, and any imperfectly shielded equipment picks up a
   narrow, very strong spike at exactly that frequency (and often its harmonics — 120 Hz, etc.).
   A notch filter is a narrow **band-stop** filter: it removes a thin frequency slice and passes
   everything else. (Note: in Europe/most of the world, mains is 50 Hz — if you ever see this
   code applied to European data, `NOTCH_FREQ` would need to change to 50.)

2. **Band-pass filter, 1–40 Hz** — keeps only frequencies inside that window and attenuates
   everything outside it. Below 1 Hz is mostly slow drift (electrode/skin-potential drift, sweat,
   breathing artifact) rather than cortical signal; above 40 Hz is mostly muscle artifact (EMG)
   and noise, with cortical gamma activity typically requiring much higher sampling rates and
   cleaner recordings to resolve reliably.

**Why notch before band-pass, and not the other way round?** The comment in the code explains
it precisely: "removing the mains line before the band-pass keeps the 40 Hz roll-off region from
smearing residual line energy downwards." A band-pass filter's edge (its "roll-off") isn't a
perfect vertical wall — it has a transition region where some out-of-band energy leaks through.
If 60 Hz line noise were still present when the band-pass ran, the filter's transition band could
smear a bit of that (large-amplitude) 60 Hz energy down into the passband, contaminating the
frequencies you actually care about. Filtering it out first, cleanly, avoids that.

**FIR vs IIR filters.** `fir_design="firwin"` tells MNE to use a **Finite Impulse Response**
filter rather than an **Infinite Impulse Response** one. The distinction:
- **FIR**: output depends only on a *finite* window of past input samples (a weighted moving
  average, essentially). Always stable, and — crucially for neuroscience — can be designed to
  have exactly **linear phase**, meaning every frequency component is delayed by the same amount
  of time. That matters a lot here: if different frequencies were delayed by different amounts,
  the *shape* and *timing* of an ERD event could be distorted in a frequency-dependent way, which
  would corrupt exactly the kind of onset-timing information the report discusses the CNN trying
  (and largely failing, at this data size) to exploit.
- **IIR**: output depends on past input *and* past output (feedback), like a digital analogue of
  an analog RC filter. Can achieve a given filter sharpness with far fewer coefficients (cheaper
  to compute) but has nonlinear phase and can be numerically unstable if poorly designed.

For offline scientific analysis, FIR is the standard default precisely because of the phase
guarantee, which is why MNE defaults to it and this repo doesn't override that.

### B3. Re-referencing: common average reference (CAR)

Every EEG channel is a *voltage difference* between the electrode and some reference point — you
cannot measure absolute voltage, only a difference. The choice of reference point matters a lot
and can be changed after the fact by simple arithmetic. This project uses **common average
reference (CAR)**:

```python
raw.set_eeg_reference("average", projection=False, verbose="ERROR")
```

CAR re-references every channel to the *average of all channels at that instant* — i.e. for each
time sample, compute the mean across all 64 electrodes, then subtract that mean from every
electrode's value at that sample. Two effects: (1) it approximates a reference-free measurement,
since any signal common to every electrode (a bad shared reference, some diffuse noise) gets
subtracted out; (2) it is applied **after** filtering here, deliberately — so that a slow drift
or transient on one channel can't get baked into the shared average and then subtracted into
every other channel while the filter step is still cleaning that same drift up. Order-of-
operations matters in signal processing pipelines the same way it matters in database
transactions — a subtle version of the "don't let stale state leak across stages" bug class.

### B4. Epoching — cutting continuous recording into labelled trials

A continuous EEG recording is one long multichannel time series; a classifier needs discrete,
labelled examples. **Epoching** cuts fixed-length windows out of the continuous signal, anchored
to event markers (here, the imagery cue onset):

```python
TMIN, TMAX = 0.5, 4.0     # seconds relative to the cue
EPOCH_SAMPLES = int(round((TMAX - TMIN) * SFREQ))   # 560
```

Two choices worth understanding:
- **Why start at +0.5 s instead of 0 s?** The moment a cue appears, the brain first produces a
  **visual evoked potential** — a large, stereotyped response to *seeing* the cue, which is not
  what we want to classify (it looks the same regardless of which movement is imagined). Waiting
  0.5 s lets that transient pass and captures the window where *sustained* motor imagery — and
  therefore the ERD — is actually happening.
- **Why a fixed length, and no baseline correction?** `baseline=None` in the `mne.Epochs(...)`
  call means no per-trial baseline subtraction is applied (a common alternative preprocessing
  step is subtracting each trial's own pre-cue average). Skipping it keeps every epoch's absolute
  scale intact going into the CNN, which does its own per-epoch standardization inside `forward`
  (see Part F) — doing it twice, once in preprocessing and again in the model, would be
  redundant and could interact in confusing ways during ONNX export.

### B5. Frequency domain: the intuition behind Fourier analysis

A time-domain signal (voltage vs. time) can be equivalently represented as a sum of sine waves
of different frequencies, amplitudes, and phases — this is the **Fourier transform**. Two
representations of *the same information*:

- **Time domain**: "at 1.234 s, voltage was 3.1 µV."
- **Frequency domain**: "this signal is built from a 2 µV-amplitude 10 Hz wave, a 0.5 µV-
  amplitude 22 Hz wave, plus smaller contributions at other frequencies."

For real-valued signals, the **power spectral density (PSD)** describes how the signal's power
(energy per unit time) is distributed across frequency. A pure sine wave of amplitude `A`
concentrates all its power at one frequency; a noisy signal spreads power across many
frequencies. Motor imagery ERD is, in frequency-domain language, exactly this: *less power in
the 8–30 Hz range, over the correct hemisphere, during imagery.* That's why "compute the PSD and
integrate it over known bands" is such a direct, physically-motivated feature.

### B6. Welch's method — how the PSD is actually estimated here

You cannot compute a perfect PSD from a short, noisy, finite signal — the naive approach (square
the magnitude of the raw FFT of the whole segment, the **periodogram**) has very high variance:
it's a legitimate but extremely noisy PSD estimate. **Welch's method** trades resolution for
much lower variance, and it's what `scipy.signal.welch` implements and what this repo uses
(`src/features.py::band_power`):

```python
nperseg = min(int(sfreq), n_samples)          # 160 samples = 1 s segments at 160 Hz
freqs, psd = welch(x, fs=sfreq, nperseg=nperseg, axis=-1)
```

The algorithm:
1. Split the 560-sample epoch into overlapping segments of `nperseg=160` samples (1 second each).
   `scipy.signal.welch`'s default overlap is 50% (`noverlap = nperseg // 2 = 80`), so for a
   560-sample epoch you get **6 overlapping 1-second segments** (segment starts at samples
   0, 80, 160, 240, 320, 400).
2. Apply a **window function** to each segment (default: Hann window) — tapering the segment
   edges to near-zero before the FFT. Without this, the abrupt cut at each segment's edge acts
   like a sharp discontinuity, which the FFT interprets as high-frequency energy that isn't
   really there (**spectral leakage**).
3. Compute the FFT of each windowed segment, take the squared magnitude (that's each segment's
   periodogram).
4. **Average the 6 periodograms together.** This averaging is the whole point: individual
   periodograms are noisy in the same way individual sample means are noisy, but the *average*
   of several independent-ish periodograms is a much lower-variance PSD estimate — the same
   "averaging reduces variance" logic as taking the mean of repeated measurements, applied in
   the frequency domain.

The tradeoff: 160-sample segments give **frequency resolution `Δf = fs / nperseg = 160/160 =
1 Hz`** — you can distinguish 8 Hz power from 9 Hz power, but not from 8.5 Hz. That's exactly
matched to the task: the frequency bands used are several Hz wide (delta 1–4 Hz spans 3 bins;
alpha 8–13 Hz spans 6 bins), so 1 Hz resolution is more than enough, while using a *shorter*
segment (say, 0.25 s, giving 4 Hz resolution) would be too coarse to tell delta from theta
apart, and a *longer* segment (say, 4 s — the whole epoch) would leave only 1 non-overlapping
segment, i.e. no variance reduction from averaging at all. The comment in the code states this
tradeoff directly: "1 s segments give ~1 Hz resolution, enough to separate delta from theta
while still averaging several segments per epoch to cut variance."

### B7. From PSD to a single "band power" number: trapezoidal integration

Once you have a PSD (power at each of ~81 discrete frequency bins from 0 to 80 Hz, 1 Hz apart),
"alpha band power" means: the area under the PSD curve between 8 Hz and 13 Hz. This repo
computes that area with **`np.trapz`** (trapezoidal rule numerical integration) rather than
simply summing the bin values:

```python
for low, high in bands.values():
    mask = (freqs >= low) & (freqs <= high)
    feats.append(np.trapz(psd[..., mask], freqs[mask], axis=-1))
```

Why integrate rather than sum? A plain sum of bin values is implicitly sensitive to how many
bins happen to fall in the band, which depends on the frequency resolution (`Δf`) you happened
to choose upstream. `np.trapz` approximates the *continuous* area under the curve (each pair of
adjacent points forms a trapezoid; sum the trapezoid areas), which converges to the same
physical quantity — "power in this band" in units of power — regardless of `Δf`. This is a
small but real piece of engineering discipline: it decouples the *feature's meaning* from an
implementation parameter (`nperseg`) that someone might later tune for an unrelated reason.

### B8. The five frequency bands, and why "low gamma" stops at 40 Hz

```python
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),     # = "mu" when recorded over motor cortex
    "beta":  (13.0, 30.0),
    "low_gamma": (30.0, 40.0),
}
```

These are the standard clinical/BCI EEG bands. **Alpha and mu are the same frequency range
(8–13 Hz)** — "alpha" is the name used when it's recorded over occipital/visual cortex (classic
"eyes closed, relaxed" alpha rhythm), and "mu" is the name for the same frequency band recorded
over sensorimotor cortex, where it reflects motor idling rather than visual idling. This project
never needs to disambiguate the name because it just computes band power per channel — a
"mu-band" reading naturally falls out of computing "alpha-band power at channel C3."

The upper edge is deliberately **40 Hz, not the textbook-common 45 Hz**, because the band-pass
filter's own upper corner is 40 Hz (`config.H_FREQ = 40.0`) — anything the feature extractor
might compute above that is measuring filter roll-off artifact, not real gamma-band signal, so
the feature bands stop exactly where the filter stops passing real signal. This is the kind of
detail that's easy to get subtly wrong (copy a band definition from a paper without checking it
against your own filter settings) and is worth mentioning if asked "how did you choose your
band edges."

### B9. Why log-transform the band power?

```python
def log_band_power(x, **kwargs):
    power, names = band_power(x, **kwargs)
    return np.log(power + 1e-20).astype(np.float32), names
```

Two related reasons, both grounded in what the *downstream models* assume:
1. **EEG power is roughly log-normally distributed** — it's strictly positive, and the ratio
   between a strong-signal trial and a weak-signal trial is more meaningful than the raw
   difference (a jump from 1 µV² to 2 µV² feels different from a jump from 100 µV² to 101 µV²,
   even though both are "+1"). Taking the log turns a multiplicative, right-skewed quantity into
   something closer to additive and symmetric — closer to Gaussian.
2. **The RBF-SVM's kernel is a function of *Euclidean distance* in feature space**, and Euclidean
   distance implicitly assumes roughly comparable, roughly-Gaussian scales across dimensions
   (this is also literally why `StandardScaler` sits in front of the SVM — see Part D). Feeding
   in raw, heavily right-skewed power values would let a handful of very large outlier values
   dominate every distance computation.

The `+ 1e-20` before the log is a numerical guard: `log(0)` is `-inf`, and although real band
power should never be exactly zero, floating-point underflow on a near-zero epoch (or a
synthetic all-zero test input) could otherwise produce `-inf` or `NaN` downstream. `1e-20` is
small enough to be negligible next to any real EEG power value but large enough to keep the log
finite.

### B10. Worked example, straight from the test suite

`tests/test_features.py` verifies the whole DSP pipeline behaves exactly as physics predicts,
using pure sine waves as ground truth (a classic DSP-testing technique: feed a signal whose
answer you know analytically, and check the code reproduces it):

```python
@pytest.mark.parametrize("freq,expected", [
    (2.0, "delta"), (6.0, "theta"), (10.0, "alpha"), (20.0, "beta"), (35.0, "low_gamma"),
])
def test_pure_tone_lands_in_its_own_band(freq, expected):
    feats, _ = band_power(sine_epoch(freq), FS)
    ...
    assert BAND_LIST[int(per_band.argmax())] == expected
```

A 10 Hz sine wave should show up almost entirely as alpha-band power, and it does. Another test
checks a real physics fact directly:

```python
def test_power_scales_with_squared_amplitude():
    """Welch returns a power spectral density, so doubling amplitude quadruples power."""
    quiet, _ = band_power(sine_epoch(10.0, amplitude=1.0), FS)
    loud, _ = band_power(sine_epoch(10.0, amplitude=2.0), FS)
    ratio = ...  # loud / quiet
    assert ratio == pytest.approx(4.0, rel=0.05)
```

This is **Parseval's theorem** in miniature: power is proportional to *amplitude squared*, so
doubling a signal's amplitude quadruples its power (2² = 4). If you ever need to explain "why is
power quadratic in amplitude" in an interview: power is (informally) the average of the signal
squared over time, so scaling the signal by `k` scales its square — and therefore its power —
by `k²`. This exact relationship is also why `LogVarPool` inside the CNN (Part E/F) is described
as computing "log band power": it computes `log(mean(x²))`, the same square-then-average
operation, just applied inside a neural network instead of via an FFT.

---

<a name="part-c"></a>
## Part C — The data pipeline in this repo

### C1. The role of `mne`

[MNE-Python](https://mne.tools) is the standard open-source Python library for MEG/EEG analysis.
This repo uses it for exactly three things, deliberately kept narrow (per the stack constraint —
"mne for EDF loading only" in spirit, though in practice it's also used for filtering/epoching
since re-implementing FIR filter design and edge-effect-correct epoching from scratch would be
reinventing a well-tested wheel for no benefit):
1. **Reading `.edf` files** (`mne.io.read_raw_edf`) — European Data Format, the standard file
   format for clinical/research EEG.
2. **Preprocessing** (filtering, referencing, montage/channel-name standardization).
3. **Epoching from annotations** (`mne.events_from_annotations`, `mne.Epochs`) — converting the
   `T0`/`T1`/`T2` text annotations embedded in the file into a NumPy-friendly array of labelled,
   fixed-length windows.

### C2. `mne.datasets.eegbci` — the downloader, and why re-runs are cheap

```python
def fetch_subject(subject: int, runs=None) -> list:
    return mne.datasets.eegbci.load_data(
        subjects=subject, runs=runs, path=str(config.DATA_RAW), update_path=False, verbose="ERROR"
    )
```

`mne.datasets.eegbci.load_data` checks whether each requested file already exists at `path`
before downloading it. This is what makes `make data` **idempotent** — safe to run repeatedly
without re-downloading ~180 MB of `.edf` files every time. `tests/test_integration.py` has a
dedicated test for exactly this property (`test_cached_files_are_not_redownloaded`), which
fetches the same subject twice and asserts the file modification timestamps didn't change the
second time — proving no network I/O happened, not just that the function didn't error.

### C3. The epoch tensor shape, and why order matters

The end product of `src/data_loading.py::build_dataset` is a NumPy array of shape
**`(900, 64, 560)`**:
- Axis 0 (900): one entry per labelled trial (epoch), across all 10 subjects × 6 runs.
- Axis 1 (64): one entry per EEG channel/electrode.
- Axis 2 (560): one entry per time sample within the 3.5-second window.

This `(batch, channels, time)` ordering is deliberate and matches what `torch.nn.Conv1d` expects
as input shape (`(N, C_in, L)` — see Part E). Getting axis order right is one of the most common
early bugs when moving between NumPy/SciPy (which are agnostic) and a specific deep learning
framework's convention — worth stating explicitly if asked about shape bugs you've hit.

### C4. Why labels need a `(run, annotation)` lookup, not just `annotation`

Covered in Part A4, but worth re-stating as an engineering lesson: the raw data format
(`T1`/`T2`) is **ambiguous without context** (which run it came from). The fix in this repo is
not "remember to handle this specially" scattered through the code — it's a single explicit data
structure (`config.LABEL_MAP`, a dict keyed by `(run, annotation)` tuples) that makes the
ambiguity structurally impossible to get wrong once, in one place, and reused everywhere labels
are needed. This is a small example of the general principle: **push a place where a bug is easy
to make into a place where the bug is impossible to represent**, rather than trusting every call
site to remember a footnote.

There's a second guard on top of this: `build_dataset` recovers the run number by **parsing it
back out of the filename** (`S001R04.edf` → run 4) rather than trusting that the order files
came back from the downloader matches the order runs were requested in:

```python
run = int(re.search(r"R(\d+)\.edf$", str(path)).group(1))
```

This is defensive programming against a specific failure mode: if a third-party library ever
changed its internal ordering, silently mislabeling every subsequent epoch would be a *silent*
correctness bug — one where the code runs fine, the shapes are right, and the model trains — but
every label is wrong. Parsing the ground truth back out of the filename removes the assumption
entirely instead of hoping it stays true.

### C5. `.npz` files — what they are and why they're used here

`np.savez_compressed(...)` writes a **`.npz` file** — literally a zip archive containing one
`.npy` (NumPy's native binary array format) file per named array you pass in. Loading is lazy —
`np.load("epochs.npz")` returns a dict-like object where each array is only decompressed and
read into memory when you actually access it by key (`data["x"]`). This repo stores three `.npz`
files, each with a specific job:

| File | Arrays | Purpose |
|---|---|---|
| `epochs.npz` | `x` (900,64,560), `y`, `groups`, `channels`, `class_names`, `sfreq` | raw tensor, for the CNN |
| `features.npz` | `x` (900,320), `y`, `groups`, `feature_names`, `class_names` | band-power table, for classical models |
| `splits.npz` | `train`, `val`, `test` (index arrays) | the *one* train/val/test split every model must reuse |

**Why persist the split as index arrays on disk, rather than re-deriving it inside each training
script?** Determinism could in principle be achieved just by fixing a random seed everywhere —
but persisting to disk is stronger: it guarantees byte-identical splits across separate Python
processes, separate machines, and separate library versions (a `scikit-learn` version bump could
in principle change how its RNG consumes random state internally, silently shifting which rows
land in train vs. test even with the same seed). Writing the indices once and loading them
everywhere removes that whole class of risk, and it's the only way to *guarantee* — not just
strongly intend — that "every model trains on identical splits," which was an explicit
requirement of this project.

### C6. Stratified splitting

```python
def make_splits(y, groups, seed=config.SEED):
    idx = np.arange(len(y))
    train_idx, hold_idx = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    val_idx, test_idx = train_test_split(hold_idx, test_size=0.5, stratify=y[hold_idx], random_state=seed)
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)
```

**Stratification** means the split preserves each class's proportion in every subset — if the
full dataset is roughly 25% each of 4 classes, `stratify=y` guarantees train, val, and test are
*each* roughly 25%-each too, rather than a plain random split occasionally producing (by bad
luck, especially with a small dataset) a test set that's 40% one class. `train_test_split` is
called twice — a 60/40 split, then splitting that 40% hold-out in half — to get a 60/20/20
train/val/test split in two applications of a function that only knows how to do one split at a
time. On the real dataset this produces **540 / 180 / 180** examples respectively (verified by
actually running the pipeline).

---

<a name="part-d"></a>
## Part D — Classical machine learning fundamentals

### D1. Supervised learning, in one paragraph

You have a table of **features** (`X`, here a `(900, 320)` matrix — 320 numbers describing each
trial) and a matching vector of **labels** (`y`, here one of 4 integers per trial). "Training a
model" means fitting a function `f(X) -> y` that gets the *training* labels right, in the hope
that it generalizes to get *unseen* labels right too — that's the entire game, and everything
else (regularization, cross-validation, kernel tricks) exists to make that hope justified rather
than wishful.

### D2. Overfitting, underfitting, and the bias–variance tradeoff

- **Underfitting**: the model is too simple to capture the real pattern — high error on *both*
  training and test data.
- **Overfitting**: the model is complex enough to memorize noise/idiosyncrasies specific to the
  training set — low training error, but *high* test error, because what it memorized doesn't
  generalize.
- **Bias–variance tradeoff**: a formal way of saying the same thing. *Bias* is systematic error
  from an overly simple model (a straight line trying to fit a curve). *Variance* is how much
  the fitted model would change if you re-trained on a different training sample from the same
  distribution — high-variance models overfit because they're extremely sensitive to exactly
  which noise happened to be in *this* training set.

This project has a real, worked, extreme example of overfitting: the first CNN attempt used
128,000 parameters on 540 training examples. Training accuracy reached **0.79** while validation
accuracy stayed at **0.34** (chance is 0.25) — a textbook high-variance failure: the model found
128k independent knobs to turn and used most of them to memorize which specific 540 trials it
was shown, rather than the (much lower-dimensional) real signal. The fix — cutting the model to
4,100 parameters — is a direct, hands-on lesson in "more capacity is not free," worth having as
a war story in an interview. Full details in Part F and Part J.

### D3. Cross-validation, k-fold, and — critically here — *group* k-fold

**Cross-validation** answers "how well does this model actually generalize?" more robustly than
a single train/test split, by repeating the train/evaluate cycle on several different partitions
of the data and averaging the result. **k-fold CV**: split the data into `k` equal-ish chunks
("folds"); for each fold, train on the other `k-1` folds and evaluate on the held-out one; repeat
`k` times so every example gets evaluated exactly once; average the `k` scores. This repo uses
**5-fold** CV (`config.N_FOLDS = 5`).

**Stratified k-fold** (`sklearn.model_selection.StratifiedKFold`) is k-fold that additionally
preserves class balance in every fold, for the same reason stratified train/test splitting
matters (D1/C6) — without it, a small, imbalanced dataset can produce folds with wildly different
class mixes, adding noise to the very comparison you're trying to make precise.

**Group k-fold** is the concept that matters most for this project's *actual finding*.
`sklearn.model_selection.StratifiedGroupKFold` additionally guarantees that all examples sharing
a `group` label (here: **subject ID**) land entirely in one fold — never split across train and
test. Why this matters:

```python
def make_folds(y, groups, scheme, n_folds=config.N_FOLDS, seed=config.SEED):
    if scheme == "trial":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y)), y))
    if scheme == "subject":
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y)), y, groups))
```

Plain (trial-level) k-fold lets trials from **the same subject** appear in both the training and
test fold. A model can then partly succeed by learning that *subject*'s idiosyncratic signature
— their resting mu amplitude, their electrode impedance, their skull thickness — rather than
learning the *general* left-vs-right-imagery pattern. This is a form of **data leakage**: test
performance is inflated by information that wouldn't be available for a genuinely new person.
Subject-grouped k-fold removes that leakage path entirely, at the cost of a much harder (and, as
measured here, much lower-scoring) problem. This repo deliberately reports **both** numbers,
because quoting only the trial-level score would overstate how well any of these models actually
transfer to a new person — see Part G and Part J for the measured numbers and what they revealed.

### D4. Random Forests

A **decision tree** repeatedly splits the feature space with axis-aligned thresholds ("is
`ch3_alpha > 1.2`? if yes, go left; else go right"), recursively, until leaves are pure-ish or a
stopping criterion is hit. Single trees overfit easily (they can keep splitting until every leaf
contains exactly one training example). A **Random Forest** fixes this by training *many* trees
and averaging (for classification: majority vote) — but averaging only helps if the trees are
not all making the *same* mistakes, so a Random Forest deliberately **decorrelates** its trees
two ways:

1. **Bagging (bootstrap aggregating)**: each tree is trained on a different random sample of the
   training data, drawn *with replacement* (a "bootstrap sample") — so each tree sees a slightly
   different dataset.
2. **Random feature subsampling**: at each split, the tree is only allowed to consider a random
   *subset* of features, not all of them. This repo uses `max_features="sqrt"` — with 320
   band-power features, each split considers `sqrt(320) ≈ 17.9`, i.e. **17 randomly-chosen
   features**, not all 320. The comment in `src/models/classical.py` explains why this matters
   here specifically: "320 correlated band-power columns: the sqrt feature subsample is what
   keeps the trees decorrelated" — if every tree could always pick from all 320 features, and a
   handful of features are strongly predictive, *every* tree would tend to pick the same few
   features at the top of the tree, making the trees highly correlated with each other and
   destroying most of the benefit of averaging.

Other hyperparameters in this repo's config:
- `n_estimators=500` — 500 trees. More trees generally reduces variance further (diminishing
  returns), at linear cost in training/inference time; it does not increase overfitting risk the
  way adding depth to a single tree would.
- `min_samples_leaf=2` — a regularization knob: a leaf must contain at least 2 training examples,
  preventing trees from splitting all the way down to single-example leaves (which would be
  pure memorization).
- `n_jobs=-1` — use all available CPU cores; trees are independent of each other, so training
  them is trivially **parallelizable**.
- `random_state=42` — makes the bootstrap sampling and feature subsampling reproducible.

Random Forests need **no feature scaling** — a decision tree's split ("is this feature greater
than threshold `t`?") is invariant to monotonic transformations of that one feature; multiplying
a column by 1000 doesn't change which threshold best separates the classes, it just changes
where that threshold's numeric value is. That's why `build_rf` has no `StandardScaler` step,
unlike `build_svm`.

### D5. Support Vector Machines and the RBF kernel

A **linear SVM** looks for the hyperplane that separates two classes with the **maximum margin**
— the widest possible "street" between the closest points of each class (the **support
vectors** — only these points, not all training points, determine the final boundary). Real data
is rarely linearly separable, so SVMs use the **kernel trick**: instead of computing a linear
boundary in the original feature space, compute one in an implicit, much higher-dimensional
space, via a **kernel function** that computes the equivalent of a dot-product in that space
*without ever explicitly constructing it* (which would often be infinite-dimensional and
therefore impossible to construct directly).

This repo uses the **RBF (radial basis function) kernel**, the standard nonlinear default:

```
K(x, x') = exp(-γ · ||x - x'||²)
```

Intuition: it's a similarity measure that decays smoothly with **Euclidean distance** — two
points that are close in feature space get a kernel value near 1 (very similar); far-apart
points get a value near 0. `γ` (gamma) controls how fast that decay happens: **large gamma**
means only very nearby points are considered similar (the decision boundary can wiggle tightly
around individual points — higher variance, more overfitting risk); **small gamma** means the
notion of "similar" is very loose (smoother, simpler boundary — more bias). This repo uses
`gamma="scale"`, scikit-learn's default heuristic (`1 / (n_features * X.var())`), which
auto-scales gamma to the data rather than requiring manual tuning.

`C` is the other key hyperparameter — the **soft-margin penalty**. SVMs with a soft margin allow
some training points to be misclassified or to fall inside the margin, in exchange for a wider,
simpler margin overall; `C` controls how much that's penalized. **Large `C`**: heavily penalize
margin violations, so the model tries hard to classify every training point correctly (can
overfit — low bias, high variance). **Small `C`**: tolerate more violations for a simpler,
wider-margin boundary (more bias, less variance). This repo uses `C=10.0`, found by the
project's default rather than a full grid search (worth stating plainly if asked — hyperparameter
tuning via grid/random search or Bayesian optimization is a natural "what would you improve"
answer).

**Why RBF-SVM needs scaled features and Random Forest doesn't**: the kernel is literally a
function of Euclidean distance, `||x - x'||²`. If one feature's raw values happen to be 1000×
the scale of another (e.g. an un-normalized band-power feature next to a log-scaled one), that
one feature would dominate every distance calculation, effectively drowning out the other 319
features regardless of how informative they are. This is why `build_svm` wraps `StandardScaler`
and `SVC` together (next section) — it is not optional here the way it is for trees.

### D6. `sklearn.pipeline.Pipeline`, and the data-leakage bug it prevents

```python
def build_svm(c=10.0, gamma="scale", seed=config.SEED) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("svm", SVC(C=c, gamma=gamma, kernel="rbf", probability=False, random_state=seed)),
    ])
```

`StandardScaler` transforms each feature to zero mean, unit variance: `(x - mean) / std`. A
`Pipeline` chains transform-then-estimator steps so that calling `.fit(X, y)` on the whole
pipeline calls `.fit_transform` on `StandardScaler` (compute mean/std *from the training data
only*, then transform it) followed by `.fit` on the `SVC` using the *transformed* training data;
calling `.predict(X_test)` later calls `.transform` (not `fit_transform`) on the scaler — reusing
the **training set's** mean/std to transform the test set, never recomputing statistics from
test data.

**Why must this live inside the pipeline, rather than scaling the whole dataset once up front
and then splitting it?** If you scaled the entire dataset (train + val + test together) before
splitting, the scaler's mean/std would be computed using information from the test set — a
subtle form of **data leakage**: the test set has, in a small way, "seen" its own statistics
folded into the transformation applied to it, which can make CV scores optimistically biased
(more so with a small dataset and fewer folds, where each fold makes up a bigger share of the
overall statistics). Putting `StandardScaler` *inside* the pipeline and *inside* the
cross-validation loop guarantees a fresh, train-only fit every fold — exactly matching the
project's own stated design goal ("standardisation is inside the pipeline so CV folds never see
test statistics"). There's a direct test for this, `test_svm_is_invariant_to_feature_rescaling`,
which multiplies one feature column by 1000 and checks predictions barely change — the scaler
absorbs the rescaling before it ever reaches the RBF kernel's distance computation.

`.fit()` vs `.transform()` vs `.fit_transform()`, precisely:
- `.fit(X)` — *learn* parameters from `X` (for `StandardScaler`: compute and store `mean_`,
  `scale_`). Doesn't change `X`.
- `.transform(X)` — *apply* previously learned parameters to (possibly different) data `X`.
- `.fit_transform(X)` — fit on `X`, then transform `X` — a convenience for the common "fit and
  apply to the same data" case, but semantically two separate steps, and it's important to know
  that on a *second* dataset (e.g. the test set) you must call `.transform` only, never
  `.fit_transform` again.

### D7. Evaluation metrics — accuracy, precision, recall, F1, and the confusion matrix

Given predictions and true labels, the **confusion matrix** is a `(n_classes, n_classes)` grid
where entry `[i, j]` counts how many examples whose true class was `i` were predicted as class
`j`. The diagonal is correct predictions; everything off-diagonal is a specific *kind* of
mistake — and reading which off-diagonal cells are large tells you *which* classes the model
confuses, which a single accuracy number can't.

From the confusion matrix, for any one class treated as "positive":
- **Precision** = (true positives) / (true positives + false positives) — "of everything the
  model called this class, how much actually was?" High precision, low recall = conservative,
  misses some real cases but rarely cries wolf.
- **Recall** (a.k.a. sensitivity) = (true positives) / (true positives + false negatives) — "of
  everything that actually was this class, how much did the model catch?" High recall, low
  precision = trigger-happy, catches most real cases but with more false alarms.
- **F1 score** = the **harmonic mean** of precision and recall = `2·P·R / (P+R)`. The harmonic
  mean (not the arithmetic mean) is used specifically because it punishes a large *imbalance*
  between precision and recall much more than the arithmetic mean would — a model with precision
  1.0 and recall 0.01 has arithmetic mean 0.505 (looks fine!) but F1 of about 0.02 (correctly
  reflects that it's nearly useless).
- **Accuracy** = (correct predictions) / (total predictions) — simple, but misleading whenever
  classes are imbalanced (a model that always predicts the majority class can have high accuracy
  and be useless).

**Macro vs. micro vs. weighted averaging**, when you have more than 2 classes (as here — 4
classes): compute precision/recall/F1 *per class*, then combine:
- **Macro-average**: simple, unweighted mean across classes — every class counts equally
  regardless of how many examples it has.
- **Micro-average**: pool all true/false positives/negatives across classes first, then compute
  one global precision/recall/F1 — dominated by whichever class has the most examples.
- **Weighted-average**: like macro, but weighted by each class's support (example count).

This project reports **macro-F1** as its primary metric, deliberately, over plain accuracy. The
4 classes here are close to balanced (`class counts: {'left_fist': 230, 'right_fist': 220,
'both_fists': 224, 'both_feet': 226}`) but not perfectly, and macro-F1 additionally penalizes a
model that does well on 3 classes and badly on a 4th much more visibly than accuracy would — a
model that nails `both_feet` and flounders on `left_fist` shouldn't get full credit just because
`both_feet` happens to have slightly more examples.

---

<a name="part-e"></a>
## Part E — Deep learning fundamentals, from tensors to backprop

This part assumes literally nothing beyond Python. Every concept builds on the previous one.

### E1. Tensors, and why not just use NumPy arrays

A PyTorch **`Tensor`** is, at the data level, extremely similar to a NumPy `ndarray` — a
multidimensional array of numbers with a fixed shape and dtype. The difference that matters is
**autograd**: a `Tensor` can optionally track every operation performed on it, building a
**computational graph**, so that PyTorch can later compute the *gradient* of some downstream
value (typically a loss) with respect to it, automatically, via the chain rule — this is what
makes training possible without hand-deriving derivatives for every architecture. Tensors also
run natively on GPUs (not used in this project — training runs on CPU, since the whole dataset
and model are small enough that a GPU wouldn't meaningfully help, and `torch.device("cpu")` is
hardcoded in `train_cnn`).

**Autograd, concretely**: when you build a tensor with `requires_grad=True` (or, more commonly,
when a tensor is produced by an operation on a model's *parameters*, which always have
`requires_grad=True`), PyTorch records the operation. Calling `.backward()` on a scalar (e.g. the
loss) walks that recorded graph backward, computing `d(loss)/d(param)` for every parameter that
participated, via repeated application of the **chain rule** — and stores the result in each
parameter's `.grad` attribute. This is what "backpropagation" *is*, mechanically: reverse-mode
automatic differentiation over a graph of tensor operations. You never write a derivative by
hand for this project's model; you write the *forward* computation, and PyTorch derives the
backward pass for you.

### E2. `nn.Module` — the standard pattern for a model

Every PyTorch model subclasses `torch.nn.Module` and follows one convention:
- **`__init__`**: declare the *layers* the model owns (each layer itself contains learnable
  parameters — weight tensors with `requires_grad=True`).
- **`forward(self, x)`**: define how input flows through those layers to produce output. This is
  the actual computation graph — PyTorch calls `forward` when you call the model like a function
  (`model(x)` — not `model.forward(x)` directly, because `__call__` also handles some bookkeeping
  like train/eval mode hooks).

```python
class EEGCNN(nn.Module):
    def __init__(self, n_channels, n_classes, dropout=0.5, n_spatial=32):
        super().__init__()
        self.spatial = nn.Sequential(...)   # layers declared here
        ...
    def forward(self, x):
        ...                                  # computation defined here
        return self.head(self.pool(self.temporal(self.spatial(x))))
```

`model.parameters()` recursively yields every learnable tensor owned by every sub-module —
that's what an optimizer iterates over to know what to update, and it's how
`sum(p.numel() for p in model.parameters())` (used throughout this repo and its tests to count
parameters) works: `.numel()` is "number of elements" in a tensor (e.g. a `(32, 64, 1)` weight
tensor has `32*64*1 = 2048` elements).

### E3. Parameters vs. buffers

Not every tensor a layer owns is a trainable **parameter**. `BatchNorm1d`, for instance, owns:
- **Parameters** (trained by gradient descent): `weight` and `bias` — a learned per-channel
  scale and shift, applied *after* normalization.
- **Buffers** (updated by a running-average rule during training, *not* by gradient descent, and
  frozen during evaluation): `running_mean` and `running_var` — a running estimate of each
  channel's mean/variance across the whole training set, used at inference time instead of a
  single batch's statistics (more on this in E8).

This distinction matters for parameter counting: `sum(p.numel() for p in model.parameters())`
counts `weight`/`bias` but **not** `running_mean`/`running_var` — which is why the parameter
math in Part F (4,100 total) only includes convolution weights and BatchNorm's learned
scale/shift, not its running statistics.

### E4. 1D convolution, from first principles

A **convolution** layer slides a small learnable window (the **kernel** or **filter**) across
the input and, at every position, computes a weighted sum (dot product) of the input values
under the window. `nn.Conv1d` operates on `(batch, channels, length)` tensors — exactly the
`(900, 64, 560)` shape this project's epoch tensor already has.

For one output channel, at one output position, the operation is:
```
output[position] = sum over (input_channel, kernel_offset) of
                        weight[input_channel, kernel_offset] * input[input_channel, position + kernel_offset]
```
— i.e. a dot product between the kernel and the input values it currently overlaps, repeated at
every valid position as the kernel slides along the time axis. Doing this for every output
channel (each with its own independent kernel) and every position produces the full output
tensor.

**Key parameters:**
- `kernel_size` — how many time samples the window spans.
- `padding` — how many zero-valued samples to add to each end of the input before sliding,
  controlling the output length. With `padding = (kernel_size - 1) / 2` (for an odd kernel size)
  and `stride=1`, the output length exactly equals the input length — called **"same" padding**.
  This repo's temporal layer uses `kernel_size=25, padding=12` — and `12 = (25-1)/2` exactly, so
  the 560-sample input produces a 560-sample output. This is worth being able to derive on a
  whiteboard: the general formula is
  `L_out = floor((L_in + 2·padding - dilation·(kernel_size - 1) - 1) / stride) + 1`; with
  `dilation=1, stride=1, padding=(kernel_size-1)/2`, the `2·padding` term exactly cancels
  `(kernel_size-1)`, leaving `L_out = L_in`.
- `stride` — how many positions the window moves each step (1 here — the default, and what's
  used everywhere in this model; a stride > 1 would downsample the output).
- `bias` — whether to add a learned per-output-channel constant after the dot product. This repo
  sets `bias=False` on every `Conv1d`, because a `BatchNorm1d` follows each one, and batch
  norm's own learned shift (`bias` in the batch-norm sense — see E8) makes a separate
  convolution bias term redundant (it would just get subtracted back out by the normalization
  that immediately follows it) — a small but real efficiency/cleanliness convention.

**The weight tensor's shape**, for a `Conv1d(in_channels, out_channels, kernel_size, groups=g)`,
is `(out_channels, in_channels / g, kernel_size)`. This one formula is enough to derive every
parameter count in this model's architecture — see Part F.

### E5. Grouped and depthwise convolution — the `groups` parameter

A standard (`groups=1`) convolution's each output channel looks at **every** input channel — the
weight tensor is `(out_channels, in_channels, kernel_size)`, and one dense `Conv1d(64, 64,
kernel_size=7)` layer over all 64 raw EEG channels costs `64 × 64 × 7 = 28,672` parameters, all
in one layer (this is the exact "~28k parameters in the first layer alone" figure quoted in this
project's own architecture docstring, as a cautionary comparison).

`groups=g` splits both the input channels and the output channels into `g` independent groups,
and each output channel only ever looks at the input channels **within its own group** — the
weight tensor shrinks to `(out_channels, in_channels/g, kernel_size)`. The extreme case,
`groups = in_channels` (one group per input channel), is called a **depthwise convolution**: each
input channel gets its own independent, small filter, with zero mixing across channels within
this layer.

This project's temporal layer is a slightly generalized depthwise convolution:
```python
nn.Conv1d(n_spatial, width, kernel_size=25, padding=12, groups=n_spatial, bias=False)
# n_spatial=32, width=64  ->  groups=32, so each of the 32 input channels
# produces exactly 2 (=64/32) independent output channels — a "depth multiplier" of 2.
```
Weight shape: `(64, 32/32, 25) = (64, 1, 25)` → `64 × 1 × 25 = 1,600` parameters — dramatically
fewer than a dense convolution mixing all 32 channels together would cost (`32×64×25 = 51,200`),
and *semantically* the right structure too: this layer's job is "apply a learned band-pass-like
filter independently to each already-spatially-combined channel," which is exactly what a
depthwise (per-channel-independent) convolution *is*, structurally.

### E6. 1×1 convolution — a learned linear combination across channels

A convolution with `kernel_size=1` doesn't look at neighboring time samples at all — at every
single time position, it just computes a weighted sum **across channels**. This is mathematically
identical to applying the same linear transformation (matrix multiply) independently to every
time step. This project's spatial layer is exactly this:

```python
nn.Conv1d(n_channels, n_spatial, kernel_size=1, bias=False)   # 64 electrodes -> 32 components
```

At every time sample, this computes `32` new "virtual channels," each a learned weighted
combination of all 64 real electrodes. This is the CNN's stand-in for **spatial filtering** —
the exact category of technique (of which CSP, Common Spatial Patterns, is the classic
hand-designed version — see Part J) that motor-imagery BCI research uses to find the linear
combination of electrodes that best separates two conditions. Weight shape: `(32, 64, 1)` →
`32 × 64 = 2,048` parameters.

### E7. Batch Normalization

`nn.BatchNorm1d(num_features)`, for `(batch, channels, length)` input, normalizes each channel
**independently**, computing that channel's mean and variance *across the batch and length
dimensions together* (i.e. over every value seen for that channel, at every time step, across
every example in the current mini-batch), then rescales to zero mean/unit variance, then applies
a **learned** per-channel `weight` (scale) and `bias` (shift):

```
y = weight * (x - batch_mean) / sqrt(batch_var + eps) + bias
```

**Why it helps**: without it, as a network trains, the distribution of activations flowing into
each layer keeps shifting as earlier layers' weights change (sometimes called "internal
covariate shift," though the precise mechanism of *why* batch norm helps is still debated in the
literature — the practical effect is well established regardless: it lets you train faster, with
higher learning rates, and more reliably). It also gives the model a per-channel scale/shift it
can *learn* to set optimally, rather than being at the mercy of whatever scale upstream
computation happened to produce.

**Train mode vs. eval mode — this is a classic interview trap.** During training
(`model.train()`), batch norm uses the *current mini-batch's* mean/variance, and simultaneously
updates a running exponential-moving-average estimate of the mean/variance across the whole
training process (stored in the `running_mean`/`running_var` buffers from E3). During evaluation
(`model.eval()`), it stops using the current batch's statistics — which would be unstable for a
batch of size 1, and would make predictions for the same input depend on *what else happens to
be in the same batch*, an obviously undesirable inconsistency — and instead uses the frozen
`running_mean`/`running_var` learned during training. **Forgetting to call `model.eval()` before
evaluation/inference is one of the single most common PyTorch bugs**, and this repo is careful
about it: `predict()` calls `model.eval()` internally, and `_evaluate()` (used for validation
during training) does too — both decorated with `@torch.no_grad()` as well (E13).

### E8. Dropout

`nn.Dropout(p)`, during training only, randomly zeroes each element of its input independently
with probability `p` (here `p=0.5`), and rescales the surviving elements by `1/(1-p)` to keep
the expected sum roughly unchanged. This is a **regularization** technique: it prevents the
network from becoming overly reliant on any single feature/neuron, because that feature might be
"turned off" on any given training step, forcing the rest of the network to develop somewhat
redundant, robust representations rather than fragile specific reliance. Like batch norm, it
behaves differently in train vs. eval mode: `model.eval()` disables dropout entirely (uses all
features, no masking), which is also why the eval/train mode distinction is so important to get
right.

In this project, dropout is applied to the **pooled log-power vector** — the compact 64-number
summary produced right before the final linear classifier — not to the raw convolutional feature
maps. The code comment explains the reasoning: "Dropout acts on the pooled log-power vector,
i.e. it drops whole component/band features — the same granularity at which the classical models
see the data." In other words, dropout here randomly hides entire learned "channel × band"
features from the classifier on each training step, which is a close structural analogue to
training the classical models on a random subset of their 320 band-power columns each round — a
deliberate design echo, not a coincidence.

### E9. Activation functions, and *why this project deliberately removes them*

An **activation function** applies a nonlinear transformation after a linear operation
(convolution or linear layer). Without any nonlinearity anywhere, stacking multiple linear
layers is mathematically no more expressive than a single linear layer (composing linear
functions produces another linear function) — nonlinearities are what let a deep network
represent complex, non-linear decision boundaries at all.

Common choices: **ReLU** (`max(0, x)` — cheap, but "dies" for negative inputs since gradient is
exactly zero there) and **ELU** (smooth, negative-side saturates to `-1` rather than a hard
zero, tends to help optimization in some settings).

**This project's central, non-obvious architectural decision**: both convolution stages (spatial
and temporal) are left **linear** — batch norm only, no activation function between them at all.
The reasoning, straight from the code's own comment, and worth being able to explain fluently in
an interview:

> "A spatial filter for oscillatory power is a signed weighted sum of electrodes and a band-pass
> is a signed FIR kernel; a rectifier between them destroys the cancellation both depend on, and
> the squaring in `LogVarPool` supplies the non-linearity instead. Adding ELU here measurably
> collapses validation loss onto epoch ~3."

Unpacked: both a spatial (CSP-like) filter and a band-pass FIR filter are **linear operators
whose whole mechanism is signed addition and cancellation** — e.g. a band-pass filter works by
having kernel weights that alternate sign so that, at unwanted frequencies, positive and
negative contributions cancel out, leaving only the target frequency band's contribution intact.
Inserting a ReLU or ELU between the spatial and temporal stages would clip negative values to
zero (or near-zero) at every single time step *before* that cancellation can happen — actively
destroying the exact mechanism these filters rely on to work. The composition of two linear
operators (spatial-mix, then temporal-filter) is *itself* still just a linear operator overall
(spatially-filtered, band-passed voltage) — nonlinearity isn't needed here because the
**pooling** step (E10) supplies the network's one nonlinearity, at the *right* place: after
filtering is complete, not in the middle of it. This was verified empirically, not just argued
theoretically — the earlier ELU-in-the-middle version's validation loss stopped improving after
epoch 3, a concrete, measured consequence of getting this wrong, and is guarded going forward
by a code comment plus (implicitly) the parameter-budget test.

### E10. Global pooling, and `LogVarPool` specifically

**Pooling** collapses a `(batch, channels, time)` tensor down to `(batch, channels)` — one
number per channel, summarizing the whole time axis — right before the final classifier, which
needs a fixed-size vector regardless of how long the input window was (this is also *why* the
model is agnostic to input window length — `test_forward_is_window_length_agnostic` checks
exactly this: the same model accepts 160-, 320-, and 560-sample windows unchanged, because
global pooling adapts to whatever length arrives).

This project's pooling layer is not the common `AdaptiveAvgPool1d` or `MaxPool1d` — it's a
custom, three-line module:

```python
class LogVarPool(nn.Module):
    def forward(self, x):
        return torch.log(x.pow(2).mean(dim=-1) + 1e-6)
```

`x.pow(2).mean(dim=-1)` is literally **mean squared value over time** — the exact definition of
signal *power* used throughout Part B (and demonstrated by the very same "power scales with
squared amplitude" physics as the DSP-side band-power feature, B10). Taking the log matches the
DSP-side `log_band_power` (B9) for the same distributional reason. In other words: **`LogVarPool`
is the neural-network equivalent of "compute log band power," expressed as a differentiable
operation instead of an FFT-based one.** This is the single most important sentence for
understanding the whole architecture's design philosophy — see Part F's closing summary.

Two tests pin this down precisely:
```python
def test_logvar_pool_computes_log_mean_square():
    x = torch.tensor([[[3.0, -3.0, 3.0, -3.0]]])   # every value's square is 9
    torch.testing.assert_close(LogVarPool()(x), torch.log(torch.tensor([[9.0 + 1e-6]])))

def test_logvar_pool_tracks_oscillation_amplitude():
    """Doubling amplitude must add log(4) to the pooled value."""
    ...
    delta = (LogVarPool()(2 * wave) - LogVarPool()(wave)).item()
    assert delta == pytest.approx(float(np.log(4.0)), abs=1e-3)
```
The second test is a direct neural-network analogue of the DSP test in B10 (`test_
power_scales_with_squared_amplitude`) — the same physical law (power ∝ amplitude²), verified on
both sides of the pipeline.

### E11. Loss functions — `CrossEntropyLoss`

For multi-class classification, `nn.CrossEntropyLoss` is the standard choice. The model's final
linear layer produces **logits** — raw, unbounded real numbers, one per class, *not*
probabilities. `CrossEntropyLoss` internally applies **softmax** (`softmax(z)_i = exp(z_i) /
sum_j exp(z_j)`, which converts arbitrary real numbers into a proper probability distribution
that sums to 1) and then computes the **negative log-likelihood** of the true class under that
distribution: `loss = -log(p_true_class)`. Two facts worth knowing cold:
- If the model is confident and correct (`p_true_class` near 1), loss is near 0.
- If the model is confident and *wrong* (`p_true_class` near 0), loss shoots toward infinity —
  this is what makes the loss a much more informative training signal than accuracy: accuracy
  can't distinguish "slightly wrong" from "catastrophically, confidently wrong," but the loss
  can and does, which is exactly the signal gradient descent needs.

You never call `softmax` yourself in this codebase before computing the loss —
`nn.CrossEntropyLoss` does it internally (combining `LogSoftmax` and `NLLLoss` in one numerically
stable operation) — but you *do* need `argmax` on the raw logits to get a predicted class label
for evaluation, since softmax is monotonic (doesn't change which class has the highest score):
`predict()` calls exactly `model(xb).argmax(1)`.

### E12. Optimizers — SGD, Adam, and why `AdamW` specifically

**Gradient descent**, at its simplest: nudge every parameter a small step in the direction that
*decreases* the loss, repeatedly — `param -= learning_rate * param.grad`. **Stochastic** gradient
descent (SGD) does this using a small random mini-batch's gradient estimate rather than the full
dataset's, trading a noisier gradient estimate for far cheaper, far more frequent updates.

**Adam** (Adaptive Moment Estimation) improves on plain SGD by tracking, per parameter, a
running average of both the gradient itself (**momentum** — smooths out noisy step directions,
like a ball rolling downhill accumulating velocity) and the *squared* gradient (an adaptive,
per-parameter learning-rate scaling — parameters with consistently large gradients get smaller
effective steps, and vice versa, so no single global learning rate has to be perfectly tuned for
every parameter simultaneously). Adam is the default optimizer choice for the overwhelming
majority of modern deep learning work because it's robust and fast-converging with minimal
tuning.

**`AdamW`** (used here: `torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)`) is
a specific, important fix to plain Adam's handling of **weight decay** (L2 regularization — a
penalty that shrinks weights toward zero each step, discouraging any single weight from growing
very large, which reduces overfitting). In plain Adam, if you add an L2 penalty to the loss the
"normal" way, that penalty term gets folded into Adam's adaptive per-parameter scaling — meaning
the *effective* amount of regularization each parameter receives depends on that parameter's own
gradient history, in an unintended and hard-to-reason-about way. `AdamW` **decouples** weight
decay from the gradient-based update entirely — it applies a simple, direct
`param -= lr * weight_decay * param` shrinkage step, separately from (and unaffected by) the
adaptive-moment update. This is a genuinely well-known, citable improvement (Loshchilov &
Hutter, 2017, "Decoupled Weight Decay Regularization") and a good one to mention by name if
asked "why AdamW and not Adam."

This project uses a comparatively **strong** weight decay, `1e-2` (10× larger than the more
common `1e-4`–`1e-3` default), with the comment "strong decay: ~900 epochs total is a small
corpus" — directly connecting the hyperparameter choice back to the overfitting risk discussed
throughout Part D2/E9: a small dataset needs more aggressive regularization to keep an
otherwise-flexible model from memorizing it.

### E13. Training loop mechanics: epochs, batches, `DataLoader`, `@torch.no_grad()`

- **Epoch** (in the deep-learning sense — a different, overloaded use of the word from "EEG
  trial/epoch" in Part B!) = one full pass through the entire training set.
- **Batch** = a subset of the training set processed together in one forward+backward pass
  (`batch_size=32` here).
- **`TensorDataset` + `DataLoader`** (`torch.utils.data`): `TensorDataset` wraps `(X, y)` tensors
  so they can be indexed together as `(x_i, y_i)` pairs; `DataLoader` iterates over a dataset in
  batches, optionally shuffling order each epoch (`shuffle=True` for training — so the model
  doesn't see the same batch composition/order every epoch, which would let it partially
  memorize batch-order-dependent quirks; `shuffle=False` for validation — order doesn't matter
  there and determinism is preferable).
- **`torch.Generator().manual_seed(seed)`** passed to the training `DataLoader`: controls exactly
  which shuffle order is produced, for reproducibility (E15).
- **`@torch.no_grad()`** — a decorator/context manager that disables gradient tracking for
  everything inside it. Used on `_evaluate()` and `predict()` because those functions never call
  `.backward()` — building the computational graph anyway would waste memory and compute for
  nothing. This is a standard, important performance habit: *any* inference-only code path should
  be wrapped in `torch.no_grad()`.

The core loop, annotated:
```python
for epoch in range(1, cfg.epochs + 1):
    model.train()                      # dropout on, batch norm uses batch stats
    for xb, yb in train_loader:
        optimiser.zero_grad()          # clear old gradients (they accumulate by default!)
        loss = criterion(model(xb), yb)
        loss.backward()                # compute all parameter gradients via autograd
        optimiser.step()               # apply the update rule (AdamW's) using those gradients

    val_loss, val_acc = _evaluate(model, val_loader, criterion, device)   # model.eval() inside
```
**`optimiser.zero_grad()` is not optional** — PyTorch *accumulates* gradients into `.grad` by
default across multiple `.backward()` calls (useful for gradient accumulation over very large
effective batch sizes, but a footgun if forgotten in an ordinary loop, since stale gradients
from the previous batch would otherwise get added to the new ones).

### E14. Early stopping

Training for a fixed, large number of epochs risks exactly the overfitting curve described in
D2: training loss keeps falling, but validation loss starts *rising* again once the model begins
memorizing training-set-specific noise. **Early stopping** watches validation loss every epoch
and stops training once it hasn't improved for `patience` consecutive epochs — restoring the
weights from whichever epoch actually had the *best* validation loss, not the weights from the
final epoch trained:

```python
if val_loss < best_loss - 1e-4:
    best_loss, best_epoch, stale = val_loss, epoch, 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
else:
    stale += 1
    if stale >= cfg.patience:
        break
...
if best_state is not None:
    model.load_state_dict(best_state)
```

A few details worth being able to explain:
- `val_loss < best_loss - 1e-4` uses a small **improvement threshold**, not a bare `<`, so
  negligible floating-point-noise "improvements" don't reset the patience counter and let
  training drag on forever without meaningful progress.
- `best_state = {k: v.detach().clone() ...}` — a **deep copy** of every parameter tensor at the
  best-so-far epoch. `.detach()` removes it from the autograd graph (it's a checkpoint, not a
  value that should ever have gradients computed through it); `.clone()` makes an independent
  copy so subsequent training doesn't mutate the tensors this checkpoint is holding onto (Python
  variables normally *reference* the same underlying tensor storage — without `.clone()`, this
  "checkpoint" would silently keep updating itself as training continued, defeating the entire
  purpose).
- `cfg.patience = 25` — training tolerates up to 25 epochs of no improvement before giving up,
  a deliberately generous window since validation loss on a small dataset is noisy and can
  plateau or wobble briefly before continuing to improve. There's a dedicated test,
  `test_early_stopping_halts_before_the_epoch_cap`, that trains with `patience=3` and a
  200-epoch cap and asserts training actually stopped early (`len(history) < 200`) — proving
  the mechanism *fires*, not merely that it doesn't crash.

This project's real full training run illustrates all of this concretely: `TrainConfig.epochs =
150` was the *cap*, but the actual run stopped at **epoch 126** (best epoch was **101** — 25
epochs of patience elapsed with no further improvement, then training halted and the epoch-101
weights were restored).

### E15. Reproducibility — seeding everything, and why it's still not bulletproof

```python
torch.manual_seed(cfg.seed)
np.random.seed(cfg.seed)
generator = torch.Generator().manual_seed(cfg.seed)     # controls DataLoader shuffling
```
Neural network training involves several independent sources of randomness — weight
initialization, dropout masks, batch shuffling order — each with its own random number generator
that needs seeding for a run to be exactly reproducible. `test_training_is_reproducible` checks
this end-to-end: training the same model twice from the same seed produces byte-identical
predictions.

Full determinism across *different machines or hardware* is a harder, separate guarantee that
this project doesn't claim — floating-point summation order can differ across CPU architectures
or thread counts in ways that produce tiny (last-bit) numerical differences even with every seed
fixed identically; this is a well-known, genuinely hard problem in ML reproducibility (and is
part of *why* `tests/test_export.py`'s ONNX parity check uses a numerical tolerance for the CNN
rather than requiring bit-exact logits — see Part H).

---

<a name="part-f"></a>
## Part F — This project's CNN, line by line

Now assemble every piece from Part E into the actual architecture, with the exact parameter
math, so you can reconstruct and explain this model on a whiteboard.

```python
class EEGCNN(nn.Module):
    def __init__(self, n_channels: int, n_classes: int, dropout: float = 0.5, n_spatial: int = 32):
        super().__init__()
        width = n_spatial * 2                                  # = 64

        self.spatial = nn.Sequential(
            nn.Conv1d(n_channels, n_spatial, kernel_size=1, bias=False),   # (32, 64, 1)
            nn.BatchNorm1d(n_spatial),                                    # weight+bias: 32+32
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(n_spatial, width, kernel_size=25, padding=12, groups=n_spatial, bias=False), # (64, 1, 25)
            nn.BatchNorm1d(width),                                        # weight+bias: 64+64
        )
        self.pool = LogVarPool()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, n_classes))  # (4, 64) + 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        x = (x - mean) / (std + 1e-8)                                     # per-epoch standardisation
        return self.head(self.pool(self.temporal(self.spatial(x))))
```

**Shape trace, for `n_channels=64, n_classes=4`, on a `(batch, 64, 560)` input:**

| Step | Operation | Output shape |
|---|---|---|
| input | raw epoch | `(B, 64, 560)` |
| normalize | per-epoch/channel `(x-mean)/std` | `(B, 64, 560)` |
| `spatial` | `Conv1d(64→32, k=1)` + BN | `(B, 32, 560)` |
| `temporal` | depthwise `Conv1d(32→64, k=25, groups=32)` + BN | `(B, 64, 560)` |
| `pool` | `LogVarPool`: `log(mean(x², dim=time))` | `(B, 64)` |
| `head` | Dropout, `Linear(64→4)` | `(B, 4)` — the logits |

**Exact parameter count (matches `4,100` quoted throughout the report and tests):**

| Layer | Weight shape | Params |
|---|---|---|
| `spatial` Conv1d | `(32, 64, 1)` | `32×64×1 = 2,048` |
| `spatial` BatchNorm1d(32) | weight(32) + bias(32) | `64` |
| `temporal` Conv1d (depthwise, groups=32) | `(64, 1, 25)` | `64×1×25 = 1,600` |
| `temporal` BatchNorm1d(64) | weight(64) + bias(64) | `128` |
| `head` Linear(64→4) | weight(4,64) + bias(4) | `4×64 + 4 = 260` |
| **Total** | | **4,100** |

(Running-mean/running-var buffers in the two `BatchNorm1d` layers are not counted — they're
buffers, not trainable parameters, per E3.)

**Why `forward` normalizes per-epoch, per-channel, before anything else**: `(x - mean) / (std +
1e-8)` here computes each epoch's own mean/std across the time axis, per channel — *not* a
global training-set statistic (unlike `StandardScaler`, which is fit once on training data and
reused). This makes the model **invariant to each recording's absolute gain** — different
subjects, sessions, or even electrode-impedance drift within one session can shift EEG's overall
amplitude scale without changing the *shape* of the signal that actually carries information, and
this normalization removes that nuisance variable before the model does anything else with it.
It also has a very practical deployment consequence: because normalization is *inside* the
model, the exported ONNX graph accepts **raw volts directly**, with no separate scaler artifact
to ship, version, and keep in sync (see Part H) — `test_cnn_export_accepts_raw_volt_scale_inputs`
verifies exactly this by feeding realistic ~1e-5-volt-scale data through the exported graph.
`+ 1e-8` guards against division by zero on a flat (e.g. disconnected) channel, verified directly
by `test_flat_channel_does_not_produce_nan`.

**The one-sentence summary that ties Parts A, B, and E together**: this architecture is a
*differentiable, learnable* re-implementation of the classical band-power pipeline —
`spatial` learns a CSP-like electrode combination, `temporal` learns a band-pass-like filter,
and `LogVarPool` computes exactly the log band power that `src/features.py::log_band_power`
computes via Welch's method — except every one of those steps is *learned from data* rather than
hand-specified. Understanding that equivalence is the key to understanding both *why* the naive
128k-parameter version failed (it had no such prior baked in, and not enough data to discover
one from scratch) and *why* the redesigned 4.1k-parameter version still didn't clearly beat the
hand-crafted features at this small a data size (see Part J) — it converged toward roughly the
same representation the classical pipeline starts from for free, rather than past it.

---

<a name="part-g"></a>
## Part G — Experiment design and evaluation methodology

### G1. Why every model must see identical folds

`src/evaluate.py::make_folds` generates the fold split **once** and every model — CNN, Random
Forest, SVM — is evaluated on exactly the same `(train_idx, test_idx)` pairs. This is the
machine-learning analogue of a **controlled experiment**: if each model were evaluated on a
*different* random split, any observed difference in score could be caused by the model, *or* by
one split happening to be luckier than another — with identical folds, that confound is removed,
and any measured difference is attributable to the model alone. This also enables (though this
project doesn't formally run one) a **paired statistical test** — e.g. a paired t-test across the
5 fold-level score differences — which is more powerful than comparing independent samples,
precisely because pairing controls for per-fold difficulty variation.

### G2. Two evaluation regimes, and what each one actually measures

Covered in depth in Part D3, but worth restating as the core *methodological* contribution of
this project's evaluation design: reporting **both** trial-level (`StratifiedKFold`) and
subject-level (`StratifiedGroupKFold`) results is what surfaces the most interesting finding in
the whole project — the model ranking **flips** between the two regimes (Part J). A single
number can't reveal that; two carefully chosen, deliberately different evaluation protocols can.

### G3. Reading this project's actual confusion matrices

From `results/REPORT.md`, the SVM's pooled confusion matrix (rows = true class, columns =
predicted class):

```
                left_fist  right_fist  both_fists  both_feet
left_fist         118         83          20           9
right_fist          87        112          11          10
both_fists          23         11         123          67
both_feet           15         19          49         143
```

Two patterns worth being able to point out in an interview: (1) `left_fist` and `right_fist` are
confused with **each other** far more than either is confused with `both_fists`/`both_feet` (118
vs 83 within the fist pair, vs. 20+9 leaking to the other pair) — consistent with Part A3's
physiology: left vs. right fist differ mainly in *which hemisphere* desynchronizes, a spatial
distinction, while fist-vs-feet differ in a different, more separable way (feet imagery recruits
the vertex/`Cz` area rather than lateral `C3`/`C4`). (2) `both_fists` and `both_feet` show a
similar within-pair confusion pattern (67 and 49 off-diagonal between them) — the model finds
the fist-pair-vs-feet-pair distinction easier than the left-vs-right distinction *within* each
pair, again consistent with left/right being a subtler spatial-lateralization cue than
fist-vs-feet's more different cortical location.

### G4. Why 5 folds over 900 examples is not a significance test

`results/REPORT.md` states this explicitly, and it's an important intellectual-honesty point to
be able to raise unprompted in an interview: with only 5 fold-level scores per model, and fold
standard deviations in the 0.01–0.05 range on macro-F1 scores that are themselves only ~0.07
apart at most, this comparison has enough statistical power to distinguish "roughly comparable"
from "clearly broken," but **not** enough to make a confident claim like "model A is
significantly better than model B at p<0.05." Being able to say this unprompted — rather than
overclaiming a ranking as more certain than the data supports — is exactly the kind of
scientific-honesty signal an interviewer is listening for.

---

<a name="part-h"></a>
## Part H — ONNX and model deployment

### H1. What ONNX is and why it exists

**ONNX (Open Neural Network Exchange)** is an open, framework-agnostic file format for
describing a trained model as a static **computational graph**: a list of typed input/output
tensors and a sequence of standard mathematical operations ("ops" — e.g. `Conv`, `MatMul`,
`Relu`, `Gemm`) connecting them, plus the learned weight values baked in as constants. The point
is portability: a model trained in PyTorch (or scikit-learn, TensorFlow, etc.) can be exported
once to this common format and then *run* by any ONNX-compatible runtime, in any language — C++,
C#, Java, JavaScript, Rust — **without that runtime needing PyTorch, Python, or any of the
original training-time dependencies installed at all.** This matters enormously for deployment:
a production serving environment (a mobile app, an embedded device, a low-latency microservice)
often cannot or should not carry a full Python + PyTorch stack.

### H2. `torch.onnx.export` — tracing, and the dynamic-batch-axis trick

```python
def export_cnn(model, n_channels, n_samples, out_path):
    dummy = torch.zeros(1, n_channels, n_samples, dtype=torch.float32)
    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["eeg_window"], output_names=["logits"],
        dynamic_axes={"eeg_window": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, do_constant_folding=True,
    )
```

`torch.onnx.export` works by **tracing**: it runs the model *once*, forward, on the `dummy`
input, and records every tensor operation that actually executed, then serializes that recorded
sequence of operations as the ONNX graph. (This has a real, general gotcha worth knowing: tracing
only captures the path actually taken for the *specific* dummy input used — a model containing a
Python `if` statement that branches on a tensor's *value* could trace incorrectly for other
inputs that would have taken the other branch. This model has no such data-dependent control
flow, so tracing captures it faithfully regardless of what dummy input is used.)

By default, a traced graph bakes in the exact shape of whatever dummy input you used — here,
batch size 1. `dynamic_axes` overrides that for the named axis (`0`, the batch dimension),
telling ONNX Runtime that dimension is variable — so the exported graph can be run on a batch of
1 epoch or 180 epochs without re-exporting. `test_cnn_export_has_a_dynamic_batch_axis` verifies
this directly by running the same exported graph at batch sizes 1, 5, and 13 and checking the
output shape tracks each one correctly.

`opset_version=17` pins which version of the ONNX operator specification to target — ONNX
evolves over time (new ops get added, some get refined), and pinning a specific version is
standard practice for reproducible exports, the same instinct as pinning a package version in
`requirements.txt`. `do_constant_folding=True` lets the exporter pre-compute any purely
constant subexpressions once at export time rather than repeating that computation on every
inference call — a free, correctness-preserving optimization.

### H3. `skl2onnx` — converting a scikit-learn `Pipeline` to ONNX

```python
def export_sklearn(model, n_features, out_path):
    from skl2onnx import to_onnx
    onx = to_onnx(model, np.zeros((1, n_features), dtype=np.float32),
                   options={id(model): {"zipmap": False}}, target_opset=17)
    out_path.write_bytes(onx.SerializeToString())
```

`skl2onnx` walks a fitted scikit-learn estimator (here, the whole `Pipeline` — `StandardScaler`
followed by `SVC`) and converts each step into its ONNX-op equivalent: `StandardScaler` becomes
elementwise subtract-then-divide ops using the fitted `mean_`/`scale_` as baked-in constants; the
fitted `SVC`'s support vectors, dual coefficients, and kernel parameters become the inputs to an
ONNX `SVMClassifier` op that reproduces the RBF-kernel decision function exactly. The whole
pipeline collapses into **one** ONNX graph — the consumer of the exported file never needs to
know it started life as two separate scikit-learn objects.

`zipmap=False` is a `skl2onnx`-specific option worth understanding: by default, `skl2onnx`
wraps a classifier's probability output as a *sequence of dictionaries* (one `{class: prob}` dict
per example) — a very "Pythonic," scikit-learn-flavored output shape that doesn't translate
cleanly outside Python. Setting `zipmap=False` keeps the output as a plain 2D tensor `(n_samples,
n_classes)` instead — the natural, language-agnostic shape any ONNX Runtime consumer (in any
language) can use directly.

### H4. Parity verification — and why the tolerance differs by model type

```python
LOGIT_TOLERANCE = 1e-4

def verify_parity(onnx_path, x_test, native_preds, is_cnn, native_logits=None):
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {session.get_inputs()[0].name: x_test.astype(np.float32)})
    onnx_preds = outputs[0].argmax(1) if is_cnn else np.asarray(outputs[0]).ravel()
    agreement = float((onnx_preds == native_preds).mean())
    ...
    if is_cnn and native_logits is not None:
        max_diff = float(np.abs(outputs[0] - native_logits).max())
        if max_diff >= LOGIT_TOLERANCE:
            raise AssertionError(...)
    if agreement != 1.0:
        raise AssertionError(...)
```

`onnxruntime.InferenceSession` loads the `.onnx` file and executes it — this is the ONNX
*runtime*, a completely separate, independent engine from PyTorch or scikit-learn, deliberately
used here to genuinely prove the exported artifact is self-sufficient (running it back through
PyTorch would only prove the export round-trips within the same library, not that it works
standalone).

**Two different correctness bars, and the reason they're different is itself an interview-worthy
point:**
- **Classical models (Random Forest / SVM)**: `skl2onnx` translates the fitted model's *exact
  decision rules* (fixed thresholds, fixed support vectors and coefficients) into equivalent
  ONNX ops — there's no floating-point-order-dependent computation like there is in a neural
  network's convolution/normalization stack, so predictions must match the native scikit-learn
  model's predictions **exactly** — `assert report["label_agreement"] == 1.0`, checked (and
  verified true on the real 180-example test set) with zero tolerance.
- **The CNN**: floating-point arithmetic is not perfectly associative — `(a + b) + c` can differ
  in its last bit from `a + (b + c)` — and ONNX Runtime's execution engine is free to fuse,
  reorder, or vectorize operations differently from PyTorch's own execution engine, especially
  across a stack of convolutions and batch-norm layers. This produces tiny (last few decimal
  digits) numerical differences in the raw logits, which is expected and acceptable — hence a
  numerical tolerance (`1e-4`) on the logits themselves — but the tolerance check exists
  precisely so you can be confident those tiny differences never actually **flip which class
  wins** (`argmax`), which is separately checked with `agreement == 1.0`, exact-match, same as
  the classical models. In other words: *tolerate float noise, never tolerate a different
  prediction.*

There is also a dedicated negative test, `test_parity_check_rejects_a_mismatch`, which feeds in
deliberately wrong predictions and asserts `verify_parity` actually raises — proving the
validator isn't a check that silently passes no matter what (a check that can't fail is worse
than no check at all, because it creates false confidence).

### H5. Which model actually got exported, and how the choice is made

```python
def best_model_name(csv_path=None, scheme="trial") -> str:
    table = pd.read_csv(csv_path)
    table = table[table["fold_scheme"] == scheme]
    winner = table.sort_values("macro_f1_mean", ascending=False).iloc[0]["model"]
    return NAME_FROM_PRETTY.get(winner, winner)
```

The export script **reads the winner out of `results/model_comparison.csv`** rather than having
a hard-coded model name anywhere in the export code. This is a small but genuinely good software
design choice worth calling out: it means the exported artifact is *always* guaranteed to track
whatever the measured comparison actually found — if the CV numbers changed on a re-run (more
subjects added, a bug fixed, a hyperparameter tuned), `make run` would automatically export the
new winner with no code change required, rather than silently continuing to export a now-stale
hard-coded choice. In this project's actual run, that was the **SVM (RBF)** on the band-power
features — exported to `models/model.onnx`, verified with **exact** label agreement on all 180
held-out test epochs, and independently re-verified by loading the `.onnx` file in a fresh
process and reproducing the identical 0.5667 test accuracy using *only* ONNX Runtime — no
scikit-learn involved at all in that final check.

---

<a name="part-i"></a>
## Part I — Software engineering practices used here

### I1. The testing pyramid, and this repo's four test files

A standard mental model for organizing a test suite by scope and speed:

```
        ▲  fewer, slower, broader
        │
   integration tests    ← tests/test_integration.py  (real download, tiny end-to-end run)
        │
     unit tests          ← test_features.py, test_models.py, test_export.py
        │
        ▼  many, fast, narrow
```

**Unit tests** each verify one function/class in isolation, using small, fast, synthetic inputs
with a known correct answer (pure sine waves for DSP correctness in Part B10; a hand-picked
class-separated random matrix for the classical pipelines in D-adjacent tests) — they run in
seconds, need no network, and pinpoint *exactly* what broke when one fails.

**The integration test** (`tests/test_integration.py::test_full_pipeline_end_to_end`) runs the
*actual* pipeline — download-or-skip a real subject, real preprocessing, real feature
extraction, all three models trained on tiny budgets (a couple of CNN epochs, 10 trees), a real
cross-validation pass, a real ONNX export and parity check — proving the pieces *actually
compose correctly together*, which unit tests, by design, cannot prove (each unit test mocks
away or bypasses everything except the one function it targets; only running the whole thing
catches an interface mismatch between two correctly-unit-tested pieces).

`pytest.ini` registers a custom marker so the two categories can be run separately:
```ini
[pytest]
markers =
    integration: end-to-end pipeline run over real data (slow, needs network on first run)
```
```python
pytestmark = pytest.mark.integration     # at the top of test_integration.py
```
`pytest -m "not integration"` (used for the fast, everyday `make test`) skips the integration
test; `pytest -m integration` runs *only* it. This is a standard, important pattern for keeping
a fast feedback loop for everyday development while still having a genuine, real, end-to-end
proof-of-life test available (e.g. in CI, or before a release) — running every test on every
save would be far too slow if the slow ones always ran too.

**Skip vs. fail** — the integration test's data fixture calls `pytest.skip(...)` (not
`pytest.fail`) if the network is unavailable and no cached data exists:
```python
try:
    x, y, groups, channels = build_dataset([SUBJECT])
except Exception as exc:
    pytest.skip(f"could not obtain subject data: {exc}")
```
This is a deliberate distinction: a **failure** should mean "the code is broken"; a **skip**
should mean "this test's precondition (network access) genuinely couldn't be met, independent of
whether the code works" — conflating the two would make CI failures ambiguous between "we broke
something" and "the network was down," which is exactly the kind of flaky-test signal that
erodes trust in a test suite over time.

### I2. `@pytest.mark.parametrize` — one test function, many cases

```python
@pytest.mark.parametrize("freq,expected", [
    (2.0, "delta"), (6.0, "theta"), (10.0, "alpha"), (20.0, "beta"), (35.0, "low_gamma"),
])
def test_pure_tone_lands_in_its_own_band(freq, expected):
    ...
```
Rather than five copy-pasted near-identical test functions, `parametrize` runs the *same* test
body once per listed `(freq, expected)` pair, each reported as its own separate pass/fail in
`pytest`'s output (`test_pure_tone_lands_in_its_own_band[10.0-alpha]`, etc.) — DRY (don't repeat
yourself) applied to tests, with no loss of per-case diagnostic granularity.

### I3. Why synthetic data for unit tests, not real EEG

Every unit test in `test_features.py` and `test_models.py` uses **synthetic** signals — pure sine
waves, Gaussian noise, hand-constructed class-separated feature matrices — never a real `.edf`
file. This is deliberate, for three compounding reasons: (1) **speed** — no filtering/epoching of
real multi-megabyte recordings, so the whole unit suite runs in ~13 seconds; (2) **determinism
and known ground truth** — a synthetic 10 Hz sine wave's band power is analytically predictable,
so the test can assert an *exact* expected relationship, where real EEG's "correct answer" is
itself uncertain; (3) **no network dependency** — unit tests must be runnable offline, on a
laptop with no internet, in CI with no PhysioNet access, every single time.

### I4. Idempotent, incremental pipelines (the Makefile)

```makefile
$(EPOCHS):
	$(PYTHON) -m src.data_loading
$(FEATURES): $(EPOCHS)
	$(PYTHON) -m src.features
...
run: onnx
```
This is standard `make` dependency-graph usage: each target's recipe only needs to run if its
declared **prerequisite file** is newer than its own output file (or its output doesn't exist
yet) — so re-running `make run` after only touching, say, the CNN architecture doesn't
needlessly re-download or re-preprocess data that hasn't changed. Combined with `mne`'s own
download-skip-if-present behavior (Part C2), the whole pipeline is idempotent end-to-end: safe,
and reasonably fast, to re-run repeatedly during development.

One concrete, real gotcha hit while building this project: the ONNX export stage originally had
a `make` target literally named `export` — but `export` is a **reserved word in GNU Make**
(used for exporting a variable into the sub-shell environment, same concept as shell `export`),
so a target with that name silently breaks `make`'s parser. The fix was simply renaming the
target to `onnx`. Small, very real example of "the tool's reserved-word list is part of the API
surface you need to know," the same category of gotcha as accidentally naming a Python variable
`list` or `type`.

### I5. `.gitignore` choices, and why some artifacts are tracked and others aren't

```gitignore
data/raw/            # ~180 MB of downloaded .edf files — rebuilt by `make data`, not source
data/processed/      # derived .npz tensors — rebuilt by `make features`
models/*.pt
models/*.joblib      # intermediate fitted models — rebuilt by `make train`
```
`models/model.onnx` and everything in `results/` **are** tracked. The guiding principle: **track
what's expensive or impossible to regenerate deterministically without re-running the whole
pipeline, or what *is* the actual deliverable being handed to someone else; don't track what's a
cheap, mechanical byproduct of running a command that's already checked in.** The final ONNX
export and the comparison report/chart are the actual project deliverables someone cloning this
repo would want available immediately without waiting ~40 minutes for a full pipeline re-run;
the intermediate `.pt`/`.joblib` files are not — they're fully and deterministically
reconstructable from the tracked code plus the (also-regenerable, cached) raw data.

### I6. Commit hygiene — small, logical, buildable-at-each-step commits

The repo's git history (visible via `git log --oneline`) moves through the pipeline in stages —
data loading, feature extraction, each model, evaluation, ONNX export, tests, then the
architecture-redesign fix — rather than a single giant "add everything" commit. This matters
practically, not just stylistically: `git bisect` (binary-searching commit history to find which
commit introduced a bug) is only useful if intermediate commits are individually meaningful and
(ideally) working states; a single giant commit makes history-based debugging tools useless.

---

<a name="part-j"></a>
## Part J — The result, and why it came out this way

### J1. The headline numbers (verified by an actual run of the full pipeline)

5-fold cross-validation, 900 epochs, 10 subjects, 4 classes (chance = 0.250):

| Model | Trial-level macro-F1 | Subject-held-out macro-F1 |
|---|---|---|
| **SVM (RBF)** on band power | **0.551 ± 0.024** | 0.237 ± 0.027 |
| 1D CNN on raw epochs | 0.482 ± 0.027 | **0.279 ± 0.048** |
| Random Forest on band power | 0.450 ± 0.014 | 0.211 ± 0.039 |

### J2. Answer 1 — did the CNN beat the classical baselines, in the usual sense?

**No.** In the standard, "trial-level" evaluation setting most papers report by default, the RBF
SVM on hand-crafted band power wins by 0.069 macro-F1 (about 14% relative). The reason ties
directly back to Part A3 and Part F's closing summary: band power in the mu/beta range is not an
arbitrary feature choice, it is *the* known biomarker for this exact task — a strong domain prior
installed for free, with zero training examples spent learning it. The CNN has to *discover*
something at least that good from raw voltage using only ~540 training examples (roughly 135 per
class), and the architecture changes that made the CNN merely *competitive* — the spatial 1×1
mixdown, the depthwise band-pass-like temporal filter, the log-mean-square pooling — are all,
explicitly, moves *toward* re-deriving that same prior from scratch, not something fundamentally
beyond it.

### J3. Answer 2 — but the ranking flips under the harder, more honest test

Under subject-grouped folds — no subject ever appears in both train and test — the **CNN leads**,
and degrades the *least* from the trial-level number (−0.203 vs. the SVM's −0.314). The proposed
mechanism, worth being able to state clearly: the band-power feature table is indexed by
*electrode*, and a given electrode's *resting* mu/beta amplitude varies substantially across
different people (skull thickness, electrode impedance, individual physiology) — so a classifier
trained on absolute per-electrode power from nine subjects is, in part, learning those nine
individuals' personal baselines, which don't transfer to a tenth. The CNN's spatial layer instead
learns a *combination* of electrodes, and its per-epoch standardization (Part F) removes each
recording's own absolute gain — pushing what reaches the classifier closer to a **relative**
spatial pattern than an absolute per-channel power level, which is inherently more likely to
generalize across individuals.

The honest caveat, stated in both the report and worth repeating unprompted in an interview: all
subject-independent numbers here sit close to chance (0.250) — the best is 0.279 macro-F1 — so
this is a **directional finding about which representation transfers better**, not a claim that
any of these models constitute a usable cross-subject decoder as-is.

### J4. The overfitting war story, as a complete narrative

Worth being able to tell this as one coherent story end-to-end, since it demonstrates hands-on
debugging of a real deep-learning failure mode rather than just textbook knowledge of it:

1. **First architecture**: three stacked dense `Conv1d` blocks (64→64→128→128 channels, kernels
   7/5/3), global average pooling, small dense head — a conventional, "reasonable-looking" CNN,
   with **128,000 parameters**.
2. **Symptom**: training accuracy climbed to 0.79; validation accuracy stayed at 0.34 (barely
   above the 0.25 chance floor) — and validation *loss* actually got *worse* every single epoch
   from the very first one. Early stopping (correctly) fired almost immediately, since epoch 1
   was, by definition, the "best" validation loss the model ever achieved — so the final
   exported model was, in effect, an untrained network guessing near chance.
3. **Diagnosis**: 128k parameters trained on 540 examples is a catastrophic
   parameters-to-examples ratio (roughly 237 parameters per training example) — the textbook
   definition of a model with enough capacity to memorize the training set outright rather than
   learn a generalizable pattern (Part D2).
4. **Fix**: redesign around the spatial/temporal factorization described in Parts E5–E10,
   cutting the model to **4,100 parameters** (roughly a 30× reduction) — and, just as important,
   removing the ReLU/ELU activation between the spatial and temporal stages once it was measured
   to independently hurt convergence (Part E9).
5. **Result**: held-out test macro-F1 went from **0.19** (worse than random guessing on some
   folds, since a degenerate always-one-class model can score below chance-level macro-F1) to
   **0.53** — competitive with, if ultimately slightly behind, the classical baselines.
6. **Guardrail added**: `test_model_stays_within_its_parameter_budget` — a regression test that
   fails if a future, well-intentioned "let's add more layers" change silently regrows the
   parameter count past a hard ceiling, turning a one-time diagnosis into a permanently enforced
   constraint rather than institutional knowledge that could be forgotten.

---

<a name="part-k"></a>
## Part K — Numbers to know cold

| Quantity | Value | Where it comes from |
|---|---|---|
| Sampling rate | 160 Hz | native rate of the eegmmidb recordings |
| Nyquist frequency | 80 Hz | `sfreq / 2` |
| Band-pass filter | 1–40 Hz | `config.L_FREQ, config.H_FREQ` |
| Notch filter | 60 Hz | US mains frequency |
| Epoch window | 0.5–4.0 s post-cue | `config.TMIN, config.TMAX` |
| Epoch length | 560 samples (3.5 s) | `config.EPOCH_SAMPLES` |
| Channels | 64 | standard 10-10 montage |
| Classes | 4 (chance = 0.250) | left_fist, right_fist, both_fists, both_feet |
| Subjects used | 10 (S001–S010) | `config.SUBJECTS` |
| Total epochs | 900 | ~90 per subject |
| Welch segment length | 160 samples = 1 s | → 1 Hz frequency resolution |
| Welch overlap | 50% (default) | 6 segments per 560-sample epoch |
| Frequency bands | delta 1–4, theta 4–8, alpha 8–13, beta 13–30, low-gamma 30–40 Hz | `config.BANDS` |
| Feature table shape | (900, 320) | 64 channels × 5 bands |
| Train/val/test split | 540 / 180 / 180 | 60/20/20 stratified |
| CV folds | 5 | `config.N_FOLDS` |
| Random Forest | 500 trees, `max_features="sqrt"` (≈18), `min_samples_leaf=2` | `src/models/classical.py` |
| SVM | RBF kernel, `C=10.0`, `gamma="scale"` | `src/models/classical.py` |
| CNN parameters | 4,100 | see Part F table |
| CNN spatial components | 32 | `n_spatial` |
| CNN temporal kernel | 25 samples ≈ 156 ms | `kernel_size=25` |
| CNN optimizer | AdamW, `lr=1e-3`, `weight_decay=1e-2` | `TrainConfig` |
| CNN dropout | 0.5 | `TrainConfig.dropout` |
| CNN early-stop patience | 25 epochs | `TrainConfig.patience` |
| Actual training run | stopped at epoch 126, best = epoch 101 | real run log |
| SVM (RBF) trial-level macro-F1 | 0.551 ± 0.024 | winner |
| 1D CNN trial-level macro-F1 | 0.482 ± 0.027 | |
| Random Forest trial-level macro-F1 | 0.450 ± 0.014 | |
| 1D CNN subject-level macro-F1 | 0.279 ± 0.048 | winner in this regime |
| ONNX opset | 17 | `torch.onnx.export`, `skl2onnx` |
| ONNX label agreement | 1.0 (exact) for all three models | `results/onnx_parity.json` |
| ONNX logit tolerance (CNN only) | 1e-4 | `export_onnx.LOGIT_TOLERANCE` |
| First (failed) CNN attempt | 128,000 params, val macro-F1 ≈ 0.19 | war story, Part J4 |

---

<a name="part-l"></a>
## Part L — Interview Q&A drill

Rapid-fire, organized by topic. Cover the answer, then check yourself.

**Neuroscience / signal source**

**Q: What does an EEG electrode actually measure?**
A: The summed, volume-conducted postsynaptic potentials of large populations of synchronously
active cortical pyramidal neurons beneath it, conducted through the skull/scalp — not individual
neuron spikes. Amplitude at the scalp is on the order of microvolts.

**Q: What is event-related desynchronization (ERD) and why does it let you classify motor
imagery from EEG at all?**
A: A measurable *drop* in mu (8–13 Hz) and beta (13–30 Hz) band power over sensorimotor cortex,
starting shortly after movement or imagined-movement onset, and it's **contralateral** —
imagining right-hand movement desynchronizes the *left* hemisphere. That spatial+spectral
signature is the actual, well-replicated biomarker this whole project is trying to detect.

**Q: Why exclude the executed-movement runs (3/7/11, 5/9/13) and only use the imagery runs?**
A: Real movement produces large EMG (muscle) artifact that would let a model detect movement
execution rather than motor *imagery*, inflating accuracy without measuring the intended task.

**Q: Why does `T1`/`T2` need a `(run, annotation)` lookup instead of a simple annotation-to-label
map?**
A: The same annotation code means different things in different runs (in fist runs, T1/T2 = left/
right fist; in feet runs, T1/T2 = both fists/both feet) — encoding that as one dictionary keyed
on the pair makes the ambiguity structurally impossible to mishandle.

**Digital signal processing**

**Q: State the Nyquist theorem and connect it to this project's filter design.**
A: You must sample at ≥2× the highest frequency you want to represent without aliasing. At
160 Hz sampling, Nyquist is 80 Hz; the band-pass filter's 40 Hz upper edge leaves headroom below
Nyquist for the filter's roll-off, and 40 Hz is well above where cortical signal of interest
(delta through low-gamma) lives anyway.

**Q: Why notch-filter before band-pass filtering, not after?**
A: The band-pass filter's transition band isn't a perfect wall; leftover large-amplitude 60 Hz
mains noise could smear into the passband during that roll-off if it isn't removed first.

**Q: FIR vs. IIR — which does this project use and why?**
A: FIR (`fir_design="firwin"`), because it can be designed with exactly linear phase — every
frequency delayed equally — which avoids frequency-dependent timing distortion of exactly the
kind of ERD onset-timing information the project cares about; IIR is cheaper but has nonlinear
phase and potential instability.

**Q: What is common average referencing and why apply it after filtering, not before?**
A: Subtract, at each time sample, the mean across all 64 electrodes from every electrode — it
approximates a reference-free measurement by removing signal common to every channel. Applied
after filtering so a channel's un-filtered drift/artifact doesn't get folded into the shared
average that every other channel is then corrected against.

**Q: Explain Welch's method and why it's preferred over a plain FFT periodogram here.**
A: Split the signal into overlapping windowed segments, compute each segment's periodogram, and
average them — trading frequency resolution for much lower-variance PSD estimates than one
whole-epoch FFT would give, because averaging several roughly-independent noisy estimates
reduces variance the same way averaging repeated measurements does.

**Q: With `nperseg=160` at 160 Hz sampling, what's the frequency resolution, and why was that
segment length chosen?**
A: `Δf = fs/nperseg = 1 Hz` — fine enough to separate delta (1–4 Hz) from theta (4–8 Hz) while
still leaving several overlapping segments per 560-sample epoch to average for variance
reduction; a much shorter segment would be too coarse to separate the bands, a much longer one
would leave nothing to average.

**Q: Why integrate the PSD with the trapezoidal rule instead of just summing the bin values in a
band?**
A: `np.trapz` approximates the physical area under the continuous PSD curve, so the resulting
"band power" is independent of the frequency resolution (`Δf`) chosen upstream — a plain sum
would implicitly depend on how many bins happened to land in the band.

**Q: Why log-transform band power before feeding it to the SVM/RF?**
A: EEG power is roughly log-normally distributed (positive, right-skewed, multiplicative in
nature); the log makes it closer to Gaussian, which matters directly for the RBF kernel, whose
similarity measure is a function of Euclidean distance and implicitly assumes comparable,
roughly-symmetric feature scales.

**Q: Physically, why does doubling a signal's amplitude quadruple its power?**
A: Power is (informally) the time-average of the signal squared; scaling amplitude by `k` scales
the squared signal — and hence its average, the power — by `k²`. `k=2 → 4×` power. (Parseval's
theorem, informally.)

**Classical ML**

**Q: Why does the Random Forest need no feature scaling but the SVM does?**
A: A tree split ("feature > threshold?") is invariant to monotonic rescaling of that one
feature — multiplying a column by 1000 doesn't change which threshold best separates classes.
The RBF kernel's similarity is literally a function of Euclidean distance across *all* features
simultaneously, so an unscaled large-magnitude feature would dominate every distance
calculation regardless of its actual informativeness.

**Q: Why must `StandardScaler` live inside the `sklearn.Pipeline`, not be applied to the whole
dataset before splitting?**
A: To prevent data leakage — fitting the scaler on the full dataset (including what will become
the test set) lets test-set statistics influence the transformation applied to training data,
optimistically biasing CV scores. Inside the pipeline, `.fit()` on each CV fold only ever sees
that fold's training data.

**Q: How does a Random Forest decorrelate its individual trees, and why does that matter?**
A: Two mechanisms: bootstrap sampling (each tree trains on a different random resample of the
data) and random feature subsampling at each split (`max_features="sqrt"` here — considering
only ~18 of 320 features per split). Averaging only reduces variance if the things being
averaged aren't making the same mistakes; decorrelating the trees is what makes that averaging
actually pay off.

**Q: What do the SVM hyperparameters `C` and `gamma` control?**
A: `C` is the soft-margin penalty — larger `C` fits training data harder (less regularization,
more overfitting risk), smaller `C` allows a wider, simpler margin. `gamma` controls the RBF
kernel's notion of "closeness" — larger `gamma` means only very nearby points count as similar
(tighter, more overfitting-prone boundary), smaller `gamma` means a smoother, simpler boundary.

**Q: Explain precision, recall, and why F1 uses the harmonic mean rather than the arithmetic
mean.**
A: Precision = TP/(TP+FP) ("of what I called positive, how much was right"); recall = TP/(TP+FN)
("of what actually was positive, how much did I catch"). The harmonic mean punishes imbalance
between the two much more sharply than the arithmetic mean would — a model with precision 1.0,
recall 0.01 looks fine on an arithmetic mean (~0.5) but correctly scores near 0 on F1.

**Q: Macro vs. micro vs. weighted F1 — what's the difference and which does this project use?**
A: Macro = simple unweighted mean of per-class F1 (every class counts equally); micro = pool all
TP/FP/FN across classes first, dominated by the largest class; weighted = macro weighted by each
class's support. This project reports macro-F1, so a model that nails one class and flounders on
another can't hide behind that one class having slightly more examples.

**Q: What is stratified group k-fold, and why does this project use it in addition to plain
stratified k-fold?**
A: It guarantees every example sharing a group label (subject ID here) lands entirely in one
fold, never split across train/test — closing a data-leakage path where a model could partly
succeed by memorizing an individual subject's idiosyncratic signature rather than the general
task pattern. Reported alongside plain stratified k-fold because the plain version's
higher number overstates how well a model generalizes to a genuinely new person.

**Deep learning**

**Q: What is autograd, mechanically?**
A: PyTorch records every operation performed on a tensor with `requires_grad=True` as a
computational graph; calling `.backward()` on a scalar (the loss) walks that graph in reverse,
applying the chain rule at each recorded operation to compute `d(loss)/d(param)` for every
parameter, storing the result in `.grad`. This is what "backpropagation" is.

**Q: Derive the output length of a Conv1d with `kernel_size=25, padding=12, stride=1` on a
560-sample input.**
A: General formula `L_out = floor((L_in + 2p - d(k-1) - 1)/s) + 1`. With `d=1, s=1,
p=(k-1)/2=12`: `2p` exactly cancels `(k-1)`, leaving `L_out = L_in = 560` — "same" padding.

**Q: What does the `groups` parameter in `Conv1d` do, and what's a depthwise convolution?**
A: It splits input and output channels into independent groups, so each output channel only
looks at input channels in its own group — weight tensor shrinks from `(out, in, k)` to
`(out, in/groups, k)`. `groups = in_channels` is the extreme case ("depthwise") — each input
channel gets its own independent filter with zero cross-channel mixing in that layer.

**Q: What does a 1×1 convolution compute?**
A: At every time step independently, a learned weighted sum across channels — mathematically
identical to applying the same linear (matrix) transform at every time position. In this
project it's the CNN's learned analogue of a spatial (CSP-like) filter across electrodes.

**Q: Explain batch normalization's train-mode vs. eval-mode behavior, and why forgetting
`model.eval()` is a classic bug.**
A: In train mode, BN normalizes using the *current mini-batch's* mean/variance and updates a
running exponential-moving-average of those statistics. In eval mode, it uses the frozen running
statistics instead, so predictions don't depend on whatever else happens to be in the same
batch. Forgetting `.eval()` before inference means predictions become batch-composition-
dependent and dropout stays active — a very common, often-silent correctness bug.

**Q: Why does this project's CNN deliberately have *no* activation function between its spatial
and temporal convolution stages?**
A: Both stages are, structurally, linear signal-processing operators (a spatial filter is a
signed weighted sum; a band-pass filter is a signed FIR kernel) whose mechanism depends on
signed cancellation between positive and negative contributions. A ReLU/ELU between them would
clip negative values before that cancellation can happen, destroying the filtering mechanism —
verified empirically: adding ELU there measurably collapsed validation loss onto epoch 3.

**Q: What does `LogVarPool` compute, and how does it relate to the classical feature pipeline?**
A: `log(mean(x², dim=time) + eps)` — log mean-squared activation over time, i.e. log signal
power, per channel. It's a differentiable, learned re-implementation of exactly the "log band
power via Welch" feature the classical models are handed directly — the network's single
nonlinearity, placed deliberately after filtering rather than in the middle of it.

**Q: `CrossEntropyLoss` — what does it compute, and why do you not call softmax yourself first?**
A: It applies softmax internally (converting logits to a probability distribution) then computes
negative log-likelihood of the true class, in one numerically stable fused operation. Calling
softmax yourself first and then this loss would double-apply it and give wrong gradients.

**Q: Why `AdamW` instead of plain Adam with an L2 penalty added to the loss?**
A: In plain Adam, an L2 penalty added to the loss gets folded into Adam's adaptive per-parameter
gradient scaling, so the *effective* regularization strength each parameter receives becomes
gradient-history-dependent in an unintended way. AdamW decouples weight decay into a separate,
direct `param -= lr · weight_decay · param` shrinkage step, independent of the adaptive moments.

**Q: How does early stopping work here, and what does `best_state = {k: v.detach().clone()...}`
guard against?**
A: Track validation loss every epoch; if it hasn't improved (beyond a small threshold) for
`patience` consecutive epochs, stop and restore the weights from whichever epoch actually had
the best validation loss — not the final epoch trained. `.detach()` removes the checkpoint from
the autograd graph; `.clone()` makes an independent copy so continued training doesn't mutate
the saved checkpoint's underlying tensor storage.

**Q: Walk through this model's exact parameter count.**
A: Spatial Conv1d `(32,64,1)` = 2,048 + BatchNorm1d(32) = 64 → 2,112. Temporal depthwise
Conv1d `(64,1,25)` = 1,600 + BatchNorm1d(64) = 128 → 1,728. Head Linear `(4,64)`+bias = 260.
Total = 4,100.

**Q: This model started at 128k parameters and failed badly. What exactly went wrong and what
fixed it?**
A: 128k parameters on 540 training examples (~237 params/example) is a severe overfitting
setup — training accuracy hit 0.79 while validation accuracy stayed at 0.34 and validation loss
diverged from epoch 1, so early stopping returned an essentially untrained, chance-level model.
The fix was architectural, not just "add more regularization": factorizing into a spatial 1×1
mixdown + depthwise temporal filter + log-power pooling cut parameters to 4,100 (~30×) and
raised held-out macro-F1 from 0.19 to 0.53.

**Experiment design / results**

**Q: Did the CNN beat the classical baselines?**
A: Depends on the evaluation regime — no under trial-level folds (SVM wins by 0.069 macro-F1),
yes under subject-held-out folds (CNN wins and degrades least). This flip, not either single
number, is the project's actual finding.

**Q: Why report both trial-level and subject-grouped cross-validation instead of just one?**
A: Trial-level folds let a model partly succeed via subject-specific memorization (electrode
impedance, personal resting rhythm amplitude), which doesn't reflect how the model would perform
on someone genuinely new; subject-grouped folds remove that leakage but are a much harder,
lower-scoring problem. Reporting only one would either overstate real-world transfer (trial-level
alone) or understate what's learnable at all (subject-level alone).

**Q: Why is this comparison explicitly *not* treated as a statistical significance test?**
A: Only 5 fold-level scores per model, with fold standard deviations (0.01–0.05) that are a
meaningful fraction of the gaps between models (~0.03–0.07) — enough to distinguish "roughly
comparable" from "clearly broken," not enough for a confident significance claim.

**Deployment / MLOps**

**Q: What is ONNX and why export to it instead of just shipping the PyTorch/scikit-learn model
directly?**
A: A framework-agnostic serialized computational graph format — lets any ONNX Runtime consumer,
in any language, run the model without installing PyTorch, scikit-learn, or Python at all.
Matters for production environments that can't or shouldn't carry the full training stack.

**Q: Why does the ONNX parity check use exact-match for the classical models but a numerical
tolerance for the CNN?**
A: The classical models' decision rules (fixed thresholds/support vectors) translate to ONNX ops
deterministically with no floating-point-order sensitivity, so predictions must match exactly.
The CNN's convolution/batchnorm stack involves floating-point operations that ONNX Runtime may
execute in a different order than PyTorch, causing tiny last-digit numerical differences in
logits — tolerated up to `1e-4`, but the predicted *class* (argmax) is still required to match
exactly, same as the classical models.

**Q: Why does the export script read the winning model's name from a CSV rather than hard-coding
it?**
A: So the exported artifact always tracks whatever the measured comparison currently shows — if
the underlying numbers change on a future run, the correct model gets exported automatically,
with no code change needed and no risk of silently shipping a stale hard-coded choice.

**Q: Why does `dynamic_axes` matter in the CNN's ONNX export?**
A: Tracing bakes in the exact shape of the dummy input used at export time by default (here,
batch size 1); `dynamic_axes` marks the batch dimension as variable so the same exported graph
can run on any batch size at inference time without re-exporting.

**Testing / engineering**

**Q: Why does the integration test skip rather than fail when the network is unavailable?**
A: To distinguish "the code is broken" (fail) from "a precondition outside the code's control —
network access — wasn't met" (skip); conflating the two makes CI results ambiguous and erodes
trust in the suite.

**Q: Why do unit tests here use synthetic sine waves and random matrices instead of real EEG?**
A: Speed (no real-data filtering/epoching overhead), deterministic known-correct answers (a pure
tone's expected band is analytically predictable, real EEG's isn't), and no network dependency
(unit tests must run offline, every time).

**Q: What's the difference between a unit test and an integration test in this repo, concretely?**
A: Unit tests (`test_features.py`, `test_models.py`, `test_export.py`) each verify one function
in isolation on synthetic data in milliseconds; the integration test
(`test_full_pipeline_end_to_end`) runs the real download-to-export pipeline on one real subject,
proving the pieces compose correctly together — something no amount of individually-passing unit
tests can guarantee on their own.

---

<a name="glossary"></a>
## Glossary

**Aliasing** — high-frequency content misrepresented as a lower frequency due to insufficient
sampling rate; prevented by respecting the Nyquist limit.

**Autograd** — PyTorch's automatic differentiation system; records tensor operations as a graph
and computes gradients via reverse-mode chain-rule application.

**Bagging** — bootstrap aggregating; training multiple models on different random resamples of
the data and combining their outputs, used by Random Forest.

**Batch norm** — a layer that normalizes activations per-channel using batch statistics
(training) or running statistics (eval), then applies a learned scale/shift.

**Bias–variance tradeoff** — the tension between a model too simple to capture real structure
(high bias) and one so flexible it memorizes training-set noise (high variance).

**Confusion matrix** — a grid of true-class vs. predicted-class counts, revealing *which*
classes a model confuses, not just how often it's wrong overall.

**CSP (Common Spatial Patterns)** — the classic hand-designed spatial-filtering technique in
motor-imagery BCI research; this project's CNN spatial layer is a learned analogue of it.

**Data leakage** — information from outside the training set (often, inadvertently, from the
test set) influencing model training or feature computation, inflating apparent performance.

**Depthwise convolution** — a grouped convolution with `groups = in_channels`; each input
channel is filtered independently with no cross-channel mixing in that layer.

**Dropout** — randomly zeroing activations during training as a regularizer; disabled at
evaluation time.

**Early stopping** — halting training once validation loss stops improving for a set number of
epochs, restoring the best-validation-loss checkpoint rather than the final one.

**ERD/ERS** — event-related desynchronization/synchronization; the drop/rebound in mu-beta band
power that accompanies (imagined) movement — the physiological signal this project classifies.

**F1 score** — the harmonic mean of precision and recall.

**FIR / IIR filter** — Finite/Infinite Impulse Response filters; FIR depends only on past
inputs and can have exactly linear phase; IIR uses feedback and is cheaper but nonlinear-phase.

**Kernel trick (SVM)** — computing an implicit high-dimensional dot-product via a kernel
function, without ever constructing that high-dimensional space explicitly.

**Macro/micro/weighted averaging** — three ways to combine per-class metrics into one number;
macro treats classes equally, micro is dominated by the largest class, weighted is support-
weighted macro.

**Nyquist frequency** — half the sampling rate; the highest frequency representable without
aliasing.

**ONNX** — Open Neural Network Exchange; a framework-agnostic serialized model graph format.

**Overfitting** — a model fitting training-set idiosyncrasies (including noise) rather than the
true underlying pattern, producing a large gap between training and validation/test performance.

**Parity check (ONNX)** — verifying that a model run through an independent runtime (ONNX
Runtime) reproduces the original model's predictions.

**Periodogram / Welch's method** — a raw FFT-squared-magnitude PSD estimate (high variance) vs.
the averaged-overlapping-segment PSD estimate Welch's method computes (lower variance).

**Power spectral density (PSD)** — how a signal's power is distributed across frequency.

**RBF kernel** — a radial basis function kernel, `exp(-γ‖x−x'‖²)`, giving similarity that decays
smoothly with Euclidean distance; the default nonlinear SVM kernel.

**Stratification** — splitting data such that each subset preserves the overall class
proportions.

**Stratified group k-fold** — cross-validation that both preserves class balance and keeps all
examples sharing a group label (e.g. subject) entirely within one fold.

**Tensor** — a multidimensional array, as used by PyTorch, augmented with optional automatic-
differentiation tracking (unlike a plain NumPy array).

**Tracing (ONNX export)** — recording the sequence of tensor operations that execute for one
concrete example input, then serializing that recorded sequence as the exported graph.

**Weight decay (decoupled, AdamW)** — a direct, gradient-independent shrinkage of parameters
toward zero each step, regularizing without interacting with Adam's adaptive per-parameter
learning-rate scaling.
