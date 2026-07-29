# Motor imagery classification: model comparison

## Setup

- **Data**: PhysioNet EEG Motor Movement/Imagery, subjects S001-S010, imagery runs [4, 8, 12] (left/right fist) and [6, 10, 14] (both fists/both feet).
- **Classes** (4, chance = 0.250): left_fist, right_fist, both_fists, both_feet.
- **Epochs**: 900 cue-locked windows, 0.5-4.0 s post-cue, 64 channels at 160 Hz (560 samples).
- **Preprocessing**: 60 Hz notch, 1.0-40.0 Hz band-pass, common-average reference.
- **Features**: log band power (Welch, 1 s segments) in delta/theta/alpha/beta/low-gamma per channel = 320 columns for the classical models. The CNN reads the raw epoch tensor instead.
- **Validation**: 5-fold stratified CV. All models receive identical fold indices.

## Headline result (trial-level folds)

| model | fold_scheme | accuracy_mean | accuracy_std | macro_f1_mean | macro_f1_std | n_folds |
|---|---|---|---|---|---|---|
| SVM (RBF) | trial | 0.5511 | 0.0244 | 0.5513 | 0.0240 | 5 |
| 1D CNN | trial | 0.4822 | 0.0262 | 0.4824 | 0.0270 | 5 |
| Random Forest | trial | 0.4522 | 0.0147 | 0.4496 | 0.0142 | 5 |

**SVM (RBF) wins** on macro-F1 (0.551 +/- 0.024), ahead of 1D CNN by 0.069 (14.3% relative).

## Subject-independent result (folds grouped by subject)

No subject appears in both train and test here. This is the number that matters if the model has to work on a person it has never seen.

| model | fold_scheme | accuracy_mean | accuracy_std | macro_f1_mean | macro_f1_std | n_folds |
|---|---|---|---|---|---|---|
| 1D CNN | subject | 0.3189 | 0.0201 | 0.2790 | 0.0475 | 5 |
| SVM (RBF) | subject | 0.2833 | 0.0161 | 0.2372 | 0.0268 | 5 |
| Random Forest | subject | 0.2589 | 0.0269 | 0.2109 | 0.0395 | 5 |

## Per-class precision / recall and confusion matrices (trial-level folds)

### 1D CNN

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| left_fist | 0.553 | 0.522 | 0.537 | 230 |
| right_fist | 0.484 | 0.473 | 0.478 | 220 |
| both_fists | 0.398 | 0.446 | 0.421 | 224 |
| both_feet | 0.507 | 0.487 | 0.497 | 226 |

Confusion matrix (pooled over folds):

| true \ predicted | left_fist | right_fist | both_fists | both_feet |
|---|---|---|---|---|
| **left_fist** | 120 | 40 | 44 | 26 |
| **right_fist** | 37 | 104 | 41 | 38 |
| **both_fists** | 36 | 45 | 100 | 43 |
| **both_feet** | 24 | 26 | 66 | 110 |

### Random Forest

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| left_fist | 0.393 | 0.391 | 0.392 | 230 |
| right_fist | 0.351 | 0.336 | 0.343 | 220 |
| both_fists | 0.493 | 0.473 | 0.483 | 224 |
| both_feet | 0.559 | 0.606 | 0.582 | 226 |

Confusion matrix (pooled over folds):

| true \ predicted | left_fist | right_fist | both_fists | both_feet |
|---|---|---|---|---|
| **left_fist** | 90 | 94 | 24 | 22 |
| **right_fist** | 104 | 74 | 24 | 18 |
| **both_fists** | 20 | 30 | 106 | 68 |
| **both_feet** | 15 | 13 | 61 | 137 |

### SVM (RBF)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| left_fist | 0.486 | 0.513 | 0.499 | 230 |
| right_fist | 0.498 | 0.509 | 0.503 | 220 |
| both_fists | 0.606 | 0.549 | 0.576 | 224 |
| both_feet | 0.624 | 0.633 | 0.629 | 226 |

Confusion matrix (pooled over folds):

| true \ predicted | left_fist | right_fist | both_fists | both_feet |
|---|---|---|---|---|
| **left_fist** | 118 | 83 | 20 | 9 |
| **right_fist** | 87 | 112 | 11 | 10 |
| **both_fists** | 23 | 11 | 123 | 67 |
| **both_feet** | 15 | 19 | 49 | 143 |

## Discussion

### Did the learned model beat the classical baselines? No

On trial-level folds the CNN reaches 0.482 macro-F1 against 0.551 for the best classical baseline, a margin of -0.069. Fold-to-fold standard deviation is 0.027 for the CNN and 0.024 for that baseline, so on this dataset at this size, the CNN does **not** earn its complexity.

That answer is specific to the trial-level setting, and it reverses when subjects are held out: there the CNN leads at 0.279 macro-F1 against 0.237 for the best classical baseline. See the fold-scheme section below - it is the most interesting result in this comparison.

### Why

The comparison is really about what the two representations throw away. Welch band power integrates each channel's spectrum into five numbers per band, which discards all phase and all within-window timing: when the event-related desynchronisation starts, how fast mu power falls off, whether the rebound has begun before the window closes. What it keeps is exactly the feature the motor imagery literature says carries most of the signal - sustained mu (8-13 Hz) and beta (13-30 Hz) power lateralised over sensorimotor cortex. That is a strong prior, hand-installed for free.

The CNN gets no such prior, and the interesting part is what it took to make it competitive at all. The first version here was a conventional stack of dense `Conv1d` blocks over all 64 channels, 128k parameters. It drove training accuracy to 0.79 while validation sat at 0.34 and validation loss diverged from the first epoch, so early stopping correctly returned an untrained network at chance. The version measured above is 4.1k parameters: a 1x1 spatial mixdown, depthwise temporal filters, and a log-mean-square pooling layer.

Every one of those changes moves the network *towards* the band-power baseline. A 1x1 spatial convolution is a learned CSP filter; a depthwise temporal kernel is a learned band-pass; log-mean-square pooling is exactly the log band power the classical feature table computes with Welch. What made the CNN work was giving it the same inductive bias the hand-crafted features already had.

So the honest reading is not that the CNN failed to find temporal structure - it is that once the model is small enough to fit this much data, it converges on substantially the same representation the baseline starts from, and then has to spend its remaining freedom learning band edges and spatial filters that the feature pipeline simply asserts for free. At ~900 epochs that trade does not pay. The temporal detail the raw signal still carries beyond band power - onset latency, waveform asymmetry - is evidently either weak in this data or needs more examples to extract than are available.

The two classical models fail differently, which is informative. The RBF SVM works in the full standardised feature space and does well when the discriminative pattern is a smooth combination of many channels; the random forest picks axis-aligned thresholds and is more robust to the many uninformative channels (frontal, occipital) that carry no motor information at all, but it cannot easily express the *contrast* between left- and right-hemisphere power that separates left- from right-fist imagery.

### The gap between the two fold schemes is the real finding

Every model loses ground when subjects are held out entirely: 1D CNN -0.203, Random Forest -0.239, SVM (RBF) -0.314 macro-F1. The best subject-independent model is 1D CNN at 0.279 (chance 0.250).

That drop is the honest headline. Trial-level folds let a model memorise a subject's individual spectral fingerprint - electrode impedance, skull thickness, resting mu amplitude - because trials from that subject also sit in the training fold. Motor imagery topography varies enough between people that a model tuned on nine subjects transfers poorly to a tenth. Any claim about this dataset that quotes only the trial-level number is measuring subject identity as much as imagined movement.

**The ranking also flips.** SVM (RBF) wins within subjects, but 1D CNN wins across them (0.279 vs 0.237 macro-F1), and it degrades least (-0.203 against -0.314). The two schemes are answering different questions, so the honest answer to 'which model is best' is 'for which deployment?'

The mechanism is plausible and worth stating carefully. The band-power table is indexed by *electrode*: column 'C3 alpha' means whatever C3 alpha means for the subject in question, and resting mu amplitude at a given electrode varies several-fold across people. The CNN's spatial layer instead learns a weighted combination of electrodes, and its per-epoch standardisation removes each recording's overall gain, so what reaches the classifier is closer to a relative spatial pattern than an absolute per-channel power. A relative pattern is exactly the kind of feature that survives a change of subject.

The caution is that all subject-independent numbers here sit close to the 0.250 chance line - 1D CNN reaches 0.319 accuracy, the others less - and the fold spread is wide. This is a directional finding about which representation transfers, not a usable cross-subject decoder.

### Practical read

- Ten subjects is small. The ranking here is a statement about this data regime, not about convolutional networks in general; published CNNs that beat band-power baselines on this dataset are typically trained on all 109 subjects.
- The obvious next step for the classical side is CSP (common spatial patterns) before band power - it learns the spatial filters that band power currently has to find channel by channel, and it is the standard strong baseline in this literature.
- The next step for the CNN is more data, augmentation, or subject-adaptive fine-tuning - not a deeper stack. Depth was tried and is what broke it; see the parameter-budget test in `tests/test_models.py`.
- Worth noting that the ranking is close enough, and the fold spread wide enough, that with 5 folds over 900 epochs this comparison should not be read as a significance test. It separates 'roughly comparable' from 'clearly broken', which is the question that was actually asked.

## Files

- `model_comparison.csv` - the table above, both fold schemes.
- `model_comparison.png` - trial-level CV bar chart with fold standard deviation.
- `cv_results.json` - full per-fold scores, per-class metrics and confusion matrices.
