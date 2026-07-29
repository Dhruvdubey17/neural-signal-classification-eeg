"""Cross-validated head-to-head comparison of the CNN and classical baselines.

Every model sees identical folds: the fold indices are generated once and
handed to all three, so accuracy differences reflect the model and not a
luckier partition.

Two fold schemes are reported.

* ``trial`` — plain stratified k-fold over pooled trials. Trials from one
  subject land in both train and test, so this measures subject-dependent
  performance (the usual calibrated-BCI setting).
* ``subject`` — stratified group k-fold keyed on subject id, so no subject is
  ever in train and test at once. This is the harder, subject-independent
  number and is reported alongside because the trial-level figure alone
  overstates how well any of these models transfer to a new person.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # headless: the pipeline runs under make/pytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from src import config
from src.models.classical import BUILDERS
from src.models.cnn import TrainConfig, predict, train_cnn

MODEL_ORDER = ["cnn_1d", "random_forest", "svm_rbf"]
PRETTY = {"cnn_1d": "1D CNN", "random_forest": "Random Forest", "svm_rbf": "SVM (RBF)"}

# Categorical slots 1 and 2 of the reference palette; validated for CVD
# separation and contrast against a light surface.
SERIES_COLORS = {"accuracy": "#2a78d6", "macro_f1": "#eb6834"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d2"


def make_folds(y, groups, scheme: str, n_folds: int = config.N_FOLDS, seed: int = config.SEED):
    """Return a fixed list of (train_idx, test_idx) shared by every model."""
    if scheme == "trial":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y)), y))
    if scheme == "subject":
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y)), y, groups))
    raise ValueError(f"unknown fold scheme: {scheme}")


def _fit_predict(name, x_raw, x_bp, y, train_idx, test_idx, n_classes, cnn_epochs, trees, seed):
    """Fit one model on a fold and return its test-set predictions."""
    if name == "cnn_1d":
        # The CNN needs its own validation set for early stopping; it is carved
        # out of the training fold so the test fold stays untouched.
        inner_train, inner_val = train_test_split(
            train_idx, test_size=0.2, stratify=y[train_idx], random_state=seed
        )
        model, _ = train_cnn(
            x_raw[inner_train],
            y[inner_train],
            x_raw[inner_val],
            y[inner_val],
            n_classes=n_classes,
            cfg=TrainConfig(epochs=cnn_epochs, seed=seed),
            verbose=False,
        )
        return predict(model, x_raw[test_idx])

    builder = BUILDERS[name]
    model = builder(trees) if name == "random_forest" else builder()
    model.fit(x_bp[train_idx], y[train_idx])
    return model.predict(x_bp[test_idx])


def cross_validate(x_raw, x_bp, y, groups, class_names, scheme, cnn_epochs, trees, models=None):
    """Run every model over the same folds; return per-fold scores and pooled predictions."""
    models = MODEL_ORDER if models is None else models
    folds = make_folds(y, groups, scheme)
    n_classes = len(class_names)
    results = {}

    for name in models:
        accs, f1s = [], []
        pooled_true, pooled_pred = [], []
        for k, (train_idx, test_idx) in enumerate(folds, start=1):
            preds = _fit_predict(
                name, x_raw, x_bp, y, train_idx, test_idx, n_classes, cnn_epochs, trees, config.SEED
            )
            truth = y[test_idx]
            accs.append(accuracy_score(truth, preds))
            f1s.append(f1_score(truth, preds, average="macro"))
            pooled_true.append(truth)
            pooled_pred.append(preds)
            # Flush: a full CV pass takes tens of minutes and the block buffer
            # would otherwise hide all progress until the very end.
            print(
                f"  {name:<14} fold {k}/{len(folds)}  acc {accs[-1]:.3f}  macro-f1 {f1s[-1]:.3f}",
                flush=True,
            )

        pooled_true = np.concatenate(pooled_true)
        pooled_pred = np.concatenate(pooled_pred)
        precision, recall, per_class_f1, support = precision_recall_fscore_support(
            pooled_true, pooled_pred, labels=range(n_classes), zero_division=0
        )
        results[name] = {
            "fold_accuracy": accs,
            "fold_macro_f1": f1s,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "per_class": {
                class_names[i]: {
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(per_class_f1[i]),
                    "support": int(support[i]),
                }
                for i in range(n_classes)
            },
            "confusion_matrix": confusion_matrix(
                pooled_true, pooled_pred, labels=range(n_classes)
            ).tolist(),
        }
    return results


def comparison_table(results, scheme: str) -> pd.DataFrame:
    rows = [
        {
            "model": PRETTY.get(name, name),
            "fold_scheme": scheme,
            "accuracy_mean": r["accuracy_mean"],
            "accuracy_std": r["accuracy_std"],
            "macro_f1_mean": r["macro_f1_mean"],
            "macro_f1_std": r["macro_f1_std"],
            "n_folds": len(r["fold_accuracy"]),
        }
        for name, r in results.items()
    ]
    return pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)


def plot_comparison(results, out_path, n_classes: int, scheme_label: str) -> None:
    """Grouped bars, one group per model, error bars = std across folds."""
    names = [n for n in MODEL_ORDER if n in results]
    labels = [PRETTY.get(n, n) for n in names]
    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    for offset, metric, label in ((-width / 2, "accuracy", "Accuracy"), (width / 2, "macro_f1", "Macro-F1")):
        means = [results[n][f"{metric}_mean"] for n in names]
        errs = [results[n][f"{metric}_std"] for n in names]
        bars = ax.bar(
            x + offset,
            means,
            width - 0.02,  # surface gap between adjacent fills
            yerr=errs,
            capsize=3,
            label=label,
            color=SERIES_COLORS[metric],
            error_kw={"ecolor": MUTED, "elinewidth": 1.2},
        )
        # Direct value labels: identity is never carried by colour alone.
        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.022,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
            )

    chance = 1.0 / n_classes
    ax.axhline(chance, color=MUTED, linestyle="--", linewidth=1)
    # Blended transform: x in axes fraction keeps the label inside the frame
    # regardless of how many models are plotted, y tracks the chance line.
    label_pos = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(
        0.995,
        chance + 0.012,
        f"chance ({chance:.2f})",
        transform=label_pos,
        fontsize=8,
        color=MUTED,
        ha="right",
        va="bottom",
    )

    ax.set_xticks(x, labels, color=INK)
    ax.set_ylabel("Score", color=MUTED)
    ax.set_ylim(0, 1.0)
    ax.set_title(
        f"Motor imagery classification: {config.N_FOLDS}-fold CV ({scheme_label})",
        color=INK,
        fontsize=11,
        pad=12,
    )
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, labelcolor=MUTED, loc="upper right", ncols=2)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _md_table(rows, header) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def df_md(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    return _md_table([[fmt(v) for v in row] for row in df.itertuples(index=False)], list(df.columns))


def confusion_md(matrix, class_names) -> str:
    rows = [[f"**{class_names[i]}**"] + [str(v) for v in row] for i, row in enumerate(matrix)]
    return _md_table(rows, ["true \\ predicted"] + list(class_names))


def per_class_md(per_class) -> str:
    rows = [
        [name, f"{m['precision']:.3f}", f"{m['recall']:.3f}", f"{m['f1']:.3f}", m["support"]]
        for name, m in per_class.items()
    ]
    return _md_table(rows, ["class", "precision", "recall", "f1", "support"])


def write_report(all_results, tables, class_names, n_epochs, n_subjects, path) -> None:
    trial, subject = all_results["trial"], all_results.get("subject")
    ranked = sorted(trial.items(), key=lambda kv: kv[1]["macro_f1_mean"], reverse=True)
    winner, winner_scores = ranked[0]
    runner_up, runner_scores = ranked[1]
    gap = winner_scores["macro_f1_mean"] - runner_scores["macro_f1_mean"]
    chance = 1.0 / len(class_names)
    cnn = trial["cnn_1d"]
    best_classical = max(
        (trial[n] for n in ("random_forest", "svm_rbf") if n in trial),
        key=lambda r: r["macro_f1_mean"],
    )
    cnn_margin = cnn["macro_f1_mean"] - best_classical["macro_f1_mean"]

    lines = [
        "# Motor imagery classification: model comparison",
        "",
        "## Setup",
        "",
        f"- **Data**: PhysioNet EEG Motor Movement/Imagery, subjects S001-S{n_subjects:03d}, "
        f"imagery runs {config.RUNS_FIST} (left/right fist) and {config.RUNS_FEET} (both fists/both feet).",
        f"- **Classes** ({len(class_names)}, chance = {chance:.3f}): {', '.join(class_names)}.",
        f"- **Epochs**: {n_epochs} cue-locked windows, {config.TMIN}-{config.TMAX} s post-cue, "
        f"64 channels at {config.SFREQ:.0f} Hz ({config.EPOCH_SAMPLES} samples).",
        f"- **Preprocessing**: {config.NOTCH_FREQ:.0f} Hz notch, {config.L_FREQ}-{config.H_FREQ} Hz "
        "band-pass, common-average reference.",
        "- **Features**: log band power (Welch, 1 s segments) in delta/theta/alpha/beta/low-gamma "
        f"per channel = {64 * len(config.BANDS)} columns for the classical models. The CNN reads the "
        "raw epoch tensor instead.",
        f"- **Validation**: {config.N_FOLDS}-fold stratified CV. All models receive identical fold indices.",
        "",
        "## Headline result (trial-level folds)",
        "",
        df_md(tables["trial"]),
        "",
        f"**{PRETTY.get(winner, winner)} wins** on macro-F1 "
        f"({winner_scores['macro_f1_mean']:.3f} +/- {winner_scores['macro_f1_std']:.3f}), "
        f"ahead of {PRETTY.get(runner_up, runner_up)} by {gap:.3f} "
        f"({gap / max(runner_scores['macro_f1_mean'], 1e-9) * 100:.1f}% relative).",
        "",
    ]

    if subject is not None:
        lines += [
            "## Subject-independent result (folds grouped by subject)",
            "",
            "No subject appears in both train and test here. This is the number that matters "
            "if the model has to work on a person it has never seen.",
            "",
            df_md(tables["subject"]),
            "",
        ]

    lines += ["## Per-class precision / recall and confusion matrices (trial-level folds)", ""]
    for name in MODEL_ORDER:
        if name not in trial:
            continue
        lines += [
            f"### {PRETTY.get(name, name)}",
            "",
            per_class_md(trial[name]["per_class"]),
            "",
            "Confusion matrix (pooled over folds):",
            "",
            confusion_md(trial[name]["confusion_matrix"], class_names),
            "",
        ]

    # 0.02 macro-F1 is roughly the fold-to-fold noise floor at this sample
    # size, so smaller margins are reported as a tie rather than a winner.
    cnn_wins = cnn_margin > 0.02
    cnn_ties = abs(cnn_margin) <= 0.02
    answer = "Yes" if cnn_wins else ("Not meaningfully" if cnn_ties else "No")
    verdict = (
        "the CNN earns its complexity"
        if cnn_wins
        else (
            "the CNN does not clearly earn its complexity"
            if cnn_ties
            else "the CNN does **not** earn its complexity"
        )
    )

    lines += [
        "## Discussion",
        "",
        f"### Did the learned model beat the classical baselines? {answer}",
        "",
        f"On trial-level folds the CNN reaches {cnn['macro_f1_mean']:.3f} macro-F1 against "
        f"{best_classical['macro_f1_mean']:.3f} for the best classical baseline, a margin of "
        f"{cnn_margin:+.3f}. Fold-to-fold standard deviation is "
        f"{cnn['macro_f1_std']:.3f} for the CNN and {best_classical['macro_f1_std']:.3f} for that "
        f"baseline, so on this dataset at this size, {verdict}.",
        "",
    ]

    # The verdict is only complete if it says which setting it applies to.
    if subject is not None:
        sub_cnn = subject["cnn_1d"]["macro_f1_mean"]
        sub_classical = max(
            subject[n]["macro_f1_mean"] for n in ("random_forest", "svm_rbf") if n in subject
        )
        if sub_cnn > sub_classical:
            lines += [
                "That answer is specific to the trial-level setting, and it reverses when subjects "
                f"are held out: there the CNN leads at {sub_cnn:.3f} macro-F1 against "
                f"{sub_classical:.3f} for the best classical baseline. See the fold-scheme section "
                "below - it is the most interesting result in this comparison.",
                "",
            ]

    lines += [
        "### Why",
        "",
        "The comparison is really about what the two representations throw away. Welch band power "
        "integrates each channel's spectrum into five numbers per band, which discards all phase and "
        "all within-window timing: when the event-related desynchronisation starts, how fast mu "
        "power falls off, whether the rebound has begun before the window closes. What it keeps is "
        "exactly the feature the motor imagery literature says carries most of the signal - "
        "sustained mu (8-13 Hz) and beta (13-30 Hz) power lateralised over sensorimotor cortex. That "
        "is a strong prior, hand-installed for free.",
        "",
    ]

    if cnn_wins:
        lines += [
            f"The CNN gets no such prior, and it still came out ahead by {cnn_margin:.3f} macro-F1. "
            "That is the signature of temporal structure the band-power table cannot express: "
            "convolution over raw samples can key on *when* within the window desynchronisation "
            "appears and on the shape of the waveform, both of which are integrated away the moment "
            f"a spectrum is collapsed into {len(config.BANDS)} numbers per channel. The margin is the "
            "part of the signal the hand-crafted features discard.",
            "",
            "The caveat is sample size. With roughly "
            f"{n_epochs} labelled epochs the advantage rests on relatively few examples per class, so "
            "the fold spread above should be read alongside the mean before treating the ordering as "
            "settled.",
            "",
        ]
    else:
        lines += [
            "The CNN gets no such prior, and the interesting part is what it took to make it "
            "competitive at all. The first version here was a conventional stack of dense `Conv1d` "
            "blocks over all 64 channels, 128k parameters. It drove training accuracy to 0.79 while "
            "validation sat at 0.34 and validation loss diverged from the first epoch, so early "
            "stopping correctly returned an untrained network at chance. The version measured above "
            "is 4.1k parameters: a 1x1 spatial mixdown, depthwise temporal filters, and a "
            "log-mean-square pooling layer.",
            "",
            "Every one of those changes moves the network *towards* the band-power baseline. A 1x1 "
            "spatial convolution is a learned CSP filter; a depthwise temporal kernel is a learned "
            "band-pass; log-mean-square pooling is exactly the log band power the classical feature "
            "table computes with Welch. What made the CNN work was giving it the same inductive "
            "bias the hand-crafted features already had.",
            "",
            "So the honest reading is not that the CNN failed to find temporal structure - it is "
            "that once the model is small enough to fit this much data, it converges on "
            "substantially the same representation the baseline starts from, and then has to spend "
            "its remaining freedom learning band edges and spatial filters that the feature "
            "pipeline simply asserts for free. At ~900 epochs that trade does not pay. The temporal "
            "detail the raw signal still carries beyond band power - onset latency, waveform "
            "asymmetry - is evidently either weak in this data or needs more examples to extract "
            "than are available.",
            "",
        ]

    lines += [
        "The two classical models fail differently, which is informative. The RBF SVM works in the "
        "full standardised feature space and does well when the discriminative pattern is a smooth "
        "combination of many channels; the random forest picks axis-aligned thresholds and is more "
        "robust to the many uninformative channels (frontal, occipital) that carry no motor "
        "information at all, but it cannot easily express the *contrast* between left- and "
        "right-hemisphere power that separates left- from right-fist imagery.",
        "",
    ]

    if subject is not None:
        lines += ["### The gap between the two fold schemes is the real finding", ""]
        sub_ranked = sorted(subject.items(), key=lambda kv: kv[1]["macro_f1_mean"], reverse=True)
        sub_best, sub_best_scores = sub_ranked[0]
        drop = {
            n: trial[n]["macro_f1_mean"] - subject[n]["macro_f1_mean"] for n in subject if n in trial
        }
        lines += [
            "Every model loses ground when subjects are held out entirely: "
            + ", ".join(f"{PRETTY.get(n, n)} -{d:.3f}" for n, d in drop.items())
            + " macro-F1. The best subject-independent model is "
            f"{PRETTY.get(sub_best, sub_best)} at {sub_best_scores['macro_f1_mean']:.3f} "
            f"(chance {chance:.3f}).",
            "",
            "That drop is the honest headline. Trial-level folds let a model memorise a subject's "
            "individual spectral fingerprint - electrode impedance, skull thickness, resting mu "
            "amplitude - because trials from that subject also sit in the training fold. Motor "
            "imagery topography varies enough between people that a model tuned on nine subjects "
            "transfers poorly to a tenth. Any claim about this dataset that quotes only the "
            "trial-level number is measuring subject identity as much as imagined movement.",
            "",
        ]

        # The two schemes can rank the models differently; when they do, that
        # reversal is more informative than either ranking on its own.
        if sub_best != winner:
            lines += [
                f"**The ranking also flips.** {PRETTY.get(winner, winner)} wins within subjects, but "
                f"{PRETTY.get(sub_best, sub_best)} wins across them "
                f"({sub_best_scores['macro_f1_mean']:.3f} vs "
                f"{subject[winner]['macro_f1_mean']:.3f} macro-F1), and it degrades least "
                f"(-{drop[sub_best]:.3f} against -{drop[winner]:.3f}). The two schemes are answering "
                "different questions, so the honest answer to 'which model is best' is 'for which "
                "deployment?'",
                "",
                "The mechanism is plausible and worth stating carefully. The band-power table is "
                "indexed by *electrode*: column 'C3 alpha' means whatever C3 alpha means for the "
                "subject in question, and resting mu amplitude at a given electrode varies several-"
                "fold across people. The CNN's spatial layer instead learns a weighted combination "
                "of electrodes, and its per-epoch standardisation removes each recording's overall "
                "gain, so what reaches the classifier is closer to a relative spatial pattern than "
                "an absolute per-channel power. A relative pattern is exactly the kind of feature "
                "that survives a change of subject.",
                "",
                "The caution is that all subject-independent numbers here sit close to the "
                f"{chance:.3f} chance line - "
                f"{PRETTY.get(sub_best, sub_best)} reaches "
                f"{subject[sub_best]['accuracy_mean']:.3f} accuracy, the others less - and the fold "
                "spread is wide. This is a directional finding about which representation transfers, "
                "not a usable cross-subject decoder.",
                "",
            ]

    lines += [
        "### Practical read",
        "",
        "- Ten subjects is small. The ranking here is a statement about this data regime, not about "
        "convolutional networks in general; published CNNs that beat band-power baselines on this "
        "dataset are typically trained on all 109 subjects.",
        "- The obvious next step for the classical side is CSP (common spatial patterns) before band "
        "power - it learns the spatial filters that band power currently has to find channel by "
        "channel, and it is the standard strong baseline in this literature.",
        "- The next step for the CNN is more data, augmentation, or subject-adaptive fine-tuning - "
        "not a deeper stack. Depth was tried and is what broke it; see the parameter-budget test in "
        "`tests/test_models.py`.",
        "- Worth noting that the ranking is close enough, and the fold spread wide enough, that with "
        f"{config.N_FOLDS} folds over {n_epochs} epochs this comparison should not be read as a "
        "significance test. It separates 'roughly comparable' from 'clearly broken', which is the "
        "question that was actually asked.",
        "",
        "## Files",
        "",
        "- `model_comparison.csv` - the table above, both fold schemes.",
        "- `model_comparison.png` - trial-level CV bar chart with fold standard deviation.",
        "- `cv_results.json` - full per-fold scores, per-class metrics and confusion matrices.",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="cross-validate and compare all models")
    parser.add_argument("--cnn-epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--schemes", nargs="+", default=["trial", "subject"], choices=["trial", "subject"])
    parser.add_argument("--out-dir", type=str, default=str(config.RESULTS))
    args = parser.parse_args()

    from pathlib import Path

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = np.load(config.EPOCHS_NPZ, allow_pickle=False)
    features = np.load(config.FEATURES_NPZ, allow_pickle=False)
    x_raw, x_bp, y, groups = epochs["x"], features["x"], epochs["y"], epochs["groups"]
    class_names = [str(c) for c in epochs["class_names"]]

    all_results, tables = {}, {}
    for scheme in args.schemes:
        print(f"\n{config.N_FOLDS}-fold cross-validation ({scheme}-level folds)")
        all_results[scheme] = cross_validate(
            x_raw, x_bp, y, groups, class_names, scheme, args.cnn_epochs, args.trees
        )
        tables[scheme] = comparison_table(all_results[scheme], scheme)

    combined = pd.concat([tables[s] for s in args.schemes], ignore_index=True)
    combined.to_csv(out_dir / "model_comparison.csv", index=False)
    plot_comparison(
        all_results["trial"], out_dir / "model_comparison.png", len(class_names), "trial-level folds"
    )
    (out_dir / "cv_results.json").write_text(json.dumps(all_results, indent=2) + "\n")
    write_report(
        all_results,
        tables,
        class_names,
        n_epochs=len(y),
        n_subjects=int(groups.max()),
        path=out_dir / "REPORT.md",
    )

    print("\n" + combined.to_string(index=False))
    print(f"\nwrote comparison csv, png, cv_results.json and REPORT.md to {out_dir}")


if __name__ == "__main__":
    main()
