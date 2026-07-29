"""Train all three models on the single fixed train/val/test split.

This produces the deployable artefacts (``models/cnn.pt``, ``models/*.joblib``)
and a held-out test report. The head-to-head comparison lives in
``src/evaluate.py``, which cross-validates on identical folds.
"""

import argparse
import json

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from src import config
from src.models.classical import BUILDERS
from src.models.cnn import TrainConfig, predict, train_cnn


def load_split_data():
    """Load the epoch tensor, band-power table and the shared split indices."""
    epochs = np.load(config.EPOCHS_NPZ, allow_pickle=False)
    features = np.load(config.FEATURES_NPZ, allow_pickle=False)
    splits = np.load(config.SPLITS_NPZ, allow_pickle=False)

    if not np.array_equal(epochs["y"], features["y"]):
        raise RuntimeError("epochs.npz and features.npz are out of sync; rebuild both")

    return epochs, features, {k: splits[k] for k in ("train", "val", "test")}


def main() -> None:
    parser = argparse.ArgumentParser(description="train all models on the fixed split")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs, help="max CNN epochs")
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    epochs, features, idx = load_split_data()
    y = epochs["y"]
    class_names = [str(c) for c in epochs["class_names"]]
    n_classes = len(class_names)
    config.MODELS.mkdir(parents=True, exist_ok=True)

    report = {}

    print("training 1d cnn on raw epochs")
    x_raw = epochs["x"]
    cnn, history = train_cnn(
        x_raw[idx["train"]],
        y[idx["train"]],
        x_raw[idx["val"]],
        y[idx["val"]],
        n_classes=n_classes,
        cfg=TrainConfig(epochs=args.epochs),
        verbose=not args.quiet,
    )
    preds = predict(cnn, x_raw[idx["test"]])
    report["cnn_1d"] = {
        "accuracy": float(accuracy_score(y[idx["test"]], preds)),
        "macro_f1": float(f1_score(y[idx["test"]], preds, average="macro")),
        "epochs_run": len(history),
    }
    torch.save(
        {
            "state_dict": cnn.state_dict(),
            "n_channels": int(x_raw.shape[1]),
            "n_samples": int(x_raw.shape[2]),
            "n_classes": n_classes,
            "class_names": class_names,
        },
        config.MODELS / "cnn.pt",
    )

    x_bp = features["x"]
    for name, builder in BUILDERS.items():
        print(f"training {name} on band-power features")
        model = builder(args.trees) if name == "random_forest" else builder()
        # The classical models have no early stopping, so train and val are
        # merged; the CNN's validation split stays held out of its own fit.
        fit_idx = np.concatenate([idx["train"], idx["val"]])
        model.fit(x_bp[fit_idx], y[fit_idx])
        preds = model.predict(x_bp[idx["test"]])
        report[name] = {
            "accuracy": float(accuracy_score(y[idx["test"]], preds)),
            "macro_f1": float(f1_score(y[idx["test"]], preds, average="macro")),
        }
        joblib.dump(model, config.MODELS / f"{name}.joblib")

    config.RESULTS.mkdir(parents=True, exist_ok=True)
    (config.RESULTS / "holdout_report.json").write_text(json.dumps(report, indent=2) + "\n")

    print("\nheld-out test set:")
    for name, metrics in report.items():
        print(f"  {name:<14} acc {metrics['accuracy']:.3f}  macro-f1 {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
