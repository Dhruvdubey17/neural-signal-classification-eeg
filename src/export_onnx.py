"""Export the best-performing model to ONNX and verify inference parity.

The winner is read from ``results/model_comparison.csv`` so the export always
tracks the measured result rather than a hard-coded choice. A CNN goes through
``torch.onnx.export``; a classical winner goes through ``skl2onnx``.
"""

import argparse
import json

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from src import config
from src.models.cnn import EEGCNN, predict

# Reverse of evaluate.PRETTY: the CSV stores display names.
NAME_FROM_PRETTY = {"1D CNN": "cnn_1d", "Random Forest": "random_forest", "SVM (RBF)": "svm_rbf"}

# The CNN is exported in float32 and ONNX Runtime may fuse or reorder ops, so
# logits differ in the last few ulps. Predicted labels must still match exactly.
LOGIT_TOLERANCE = 1e-4


def best_model_name(csv_path=None, scheme: str = "trial") -> str:
    """Pick the winner by mean macro-F1 on the given fold scheme."""
    csv_path = csv_path or config.RESULTS / "model_comparison.csv"
    table = pd.read_csv(csv_path)
    table = table[table["fold_scheme"] == scheme] if "fold_scheme" in table else table
    winner = table.sort_values("macro_f1_mean", ascending=False).iloc[0]["model"]
    return NAME_FROM_PRETTY.get(winner, winner)


def load_cnn(path=None):
    path = path or config.MODELS / "cnn.pt"
    ckpt = torch.load(path, map_location="cpu")
    model = EEGCNN(ckpt["n_channels"], ckpt["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def export_cnn(model, n_channels: int, n_samples: int, out_path) -> None:
    """Export with a dynamic batch axis so the graph accepts any number of epochs."""
    dummy = torch.zeros(1, n_channels, n_samples, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["eeg_window"],
        output_names=["logits"],
        dynamic_axes={"eeg_window": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )


def export_sklearn(model, n_features: int, out_path) -> None:
    from skl2onnx import to_onnx

    # zipmap off: keeps the probability output a plain tensor rather than a
    # sequence of dicts, which onnxruntime consumers outside Python cannot use.
    onx = to_onnx(
        model,
        np.zeros((1, n_features), dtype=np.float32),
        options={id(model): {"zipmap": False}},
        target_opset=17,
    )
    out_path.write_bytes(onx.SerializeToString())


def verify_parity(onnx_path, x_test, native_preds, is_cnn: bool, native_logits=None) -> dict:
    """Run the same test set through ONNX Runtime and compare against the native model."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: x_test.astype(np.float32)})

    onnx_preds = (
        outputs[0].argmax(1).astype(int) if is_cnn else np.asarray(outputs[0]).ravel().astype(int)
    )
    agreement = float((onnx_preds == native_preds).mean())
    report = {
        "n_test": int(len(native_preds)),
        "label_agreement": agreement,
        "labels_match_exactly": bool(agreement == 1.0),
    }

    if is_cnn and native_logits is not None:
        max_diff = float(np.abs(outputs[0] - native_logits).max())
        report["max_logit_abs_diff"] = max_diff
        report["within_tolerance"] = bool(max_diff < LOGIT_TOLERANCE)
        report["tolerance"] = LOGIT_TOLERANCE
        if not report["within_tolerance"]:
            raise AssertionError(f"ONNX logits diverge by {max_diff:.3e} (tolerance {LOGIT_TOLERANCE})")

    if not report["labels_match_exactly"]:
        raise AssertionError(f"ONNX predictions disagree with native model ({agreement:.4f} agreement)")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="export the winning model to ONNX")
    parser.add_argument("--model", type=str, default=None, help="override the CSV-selected winner")
    parser.add_argument("--out", type=str, default=str(config.MODELS / "model.onnx"))
    args = parser.parse_args()

    from pathlib import Path

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    config.RESULTS.mkdir(parents=True, exist_ok=True)  # holds the parity report

    name = args.model or best_model_name()
    print(f"exporting best model: {name}")

    epochs = np.load(config.EPOCHS_NPZ, allow_pickle=False)
    features = np.load(config.FEATURES_NPZ, allow_pickle=False)
    test_idx = np.load(config.SPLITS_NPZ, allow_pickle=False)["test"]

    if name == "cnn_1d":
        model, ckpt = load_cnn()
        x_test = epochs["x"][test_idx]
        export_cnn(model, ckpt["n_channels"], ckpt["n_samples"], out_path)
        native_preds = predict(model, x_test)
        with torch.no_grad():
            native_logits = model(torch.as_tensor(x_test, dtype=torch.float32)).numpy()
        report = verify_parity(out_path, x_test, native_preds, True, native_logits)
    else:
        model = joblib.load(config.MODELS / f"{name}.joblib")
        x_test = features["x"][test_idx]
        export_sklearn(model, x_test.shape[1], out_path)
        native_preds = model.predict(x_test)
        report = verify_parity(out_path, x_test, native_preds, False)

    report["exported_model"] = name
    report["onnx_path"] = str(out_path)
    (config.RESULTS / "onnx_parity.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")
    print(f"parity on {report['n_test']} test epochs: {json.dumps(report, indent=2)}")


if __name__ == "__main__":
    main()
