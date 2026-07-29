"""ONNX export and native-vs-runtime inference parity."""

import numpy as np
import onnxruntime as ort
import pytest
import torch

from src.export_onnx import (
    LOGIT_TOLERANCE,
    best_model_name,
    export_cnn,
    export_sklearn,
    verify_parity,
)
from src.models.classical import build_rf, build_svm
from src.models.cnn import EEGCNN, predict
from tests.test_models import synthetic_epochs

N_CHANNELS, N_SAMPLES, N_CLASSES = 8, 160, 4


@pytest.fixture
def trained_cnn():
    torch.manual_seed(0)
    model = EEGCNN(N_CHANNELS, N_CLASSES)
    model.eval()  # batch norm must be in inference mode before export
    return model


def test_cnn_export_matches_native_predictions(tmp_path, trained_cnn):
    x, _ = synthetic_epochs(n_per_class=8, n_samples=N_SAMPLES)
    out = tmp_path / "cnn.onnx"
    export_cnn(trained_cnn, N_CHANNELS, N_SAMPLES, out)

    native_preds = predict(trained_cnn, x)
    with torch.no_grad():
        native_logits = trained_cnn(torch.as_tensor(x, dtype=torch.float32)).numpy()

    report = verify_parity(out, x, native_preds, is_cnn=True, native_logits=native_logits)
    assert report["labels_match_exactly"]
    assert report["max_logit_abs_diff"] < LOGIT_TOLERANCE
    assert report["n_test"] == len(x)


def test_cnn_export_has_a_dynamic_batch_axis(tmp_path, trained_cnn):
    """A fixed batch axis would make the graph unusable on anything but one epoch."""
    out = tmp_path / "cnn.onnx"
    export_cnn(trained_cnn, N_CHANNELS, N_SAMPLES, out)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])

    for batch in (1, 5, 13):
        x = np.random.default_rng(batch).standard_normal((batch, N_CHANNELS, N_SAMPLES)).astype(np.float32)
        assert session.run(None, {session.get_inputs()[0].name: x})[0].shape == (batch, N_CLASSES)


def test_cnn_export_accepts_raw_volt_scale_inputs(tmp_path, trained_cnn):
    """Normalisation is inside the graph, so the runtime needs no external scaler."""
    x, _ = synthetic_epochs(n_per_class=4, n_samples=N_SAMPLES)
    x = (x * 1e-5).astype(np.float32)  # realistic EEG amplitudes in volts
    out = tmp_path / "cnn.onnx"
    export_cnn(trained_cnn, N_CHANNELS, N_SAMPLES, out)

    native_preds = predict(trained_cnn, x)
    report = verify_parity(out, x, native_preds, is_cnn=True)
    assert report["labels_match_exactly"]


def test_parity_check_rejects_a_mismatch(tmp_path, trained_cnn):
    """The validator must fail loudly; a silent pass would make it worthless."""
    x, _ = synthetic_epochs(n_per_class=4, n_samples=N_SAMPLES)
    out = tmp_path / "cnn.onnx"
    export_cnn(trained_cnn, N_CHANNELS, N_SAMPLES, out)

    wrong = (predict(trained_cnn, x) + 1) % N_CLASSES
    with pytest.raises(AssertionError):
        verify_parity(out, x, wrong, is_cnn=True)


@pytest.mark.parametrize("builder", [build_rf, build_svm], ids=["random_forest", "svm_rbf"])
def test_sklearn_export_matches_native_exactly(tmp_path, builder):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((90, 12)).astype(np.float32)
    y = rng.integers(0, N_CLASSES, size=90)
    for label in range(N_CLASSES):
        x[y == label, label] += 4.0

    model = builder(40) if builder is build_rf else builder()
    model.fit(x, y)

    out = tmp_path / "model.onnx"
    export_sklearn(model, x.shape[1], out)
    report = verify_parity(out, x, model.predict(x), is_cnn=False)

    # Classical exports are decision-rule replays, so agreement must be exact.
    assert report["label_agreement"] == 1.0


def test_best_model_name_reads_the_comparison_table(tmp_path):
    import pandas as pd

    csv = tmp_path / "model_comparison.csv"
    pd.DataFrame(
        [
            {"model": "1D CNN", "fold_scheme": "trial", "macro_f1_mean": 0.40},
            {"model": "SVM (RBF)", "fold_scheme": "trial", "macro_f1_mean": 0.55},
            {"model": "Random Forest", "fold_scheme": "trial", "macro_f1_mean": 0.50},
            # A different winner under the other scheme must not be picked up.
            {"model": "1D CNN", "fold_scheme": "subject", "macro_f1_mean": 0.99},
        ]
    ).to_csv(csv, index=False)

    assert best_model_name(csv, scheme="trial") == "svm_rbf"
    assert best_model_name(csv, scheme="subject") == "cnn_1d"
