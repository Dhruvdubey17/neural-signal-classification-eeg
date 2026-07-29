"""End-to-end pipeline run over one real subject.

Marked ``integration`` because it touches PhysioNet on a cold cache. Run with
``pytest -m integration``. Everything is written into a tmp directory so the
project's own artefacts are never overwritten by the test.
"""

import json

import numpy as np
import pytest

from src import config, evaluate, export_onnx
from src.data_loading import build_dataset
from src.features import log_band_power, make_splits
from src.models.classical import BUILDERS
from src.models.cnn import TrainConfig, predict, train_cnn

pytestmark = pytest.mark.integration

SUBJECT = 1


@pytest.fixture(scope="module")
def dataset():
    """Download-or-skip, preprocess and epoch a single subject."""
    try:
        x, y, groups, channels = build_dataset([SUBJECT])
    except Exception as exc:  # network unavailable on a cold cache
        pytest.skip(f"could not obtain subject data: {exc}")
    return x, y, groups, channels


def test_full_pipeline_end_to_end(dataset, tmp_path):
    x_raw, y, groups, channels = dataset

    # --- stage 1: epochs -------------------------------------------------
    assert x_raw.ndim == 3
    assert x_raw.shape[0] == len(y) == len(groups)
    assert x_raw.shape[1] == len(channels) == 64
    assert x_raw.shape[2] == config.EPOCH_SAMPLES
    assert set(np.unique(y)) == set(range(len(config.CLASS_NAMES)))
    assert set(np.unique(groups)) == {SUBJECT}
    # Band-passed, average-referenced EEG stays within a physiological range.
    assert np.abs(x_raw).max() < 1e-2

    # --- stage 2: features + fixed split ---------------------------------
    x_bp, names = log_band_power(x_raw)
    assert x_bp.shape == (len(y), 64 * len(config.BANDS))
    assert len(names) == x_bp.shape[1]
    assert np.all(np.isfinite(x_bp))

    train_idx, val_idx, test_idx = make_splits(y, groups)
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(y)

    # Round-trip through disk exactly as the pipeline scripts do.
    processed = tmp_path / "processed"
    processed.mkdir()
    np.savez_compressed(processed / "epochs.npz", x=x_raw, y=y, groups=groups,
                        channels=np.array(channels), class_names=np.array(config.CLASS_NAMES),
                        sfreq=config.SFREQ)
    np.savez_compressed(processed / "features.npz", x=x_bp, y=y, groups=groups,
                        feature_names=np.array(names), class_names=np.array(config.CLASS_NAMES))
    np.savez_compressed(processed / "splits.npz", train=train_idx, val=val_idx, test=test_idx)
    reloaded = np.load(processed / "epochs.npz")
    np.testing.assert_array_equal(reloaded["x"], x_raw)

    n_classes = len(config.CLASS_NAMES)

    # --- stage 3: train all three (deliberately tiny budgets) ------------
    cnn, history = train_cnn(
        x_raw[train_idx], y[train_idx], x_raw[val_idx], y[val_idx],
        n_classes=n_classes, cfg=TrainConfig(epochs=3, patience=3, batch_size=16), verbose=False,
    )
    assert 1 <= len(history) <= 3
    cnn_preds = predict(cnn, x_raw[test_idx])
    assert cnn_preds.shape == (len(test_idx),)

    fit_idx = np.concatenate([train_idx, val_idx])
    classical = {}
    for name, builder in BUILDERS.items():
        model = builder(10) if name == "random_forest" else builder()
        model.fit(x_bp[fit_idx], y[fit_idx])
        preds = model.predict(x_bp[test_idx])
        assert preds.shape == (len(test_idx),)
        assert set(np.unique(preds)) <= set(range(n_classes))
        classical[name] = model

    # --- stage 4: cross-validated comparison artefacts --------------------
    results = evaluate.cross_validate(
        x_raw, x_bp, y, groups, config.CLASS_NAMES, scheme="trial", cnn_epochs=2, trees=10
    )
    assert set(results) == set(evaluate.MODEL_ORDER)

    out_dir = tmp_path / "results"
    out_dir.mkdir()
    table = evaluate.comparison_table(results, "trial")
    table.to_csv(out_dir / "model_comparison.csv", index=False)
    evaluate.plot_comparison(results, out_dir / "model_comparison.png", n_classes, "trial-level folds")
    evaluate.write_report({"trial": results}, {"trial": table}, config.CLASS_NAMES,
                          n_epochs=len(y), n_subjects=SUBJECT, path=out_dir / "REPORT.md")

    assert (out_dir / "model_comparison.csv").stat().st_size > 0
    assert (out_dir / "model_comparison.png").stat().st_size > 0
    report_text = (out_dir / "REPORT.md").read_text()
    for model_label in evaluate.PRETTY.values():
        assert model_label in report_text

    for row in results.values():
        assert len(row["fold_accuracy"]) == config.N_FOLDS
        assert 0.0 <= row["accuracy_mean"] <= 1.0
        assert np.sum(row["confusion_matrix"]) == len(y)

    # --- stage 5: export the winner and prove ONNX parity -----------------
    winner = export_onnx.best_model_name(out_dir / "model_comparison.csv", scheme="trial")
    assert winner in evaluate.MODEL_ORDER

    onnx_path = tmp_path / "model.onnx"
    if winner == "cnn_1d":
        import torch

        cnn.eval()
        export_onnx.export_cnn(cnn, x_raw.shape[1], x_raw.shape[2], onnx_path)
        with torch.no_grad():
            logits = cnn(torch.as_tensor(x_raw[test_idx], dtype=torch.float32)).numpy()
        parity = export_onnx.verify_parity(onnx_path, x_raw[test_idx], cnn_preds, True, logits)
        assert parity["max_logit_abs_diff"] < export_onnx.LOGIT_TOLERANCE
    else:
        model = classical[winner]
        export_onnx.export_sklearn(model, x_bp.shape[1], onnx_path)
        parity = export_onnx.verify_parity(
            onnx_path, x_bp[test_idx], model.predict(x_bp[test_idx]), False
        )

    assert parity["labels_match_exactly"]
    assert onnx_path.stat().st_size > 0
    json.dumps(parity)  # the parity report must be serialisable for results/


def test_cached_files_are_not_redownloaded(dataset, tmp_path):
    """Second fetch must be served from data/raw, not the network."""
    from src.data_loading import fetch_subject

    paths = fetch_subject(SUBJECT, config.RUNS)
    assert len(paths) == len(config.RUNS)
    mtimes = {p: __import__("os").path.getmtime(p) for p in paths}

    again = fetch_subject(SUBJECT, config.RUNS)
    assert sorted(again) == sorted(paths)
    for p in paths:
        assert __import__("os").path.getmtime(p) == mtimes[p]
