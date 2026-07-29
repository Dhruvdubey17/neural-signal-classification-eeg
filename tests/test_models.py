"""CNN forward/training behaviour and the classical pipelines on synthetic data."""

import numpy as np
import pytest
import torch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.classical import BUILDERS, build_rf, build_svm
from src.models.cnn import EEGCNN, LogVarPool, TrainConfig, predict, train_cnn

N_CHANNELS, N_SAMPLES, N_CLASSES = 8, 160, 4


def synthetic_epochs(n_per_class=24, n_channels=N_CHANNELS, n_samples=N_SAMPLES, seed=0):
    """Class-specific oscillation on a subset of channels, buried in noise.

    Each class is defined by a distinct frequency, so both a raw-waveform model
    and a band-power model have something learnable to find.
    """
    rng = np.random.default_rng(seed)
    freqs = [6.0, 10.0, 20.0, 34.0]
    t = np.arange(n_samples) / 160.0
    xs, ys = [], []
    for label, freq in enumerate(freqs):
        noise = rng.standard_normal((n_per_class, n_channels, n_samples)) * 0.5
        signal = np.sin(2 * np.pi * freq * t)
        noise[:, : n_channels // 2] += 3.0 * signal
        xs.append(noise)
        ys.append(np.full(n_per_class, label))
    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys)
    order = rng.permutation(len(y))
    return x[order], y[order]


def test_forward_pass_shape():
    model = EEGCNN(N_CHANNELS, N_CLASSES)
    out = model(torch.randn(5, N_CHANNELS, N_SAMPLES))
    assert out.shape == (5, N_CLASSES)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("batch", [1, 3, 16])
def test_forward_accepts_any_batch_size(batch):
    model = EEGCNN(N_CHANNELS, N_CLASSES).eval()
    assert model(torch.randn(batch, N_CHANNELS, N_SAMPLES)).shape == (batch, N_CLASSES)


@pytest.mark.parametrize("n_samples", [160, 320, 560])
def test_forward_is_window_length_agnostic(n_samples):
    """Global average pooling means the dense head does not depend on window width."""
    model = EEGCNN(N_CHANNELS, N_CLASSES).eval()
    assert model(torch.randn(2, N_CHANNELS, n_samples)).shape == (2, N_CLASSES)


def test_internal_normalisation_removes_amplitude_scale():
    """Per-epoch standardisation inside forward makes the model gain-invariant.

    This is what lets the ONNX graph accept raw volts with no external scaler.
    Invariance is exact in real arithmetic but only holds to ~1e-3 in float32:
    rescaling by 1e-5 and squaring in the pooling layer costs a few digits.
    Predictions, which are what callers consume, must be identical.
    """
    model = EEGCNN(N_CHANNELS, N_CLASSES).eval()
    x = torch.randn(4, N_CHANNELS, N_SAMPLES)
    with torch.no_grad():
        base = model(x)
        scaled = model(x * 1e-5)  # volts rather than arbitrary units

    np.testing.assert_array_equal(base.argmax(1).numpy(), scaled.argmax(1).numpy())
    torch.testing.assert_close(base, scaled, rtol=1e-2, atol=1e-3)


def test_logvar_pool_computes_log_mean_square():
    """The pooling layer is the model's band-power estimator; verify the maths."""
    x = torch.tensor([[[3.0, -3.0, 3.0, -3.0]]])  # mean square = 9
    torch.testing.assert_close(LogVarPool()(x), torch.log(torch.tensor([[9.0 + 1e-6]])))


def test_logvar_pool_tracks_oscillation_amplitude():
    """Doubling amplitude must add log(4) to the pooled value."""
    t = torch.arange(320, dtype=torch.float32) / 160.0
    wave = torch.sin(2 * torch.pi * 10 * t).reshape(1, 1, -1)
    delta = (LogVarPool()(2 * wave) - LogVarPool()(wave)).item()
    assert delta == pytest.approx(float(np.log(4.0)), abs=1e-3)


def test_model_stays_within_its_parameter_budget():
    """Capacity is the binding constraint on ~900 epochs of EEG.

    A dense Conv1d over all 64 channels costs ~28k parameters in the first
    layer alone and memorises the training split; the spatial/temporal
    factorisation keeps the whole model an order of magnitude smaller. This
    guards that property against a well-meaning "let's go deeper" change.
    """
    n_params = sum(p.numel() for p in EEGCNN(64, 4).parameters())
    assert n_params < 20_000, f"model grew to {n_params} parameters"


def test_flat_channel_does_not_produce_nan():
    """Dropped electrodes are flat; the epsilon in the normaliser must hold."""
    model = EEGCNN(N_CHANNELS, N_CLASSES).eval()
    x = torch.randn(2, N_CHANNELS, N_SAMPLES)
    x[:, 0] = 0.0
    with torch.no_grad():
        assert torch.isfinite(model(x)).all()


def test_training_reduces_loss_and_learns_synthetic_task():
    x, y = synthetic_epochs()
    split = int(0.7 * len(y))
    model, history = train_cnn(
        x[:split], y[:split], x[split:], y[split:],
        n_classes=N_CLASSES, cfg=TrainConfig(epochs=30, patience=30, batch_size=16), verbose=False,
    )
    assert history[-1]["val_loss"] < history[0]["val_loss"]
    assert history[-1]["val_acc"] > 0.5  # chance is 0.25

    preds = predict(model, x[split:])
    assert preds.shape == (len(y) - split,)
    assert set(np.unique(preds)) <= set(range(N_CLASSES))


def test_early_stopping_halts_before_the_epoch_cap():
    """Patience must actually fire, otherwise the flag is decorative."""
    x, y = synthetic_epochs(n_per_class=16)
    split = int(0.7 * len(y))
    _, history = train_cnn(
        x[:split], y[:split], x[split:], y[split:],
        n_classes=N_CLASSES, cfg=TrainConfig(epochs=200, patience=3, batch_size=16), verbose=False,
    )
    assert len(history) < 200


def test_training_is_reproducible():
    x, y = synthetic_epochs(n_per_class=16)
    split = int(0.7 * len(y))
    cfg = TrainConfig(epochs=5, patience=5, batch_size=16)
    runs = [
        train_cnn(x[:split], y[:split], x[split:], y[split:], n_classes=N_CLASSES, cfg=cfg, verbose=False)[0]
        for _ in range(2)
    ]
    np.testing.assert_array_equal(predict(runs[0], x[split:]), predict(runs[1], x[split:]))


@pytest.mark.parametrize("name", list(BUILDERS))
def test_classical_pipelines_fit_and_predict(name):
    rng = np.random.default_rng(0)
    n_features = 20
    x = rng.standard_normal((120, n_features)).astype(np.float32)
    y = rng.integers(0, N_CLASSES, size=120)
    # Make the task learnable: push one feature per class apart.
    for label in range(N_CLASSES):
        x[y == label, label] += 5.0

    model = BUILDERS[name]()
    assert isinstance(model, Pipeline)
    model.fit(x, y)
    preds = model.predict(x)

    assert preds.shape == (120,)
    assert set(np.unique(preds)) <= set(range(N_CLASSES))
    assert (preds == y).mean() > 0.8


def test_svm_pipeline_standardises_inside_the_pipeline():
    """Scaling must be a pipeline step so CV folds never see test statistics."""
    svm = build_svm()
    assert isinstance(svm.named_steps["scale"], StandardScaler)
    assert svm.named_steps["svm"].kernel == "rbf"


def test_svm_is_invariant_to_feature_rescaling():
    """The in-pipeline scaler is what makes this true; without it the RBF drifts."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((100, 10)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 0).astype(int)

    scaled = x.copy()
    scaled[:, 3] *= 1000.0  # one wildly mis-scaled channel

    a = build_svm().fit(x, y).predict(x)
    b = build_svm().fit(scaled, y).predict(scaled)
    assert (a == b).mean() > 0.9


def test_random_forest_is_deterministic_under_a_fixed_seed():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((80, 15)).astype(np.float32)
    y = rng.integers(0, N_CLASSES, size=80)
    first = build_rf(n_estimators=25).fit(x, y).predict(x)
    second = build_rf(n_estimators=25).fit(x, y).predict(x)
    np.testing.assert_array_equal(first, second)
