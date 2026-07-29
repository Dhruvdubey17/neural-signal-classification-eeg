"""Band-power extraction: shapes, ordering and physical correctness."""

import numpy as np
import pytest

from src import config
from src.features import band_power, log_band_power, make_splits

FS = 160.0
N_SAMPLES = 560
BAND_LIST = list(config.BANDS)


def sine_epoch(freq, n_channels=4, amplitude=1.0, fs=FS, n_samples=N_SAMPLES):
    t = np.arange(n_samples) / fs
    return np.tile(amplitude * np.sin(2 * np.pi * freq * t), (1, n_channels, 1))


def test_shape_and_feature_names():
    x = np.random.default_rng(0).standard_normal((7, 8, N_SAMPLES))
    feats, names = band_power(x, FS)

    assert feats.shape == (7, 8 * len(config.BANDS))
    assert feats.dtype == np.float32
    assert len(names) == feats.shape[1]
    # Bands vary fastest within a channel, so a reshape recovers (ch, band).
    assert names[: len(BAND_LIST)] == [f"ch0_{b}" for b in BAND_LIST]
    assert names[len(BAND_LIST)] == "ch1_delta"


@pytest.mark.parametrize("freq,expected", [(2.0, "delta"), (6.0, "theta"), (10.0, "alpha"), (20.0, "beta"), (35.0, "low_gamma")])
def test_pure_tone_lands_in_its_own_band(freq, expected):
    feats, _ = band_power(sine_epoch(freq), FS)
    per_band = feats.reshape(1, 4, len(BAND_LIST))[0, 0]
    assert BAND_LIST[int(per_band.argmax())] == expected
    # The tone should dominate, not merely edge out its neighbours.
    assert per_band.max() > 10 * np.sort(per_band)[-2]


def test_power_scales_with_squared_amplitude():
    """Welch returns a power spectral density, so doubling amplitude quadruples power."""
    quiet, _ = band_power(sine_epoch(10.0, amplitude=1.0), FS)
    loud, _ = band_power(sine_epoch(10.0, amplitude=2.0), FS)
    ratio = loud.reshape(1, 4, -1)[0, 0, BAND_LIST.index("alpha")] / quiet.reshape(1, 4, -1)[0, 0, BAND_LIST.index("alpha")]
    assert ratio == pytest.approx(4.0, rel=0.05)


def test_channels_are_kept_independent():
    """A tone on one channel must not leak into another channel's features."""
    t = np.arange(N_SAMPLES) / FS
    x = np.zeros((1, 3, N_SAMPLES))
    x[0, 1] = np.sin(2 * np.pi * 10 * t)
    feats, _ = band_power(x, FS)
    per_channel = feats.reshape(1, 3, len(BAND_LIST))[0]

    assert per_channel[1].max() > 1e-3
    assert per_channel[0].max() < 1e-12
    assert per_channel[2].max() < 1e-12


def test_band_power_is_strictly_positive_and_finite():
    x = np.random.default_rng(1).standard_normal((5, 6, N_SAMPLES)) * 1e-5
    feats, _ = band_power(x, FS)
    assert np.all(feats > 0)
    assert np.all(np.isfinite(feats))


def test_log_band_power_matches_log_of_band_power():
    x = np.random.default_rng(2).standard_normal((4, 5, N_SAMPLES)) * 1e-5
    power, names = band_power(x, FS)
    logged, log_names = log_band_power(x, sfreq=FS)
    assert names == log_names
    np.testing.assert_allclose(logged, np.log(power + 1e-20), rtol=1e-5)


def test_rejects_wrong_dimensionality():
    with pytest.raises(ValueError):
        band_power(np.random.standard_normal((10, 560)), FS)


def test_splits_are_disjoint_stratified_and_cover_everything():
    rng = np.random.default_rng(3)
    y = np.repeat(np.arange(4), 50)
    groups = rng.integers(1, 11, size=len(y))
    train, val, test = make_splits(y, groups)

    assert len(set(train) & set(val)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(val) & set(test)) == 0
    assert sorted(np.concatenate([train, val, test])) == list(range(len(y)))

    # Stratification: every split keeps roughly the original class balance.
    for split in (train, val, test):
        fractions = np.bincount(y[split], minlength=4) / len(split)
        np.testing.assert_allclose(fractions, 0.25, atol=0.05)


def test_splits_are_deterministic():
    y = np.repeat(np.arange(4), 40)
    groups = np.zeros(len(y), dtype=int)
    first = make_splits(y, groups)
    second = make_splits(y, groups)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
