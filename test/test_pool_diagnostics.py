import numpy as np
import pytest

from okapi.pool_diagnostics import POOL_FEATURES, pool_fingerprint


def test_agreement_with_direct_binary_formulas():
    x = np.array([[0.1, 0.4, 0.55], [0.8, 0.4, 0.27], [0.8, 0.71, 0.2], [0.35, 0.2, 0.65], [0.23, 0.6, 0.6]])
    y = np.array([0, 1, 0, 1, 0])
    ids = np.array(["a", "a", "b", "c", "c"])
    f = pool_fingerprint(x[..., None], y, ids)
    assert tuple(f) == POOL_FEATURES
    onehot = np.eye(2)[y]
    full = np.stack((1 - x, x), axis=-1)
    by_provider = 2 * (x - y[:, None]) ** 2
    mean_loss = 2 * (x.mean(axis=1) - y) ** 2
    assert f["disagreement"] == pytest.approx(by_provider.mean() - mean_loss.mean())
    assert f["quality_spread"] == pytest.approx(by_provider.mean(axis=0).std())
    assert f["mean_brier"] == pytest.approx(mean_loss.mean())
    assert f["gain_best"] == pytest.approx(mean_loss.mean() - by_provider.mean(axis=0).min())
    assert f["local_complementarity"] == pytest.approx(by_provider.mean(axis=0).min() - by_provider.min(axis=1).mean())
    g = mean_loss - by_provider[:, np.argmin(by_provider.mean(axis=0))]
    cluster_ss = sum(np.sum(g[ids == k] - g.mean()) ** 2 for k in np.unique(ids))
    assert f["gain_best_se"] == pytest.approx(np.sqrt(3 / 2 * cluster_ss) / 5)
    assert f["independent_units"] == 3
    a = np.moveaxis(full - onehot[:, None, :], 1, 0).reshape(3, -1)
    cos = [np.dot(a[i], a[j]) / (np.linalg.norm(a[i]) * np.linalg.norm(a[j])) for i in range(3) for j in range(i)]
    assert f["residual_alignment"] == pytest.approx(np.mean(cos))
    centered = (x - 0.5).T
    vals = np.linalg.eigvalsh(centered @ centered.T)
    assert f["effective_rank"] == pytest.approx(vals.sum() ** 2 / (3 * (vals**2).sum()))
    m = x.mean(axis=1) - 0.5
    assert f["calibration_slope"] == pytest.approx(np.dot(m, y - 0.5) / np.dot(m, m))
    assert pool_fingerprint(full, y, ids) == pytest.approx(f)


def test_provider_rows_and_class_rename_invariance_on_multiclass_data():
    rng = np.random.default_rng(10)
    x = rng.dirichlet(np.ones(4), size=(24, 5))
    y = rng.integers(4, size=24)
    g = rng.integers(5, size=24)
    i, j, k = rng.permutation(24), rng.permutation(5), rng.permutation(4)
    f = pool_fingerprint(x, y, g)
    assert pool_fingerprint(x[i][:, j][:, :, k], np.argsort(k)[y[i]], g[i]) == pytest.approx(f)


def test_identical_uniform_reports_expose_shared_label_in_residuals():
    y = np.array([0, 1, 0, 1])
    f = pool_fingerprint(np.full((4, 3, 2), 0.5), y)
    assert f["disagreement"] == f["quality_spread"] == f["gain_best"] == 0
    assert f["residual_alignment"] == pytest.approx(1)
    assert f["effective_rank"] == 0 and f["calibration_slope"] == 1
    assert f["gain_best_se"] == 0 and f["independent_units"] == 4
    single = pool_fingerprint(np.array([[[1.0, 0.0]]]), [0])
    assert single["residual_alignment"] == single["local_complementarity"] == single["gain_best_se"] == 0
    assert single["effective_rank"] == pytest.approx(1) and single["independent_units"] == 1


@pytest.mark.parametrize(
    "x,y,groups",
    [
        (np.array([[0.5, 0.2]]), [0], None),
        (np.ones((2, 1, 2)), [0, 1], None),
        (np.full((2, 3, 2), 0.5), [0, 2], None),
        (np.full((2, 3, 2), 0.5), [0, 1], [np.nan, np.nan]),
        (np.full((2, 3, 2), 0.5), [0], None),
        (np.zeros((1, 1, 0)), [0], None),
        (np.array([[[1.2]]]), [1], None),
        (np.array([[[0.1]]]), [np.nan], None),
    ],
)
def test_invalid_inputs(x, y, groups):
    with pytest.raises(ValueError):
        pool_fingerprint(x, y, groups)
