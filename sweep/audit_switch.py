"""Post hoc arithmetic audit. Rebuild physical scores from raw rows and forecasts.

No forecast method or target is selected here. The data are used after inference.
"""
import numpy as np


def audit(prediction, suffix, positions, scale, baseline, metrics):
    """Explicit loops over prefix and suffix. Check each family and return pooled squared error terms."""
    assert prediction.shape == (32, 3, 12, 2, 8, 42)
    assert suffix.shape == (32, 3, 2, 12, 2, 8, 2, 20)
    assert positions.shape == (32, 3, 2, 12, 2, 8, 2)
    assert baseline.shape == (32, 3, 12, 8, 2)
    terms = {}
    for j, a in enumerate((6, 2)):
        for b in range(8):
            # Axes here are family, load, launch, tile, coordinate.
            xy = positions[..., j, b, :].astype(float) * 1000
            xy0 = positions[..., j, a, :].astype(float) * 1000
            branch = prediction[..., j, b, :]
            ordinary = (branch[..., -2:] + baseline[..., a, :])[:, :, None] - xy
            # Explicitly repeat A once per candidate tile, including the A/A pair.
            both = np.concatenate((ordinary, np.repeat(ordinary[:, :, :, :1], 12, axis=3)), axis=3)
            np.testing.assert_allclose((both**2).mean((1, 2, 3, 4)), metrics["xy_mm"][:, j, b],
                                       rtol=1e-10, atol=1e-12)

            def observation(index):
                return suffix[..., j, index, :, :].astype(float) / scale

            sensor = observation(b) - observation(a)
            for name, sl, raw in (
                ("sensor_70", slice(0, 20), sensor[..., 0, :]),
                ("sensor_80", slice(20, 40), sensor[..., 1, :]),
                ("xy_gap_mm", slice(40, 42), xy - xy0),
            ):
                target = raw[:, :, :, :1] - raw
                estimate = (branch[:, :, :1, sl] - branch[..., sl])[:, :, None]
                sq = (target - estimate) ** 2
                np.testing.assert_allclose(sq.mean((1, 2, 3, 4)), metrics[name][:, j, b],
                                           rtol=1e-10, atol=1e-12)
                if a == b:
                    np.testing.assert_array_equal(sq, 0)
                    continue
                terms.setdefault(name, []).append([
                    (target**2).mean(), (estimate**2).mean(), (2*target*estimate).mean(),
                    sq.mean()
                ])
    return {metric: np.mean(rows, axis=0) for metric, rows in terms.items()}


def decompose(checks):
    for (model, metric), items in checks.items():
        target, forecast, alignment, mse = np.mean(items, axis=0)
        np.testing.assert_allclose(target + forecast - alignment, mse, rtol=1e-10, atol=1e-12)
        yield dict(model=model, metric=metric, target_power=target, forecast_power=forecast,
                   twice_cross_product=alignment, mse=mse, gain_vs_zero=target-mse)
