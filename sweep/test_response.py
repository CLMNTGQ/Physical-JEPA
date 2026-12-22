"""Access checks and algebra for the small JEPA adapter. No simulator required."""
import unittest
import numpy as np
from response import fit_adapter, folds, scores, spectral, center, features


class Tests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(42)
        self.x = self.r.normal(size=(2, 2, 12, 4))
        self.w = np.repeat(self.r.normal(size=(2, 2, 1, 4)), 12, axis=2)
        self.err = self.r.normal(size=(2, 2, 12, 2, 8, 32))

    def test_spectrum(self):
        x = np.zeros((2, 2, 3))
        x[0, :, 0] = [2, -2]
        x[1, :, 1] = [1, 1]
        p, k = spectral(x, True)
        self.assertEqual(k, 1)
        np.testing.assert_array_equal(p, np.diag([0, 1, 0]))
        np.testing.assert_array_equal(spectral(x, False)[0], np.diag([1, 1, 0]))

    def test_null(self):
        model, k = fit_adapter((self.x, self.w), np.zeros_like(self.err))
        self.assertEqual(k, 0)
        for v in model((self.x, self.w)).values():
            np.testing.assert_array_equal(v, 0)
        self.assertLess(np.abs(center(self.w)).max(), 1e-14)

    def test_one_candidate_and_order(self):
        x, w = self.x, self.w
        model, _ = fit_adapter((x, w), self.err)
        one = model((x[0, 0, 0], w[0, 0, 0]))
        x2, w2 = x.copy(), w.copy()
        x2[:, :, 1:] *= -19
        w2[1] *= 3
        many = model((x2, w2))
        swap, _ = fit_adapter((x, w), self.err[:, :, :, ::-1])
        reverse = swap((x, w))
        for key in one:
            for batch in (many, reverse):
                np.testing.assert_allclose(one[key][0], batch[key][0], atol=1e-11)

    def test_folds_and_contamination(self):
        seen = np.zeros((32, 3), int)
        rand = self.r.standard_normal
        x = rand((32, 3, 12, 2))
        w = np.repeat(rand((32, 3, 1, 2)), 12, axis=2)
        y = rand((32, 3, 12, 2, 8, 32))
        for fit, test in folds():
            for a, b in zip(fit, test):
                self.assertEqual(np.intersect1d(a, b).size, 0)
            seen[test] += 1
        np.testing.assert_array_equal(seen, 1)
        fit, test = next(folds())
        def once():
            predict, _ = fit_adapter((x[fit], w[fit]), y[fit])
            return predict((x[test], w[test]))
        first = once()
        # Perturb all held labels and all excluded fitting rows, never the legal query.
        y[test[0], :] = np.nan
        y[:, test[1]] = np.nan
        x[fit[0], test[1]] = np.nan
        w[fit[0], test[1]] = np.nan
        second = once()
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
            self.assertTrue(np.all(np.isfinite(first[key])))

    def test_features(self):
        h = self.r.normal(size=(2, 3, 3, 2, 8, 20))
        x, w = features(h)
        np.testing.assert_array_equal(x.reshape(2, 3, 8, 20), h[:, :, 2, 1])
        np.testing.assert_array_equal(w.reshape(2, 3, 8, 20), h[:, :, 0, 1])

    def test_actions(self):
        y = self.r.normal(size=(2, 3, 12, 2, 8, 2))
        pred = self.r.normal(size=(2, 3, 12, 8, 2))
        e = y[..., 0] - pred[:, :, :, None, :, 0]
        d = e[:, :, :1] - e
        pairs = np.stack([d[..., i] - d[..., j] for i in range(8) for j in range(i)])
        np.testing.assert_allclose(scores(pred, y)["actions_mm"], (pairs ** 2).mean((0, 2, 3, 4)))


if __name__ == "__main__":
    unittest.main()
