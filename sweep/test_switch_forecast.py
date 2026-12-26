"""Small algebra and information-boundary checks, with no simulation."""
import unittest
import numpy as np
from response import folds
from switch_scale import multiplier, inner_splits, moments
from switch_replay import SHAPE, digest
from switch_forecast import ARMS, KEEP, compose, errors, fit_rule, gap, kinematics, target_values


class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(349)
        self.x = self.r.normal(size=(2, 2, 12, 4))
        self.w = np.repeat(self.r.normal(size=(2, 2, 1, 4)), 12, 2)
        self.z = gap(self.r.normal(size=(2, 2, 12, 2, 2, 8, 32)))
        self.y = gap(self.r.normal(size=(2, 2, 12, 2, 2, 8, 42)))
        self.anchor = gap(self.r.normal(size=(2, 2, 12, 2, 8, 32)))

    def test_times(self):
        h = self.r.normal(size=(5, 8, 8, 20))
        s = self.r.normal(size=(5, 2, 8, 2, 20))
        for i, a in enumerate(ARMS):
            s[:, i, a] = h[:, a, 6:]
        x = compose(h, s)
        for i, a in enumerate(ARMS):
            np.testing.assert_array_equal(x[:, i, a], h[:, a])
            for b in range(8):
                np.testing.assert_array_equal(x[:, i, b, :6], h[:, a, :6])
                np.testing.assert_array_equal(x[:, i, b, 6:], s[:, i, b])
        s[2, 1, 2, 0, 0] += .2
        with self.assertRaises(AssertionError):
            compose(h, s)

    def test_layout(self):
        s = self.r.normal(size=(2, 3, 2, 12, 2, 8, 2, 20))
        xy = self.r.normal(size=(2, 3, 2, 12, 2, 8, 2))
        v = target_values(s, xy, np.full(20, 2.))
        np.testing.assert_allclose(v[1, 2, 7, 0, 1, 2, 20:40], .5*s[1, 2, 0, 7, 1, 2, 1])
        np.testing.assert_allclose(v[1, 2, 7, 0, 1, 2, 40:], 1000*xy[1, 2, 0, 7, 1, 2])

    def test_isolation(self):
        call, _ = fit_rule((self.x, self.w), self.anchor, self.z, self.y)
        single = call((self.x[0, 0, 3], self.w[0, 0, 3]), self.anchor[0, 0, 3])
        # Every other query may change without influencing this one.
        self.x[1] *= 90
        self.w[1] += 12
        self.anchor[0, 0, 4:] *= -5
        full = call((self.x, self.w), self.anchor)
        for a, b in zip(single, full):
            for key, value in a.items():
                np.testing.assert_allclose(value, b[key][0, 0, 3], atol=1e-10)
                np.testing.assert_allclose(value[KEEP], 0, atol=1e-10)

    def test_null_and_direction(self):
        a = np.zeros_like(self.anchor)
        call, _ = fit_rule((self.x, self.w), a, self.z*0, self.y*0)
        phat, _ = call((self.x, self.w), a)
        for p in phat.values():
            np.testing.assert_array_equal(p, 0.)
        obs = np.zeros_like(self.y)
        obs[:, :, 1:, :, 1, 3, 20:40] = 2.
        metrics = errors(phat["repeat"], obs, np.zeros((2, 2, 12, 2, 2)))
        self.assertAlmostEqual(metrics["sensor_80"][1, 1, 3], 4*11/12)
        np.testing.assert_array_equal(metrics["sensor_70"], 0)
        np.testing.assert_array_equal(metrics["xy_mm"], 0)

    def test_reversing_launch(self):
        case = (self.x, self.w)
        one, _ = fit_rule(case, self.anchor, self.z, self.y)
        two, _ = fit_rule(case, self.anchor, self.z[:, :, :, ::-1], self.y[:, :, :, ::-1])
        for da, db in zip(one(case, self.anchor), two(case, self.anchor)):
            for name in da:
                np.testing.assert_allclose(da[name], db[name], atol=1e-9, rtol=1e-9)

    def test_replay_integrity(self):
        const = np.zeros((3, 2, 12, 8, 8, 20), dtype="<f4")
        suffix = np.zeros(SHAPE, dtype="<f4")
        ref = digest(suffix, const, 320)
        suffix[0, 0, 0, 0, 1, 0, 0] = 1.
        self.assertNotEqual(ref, digest(suffix, const, 320))
        suffix[0, 0, 0, 1, 2, 1, 0] = 1.
        with self.assertRaises(ValueError):
            digest(suffix, const, 320)
        suffix.fill(np.nan)
        with self.assertRaises(ValueError):
            digest(suffix, const, 320)

    def test_exclusion(self):
        tested = np.zeros((32, 3), int)
        for train, test in folds():
            self.assertFalse(np.intersect1d(train[0], test[0]).size)
            self.assertFalse(np.intersect1d(train[1], test[1]).size)
            self.assertEqual(tested[train].shape, (16, 2))
            tested[test] += 1
        np.testing.assert_array_equal(tested, 1)

    def test_training_data_are_frozen_at_query_time(self):
        call, _ = fit_rule((self.x, self.w), self.anchor, self.z, self.y)
        sample = ((self.x[0, 0, 2].copy(), self.w[0, 0, 2].copy()), self.anchor[0, 0, 2].copy())
        before = call(*sample)
        for array in (self.x, self.w, self.z, self.y, self.anchor):
            array.fill(np.nan)
        after = call(*sample)
        for da, db in zip(before, after):
            for name in da:
                np.testing.assert_array_equal(da[name], db[name])

    def test_inner_folds(self):
        for fit, hold in folds():
            seen = set()
            for a, b in inner_splits():
                u = [(f.ravel()[i.ravel()]) for f, i in zip(fit, a)]
                v = [(f.ravel()[i.ravel()]) for f, i in zip(fit, b)]
                for train, val, test in zip(u, v, hold):
                    self.assertFalse(np.intersect1d(train, val).size)
                    self.assertFalse(np.intersect1d(train, test).size)
                    self.assertFalse(np.intersect1d(val, test).size)
                seen.update((family, v[1].item()) for family in v[0])
            self.assertEqual(len(seen), 32)

    def test_shrinkage(self):
        self.assertEqual(multiplier(-1, 2), 0.)
        self.assertEqual(multiplier(3, 2), 1.)
        self.assertEqual(multiplier(0, 0), 0.)
        p = self.y.mean(3)
        cross, power, _ = moments(4*p, self.y)
        self.assertAlmostEqual(multiplier(cross.sum(), power.sum()), .25)

    def test_constant_speed_control(self):
        cmd = np.zeros((8, 3))
        cmd[2, 2] = -.75
        cmd[0, 0] = .2
        h = np.zeros((3, 3, 2, 8, 20))
        h[..., 1, :, 2] = -.75
        p = kinematics(h, cmd, np.ones(20))
        np.testing.assert_allclose(p[0, 0, 40:], [80., 0.])
        self.assertAlmostEqual(p[0, 2, 22], -.75)
        np.testing.assert_array_equal(p[KEEP], 0.)


if __name__ == "__main__":
    unittest.main()
