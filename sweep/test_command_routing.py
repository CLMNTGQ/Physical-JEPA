"""Mechanism and evaluation invariants for the frozen-command intervention."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from command_routing import contrasts, metrics, remap, route


class TestRouting(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(26)
        self.model = SimpleNamespace(reader=r.normal(size=(8, 4, 2)), offset=r.normal(size=(8, 2)),
                                     center=np.zeros((8, 2)), scale=np.full(2, 0.001))
        self.nominal = r.normal(size=(8, 4))
        self.z = r.normal(size=(2, 8, 4))

    def test_only_command_inputs_change(self):
        x = torch.arange(5 * 8 * 67).reshape(5, 8, 67)
        shifted = torch.stack([remap(k)(None, (x,))[0] for k in range(1, 8)])
        torch.testing.assert_close(shifted[..., :-3], x[..., :-3].expand(7, -1, -1, -1))
        for i in range(8):
            torch.testing.assert_close(shifted[:, :, i, -3:],
                                       x[:, [(i + k) % 8 for k in range(1, 8)], -3:].transpose(0, 1))

    def test_shift_is_predictor_only_and_nominal_cancels(self):
        expected = np.stack([(self.z[0, (a + 3) % 8] - self.z[1, (a + 3) % 8])
                             @ self.model.reader[a] for a in range(8)])
        for anchor in (self.nominal, np.zeros_like(self.nominal)):
            _, xy = route(self.model, self.z, anchor, shift=3)
            np.testing.assert_allclose(xy[0] - xy[1], expected, atol=1e-6)

    def test_nominal_endpoint_is_fixed_for_all_interventions(self):
        for opts in ({}, {"shift": 7}, {"flat_predictor": True}, {"flat_reader": True},
                     {"flat_predictor": True, "flat_reader": True}):
            _, y = route(self.model, self.nominal, self.nominal, **opts)
            ref = np.stack([z @ w for z, w in zip(self.nominal, self.model.reader)])
            np.testing.assert_allclose(y, ref + self.model.offset, atol=1e-6)

    def test_same_code_change_can_yield_different_command_responses(self):
        z, xy = route(self.model, self.z, self.nominal, flat_predictor=True)
        self.assertLess((z[1] - z[0]).std(0).max(), 1e-12)
        self.assertGreater((xy[1] - xy[0]).std(0).min(), 0.1)
        _, both = route(self.model, self.z, self.nominal, flat_predictor=True, flat_reader=True)
        self.assertLess((both[1] - both[0]).std(0).max(), 1e-6)

    def test_reference_weight_and_effect_sign(self):
        xy = np.zeros((2, 3, 12, 8, 2))
        xy[:, :, 0] = 2.
        truth = xy[:, :, :, None].repeat(2, 3)
        rows = {k: v for k, v, _ in metrics(truth, xy)}
        for loss in rows.values():
            np.testing.assert_array_equal(loss, 0.)
        rows = {k: v for k, v, _ in metrics(truth, np.zeros_like(xy))}
        np.testing.assert_allclose(rows["effect"], 4 * 11 / 12)
        np.testing.assert_allclose(rows["xy"], 2 * (1 + 1 / 12))
        np.testing.assert_array_equal(rows["action_gap"], 0.)

    def test_average_paired_losses_before_bootstrap(self):
        loss = np.r_[np.ones(16), -np.ones(16)] + 5.
        v = contrasts(loss, np.full(32, 5.), np.full((2, 32), 1 / 32))
        self.assertEqual(v["low_mm2"], 0.)
        self.assertEqual(v["high_mm2"], 0.)
        self.assertEqual(v["block320_minus_mm2"], 1.)
        self.assertEqual(v["block336_minus_mm2"], -1.)


if __name__ == "__main__":
    unittest.main()
