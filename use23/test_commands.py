"""Recount the committed tables without any fitting or forecast archive."""
from hashlib import sha256
from math import sqrt
from statistics import mean
import unittest

import numpy as np

from commands import (BLOCK, CASES, COMMANDS, HERE, KY, N, NEURAL, PILOT, SEEDS,
                      commands, outcomes, rows, score, signed, verify, verify_packet)
from ranking import BLOCKS, CANDIDATE, MODELS, error, ranking, read_losses, wins


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = rows(HERE/'commands.csv')
        cls.table = {(r['mode'], r['command_m_s'], r['model'], r['block']): r for r in data}
        if len(data) != 600 or len(cls.table) != len(data):
            raise ValueError('Expected exactly 600 distinct scores')
        cls.fits = read_losses()

    def test_hash_scope(self):
        shape = (1, len(CASES), 2*N, 2, 3, 25)
        raw = np.zeros(shape)
        digest = sha256(raw[0, 0, :N].astype('<f8').tobytes()).hexdigest()
        ledger = {(mode, str(b), 'kernel', ''): digest for mode, b in CASES}
        raw[0, 0, N] = 1  # Rotated portion, excluded.
        verify(raw, 'kernel', ledger)
        raw[0, 0, N-1, 0, 0, 9] = 1
        with self.assertRaisesRegex(ValueError, 'Forecast mismatch'):
            verify(raw, 'kernel', ledger)

    def test_sign_time_contrast_and_seed_aggregation(self):
        f = np.zeros((2, 3, 25))
        f[0, :, 9], f[1, :, 9] = [3., 5., 8.], [1., 1., 2.]
        f[:, :, 10] = 99.
        np.testing.assert_array_equal(commands(signed(f)), [2., 4., 6., 4.])
        self.assertEqual(score(np.zeros(1), np.array([[-1.], [1.]]))['rmse_mm'], 1.)

    def test_observations_and_outcomes(self):
        for mode in KY:
            verify_packet(mode)
            off, on = [outcomes(mode, b)[:, :, :, 9] for b in (0, 1)]
            changes = on - off
            d = changes[:, 0] - changes[:, 1]
            for speed, y in zip(COMMANDS, (*d.T, d[:, 2]-d[:, 0]), strict=True):
                for block, data in zip(('1', '2', 'both'), (y[:BLOCK], y[BLOCK:], y), strict=True):
                    row = self.table[mode, speed, 'zero', block]
                    self.assertAlmostEqual(float(row['bias_mm']), -data.mean(), places=8)
                    self.assertAlmostEqual(float(row['rmse_mm']), np.sqrt((data**2).mean()), places=8)

    def test_fit_and_block_aggregation(self):
        prior = {(r['mode'], r['model']): r for r in rows(PILOT/'threshold.csv')}
        for mode in KY:
            for model in MODELS:
                for block, field in [('1', 'first_mm'), ('2', 'second_mm'), ('both', 'rmse_mm')]:
                    ids = BLOCKS if block == 'both' else [block]
                    scores = []
                    for speed in COMMANDS:
                        r = self.table[mode, speed, model, block]
                        self.assertEqual(int(r['families']), BLOCK*len(ids))
                        self.assertEqual(int(r['fits']), len(SEEDS) if model in NEURAL else 1)
                        mse = mean(error(self.fits, mode, speed, model, b) for b in ids)
                        self.assertAlmostEqual(sqrt(mse), float(r['rmse_mm']), places=8)
                        scores.append(mse)
                    self.assertAlmostEqual(sqrt(mean(scores[:3])), float(prior[mode, model][field]), places=8)

    def test_previous_latent_swaps(self):
        checked = 0
        for r in rows(PILOT/'latent_results/swaps.csv'):
            mode = r['source'][:-1]
            if r['donor'] != mode+'1' or r['swap'] not in ('self', 'weak', 'strong', 'all'):
                continue
            model, seed = ('zero', '') if r['swap'] in ('self', 'weak') else (r['encoder'], r['seed'])
            fit = self.fits[mode, model, r['block'], seed]
            self.assertAlmostEqual(mean(float(fit[c]) for c in COMMANDS[:3]),
                                   float(r['mse_mm2']), delta=1e-5)
            checked += 1
        self.assertEqual(checked, 480)

    def test_rankings(self):
        positions = {}
        for mode in KY:
            for speed in COMMANDS:
                scores = ranking(self.fits, mode, speed)
                for block in scores:
                    self.assertLess(block[CANDIDATE], min(block['zero'], block['fixed']))
                count = sum(wins(ranking(self.fits, mode, speed, seed)) for seed in SEEDS)
                if wins(scores) or count:
                    positions[mode, speed] = wins(scores), count
        self.assertEqual(positions, {
            ('low', '0.42'): (False, 3), ('low', '0.60'): (True, 6),
            ('low', '0.60-0.24'): (True, 4), ('mobile', '0.42'): (True, 6),
            ('mobile', '0.60'): (True, 3),
        })
