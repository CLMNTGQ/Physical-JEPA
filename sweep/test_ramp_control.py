"""Known-parameter force balance, timing and accounting checks."""
import csv
import math
from pathlib import Path
import tempfile
import unittest

from ramp_control import compression, evaluate, forecast


class RampControlTests(unittest.TestCase):
    def test_force_balance(self):
        for km in (0, 900):
            for r in (0, .002):
                for enabled in (False, True):
                    for z in (.004, .0079, .009):
                        force = 1100*z + km*(z-r) + (2500*max(z-.0079, 0) if enabled else 0)
                        self.assertAlmostEqual(compression(force,r,1100,km,enabled), z)

    def test_static_crossing_from_inverse_cosine(self):
        weight = (.820658+.095)*9.81
        exact_ms = 600*math.acos(1-2*8.69/weight)/math.pi
        for step in (125.,62.5):
            first, x = forecast(95,'relaxed',True,False,step)
            self.assertLessEqual(exact_ms, first)
            self.assertLess(first, exact_ms + step/1000)
            for z in x.values():
                self.assertAlmostEqual(z, 7.9+1000*(weight-8.69)/3600)
            self.assertIsNone(forecast(95,'relaxed',False,False,step)[0])
            self.assertIsNone(forecast(95,'elastic',True,True,step)[0])

    def test_unrecognized_source(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)/'altered.csv'
            src.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Unexpected fixture'):
                evaluate(src, Path(folder)/'out.csv')

    def test_complete_comparison(self):
        with Path(__file__).with_name('ramp_control.csv').open() as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 324)
        for mode, missed, worst, first in [('static',12,3626.75,530.75),
                                           ('one_state',0,32.25,4125.25),
                                           ('damped',0,19.25,4158.375)]:
            rows = [r for r in data if r['mode']==mode]
            self.assertEqual(len(rows),108)
            self.assertEqual(len({tuple(list(r.values())[:5]) for r in rows}),108)
            events = [r for r in rows if r['actual_first_ms']]
            self.assertEqual(len(events),12)
            self.assertEqual(sum(int(r['event_error']) for r in rows),0)
            self.assertEqual(sum(int(r['horizon_disagreements']) for r in rows),missed)
            self.assertEqual(max(float(r['timing_error_ms']) for r in events),worst)
            self.assertEqual({float(r['first_ms']) for r in events if r['material']=='memory'}, {first})
            self.assertLessEqual(max(float(r['grid_change_ms']) for r in events),.0625)
            self.assertLess(max(float(r['grid_change_mm']) for r in rows),.000022)
            if mode=='damped':
                self.assertLess(max(float(r[f'error_{h}_mm']) for h in (600,2400,8000)
                                    for r in rows),.5)
