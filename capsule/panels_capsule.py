"""Reuse the frozen study panels, with a second assignment of the same bodies."""
from pathlib import Path
import sys
import numpy as np

PILOT = Path(__file__).resolve().parents[1] / "mode_test"
sys.path.insert(0, str(PILOT))
from experiment import ACTIONS, BLOCK, CASES, save  # noqa: E402

PANELS = (("mixed", 0), ("mobile", 1))
N = 2*BLOCK
DONOR = np.roll(np.arange(N).reshape(2, BLOCK), 3, axis=1).ravel()
assert np.all(DONOR % 3 == np.arange(N) % 3)


def both_assignments(body, supports):
    """One frozen body per row, one frozen support per option."""
    return np.concatenate([body, body[DONOR]]), np.concatenate([supports, supports])
