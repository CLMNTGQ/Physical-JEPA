"""Reproduce the original quantized pilot and document the correction.

This file alone deliberately recreates the batch-dependent reference. The
canonical eight-row quantizations in sources.py agree with the first study.
"""
import json
import numpy as np

from bridge import S, T
from cross_seal import ARMS, forecast, record, sources
from geometry import X
from sources import Frozen, HERE, PILOT_BYTES, codec


class ArchivedPilot(Frozen):
    def axis(self, x, role):
        signs = np.pad(X[x], ((0, 0), (0, 3)))
        c = codec(self.params, role)
        return c.open(c.seal(c.mean+(signs*c.sd) @ c.axes))


def reproduce(w):
    if w.name != "pilot_1801":
        raise ValueError("the correction is specific to the portable pilot")
    original = ArchivedPilot(w.name, w.params, w.digest)
    for role, expected in PILOT_BYTES.items():
        c = codec(w.params, role)
        signs = np.pad(X, ((0, 0), (0, 3)))
        assert c.seal(c.mean+(signs*c.sd) @ c.axes).tobytes().hex() == expected
    a = S[ARMS["chosen"]]//8
    changed = np.flatnonzero(np.max(abs(original.axis(a, "body")-w.axis(a, "body")), axis=1) > 1e-8)
    archived = [forecast(original, k) for k in ARMS]
    corrected = [forecast(w, k) for k in ARMS]
    seal = json.loads((HERE/"crossing_seal.json").read_bytes())["records"][24]
    if json.loads(json.dumps(record(original, archived))) != seal:
        raise ValueError("archived pilot did not replay")
    # Identical scoring inputs. The change concerns calibration and checks.
    for role, x in (("body", T//8), ("support", T%8)):
        np.testing.assert_allclose(original.axis(x, role), w.axis(x, role), atol=1e-13)
    from cross_score import audit
    return dict(note="Retrospective quantization repair. The original pilot is superseded.",
                frozen_hex=PILOT_BYTES, changed_training_rows_zero_based=changed.tolist(),
                corrected=record(w, corrected), original_scores=audit(original, archived),
                corrected_scores=audit(w, corrected))


if __name__ == "__main__":
    pilot = next(w for w in sources() if isinstance(w, Frozen))
    print(json.dumps(reproduce(pilot), indent=2, allow_nan=False))
