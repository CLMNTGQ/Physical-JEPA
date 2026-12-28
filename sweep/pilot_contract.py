"""Development contract only. Never opens held data, trains a network or releases forecasts."""
from dataclasses import dataclass
from itertools import product

import numpy as np

TIMES_MS = (400, 800, 1600, 2400)
SOURCE_ACTIONS = (5, 2)
STAGES = {"normalize", "fit", "readout", "tune", "calibrate", "evaluate"}
PHASE = {"normalize": "fit", "fit": "fit", "readout": "fit",
         "tune": "tune", "calibrate": "tune", "evaluate": "evaluate"}


@dataclass(frozen=True)
class Exposure:
    stage: str
    family: str
    reset_lineage: str
    body: str
    surface: str


def rectangle(bodies, surfaces):
    """Opaque factor keys have one canonical meaning throughout one manifest."""
    if len(bodies) != 2 or len(surfaces) != 2 or len(set(bodies)) != 2 or len(set(surfaces)) != 2:
        raise ValueError("Require two distinct loads and two distinct floors")
    if not all(isinstance(s, str) and s.strip() for s in (*bodies, *surfaces)):
        raise ValueError("Missing canonical factor key")
    return set(product(bodies, surfaces))


def audit_exposure(records, bodies, surfaces):
    """Check all declared access, including train-time statistics and calibration."""
    targets = rectangle(bodies, surfaces)
    families, lineages, held, stages = {}, {}, {}, set()
    for r in records:
        if r.stage not in STAGES or not all(isinstance(s, str) and s.strip() for s in
                                           (r.family, r.reset_lineage, r.body, r.surface)):
            raise ValueError("Unknown, untouched or incomplete record")
        stages.add(r.stage)
        phase = PHASE[r.stage]
        if (families.setdefault(r.family, phase) != phase or
                lineages.setdefault(r.reset_lineage, (phase, r.family)) != (phase, r.family)):
            raise ValueError("Shared family or reset lineage")
        key = r.body, r.surface
        if phase != "evaluate" and key in targets:
            raise ValueError("Target pair entered preparation")
        if phase == "evaluate" and key in targets:
            held.setdefault(r.family, {}).setdefault(r.reset_lineage, set()).add(key)
    if stages != STAGES or set(held) != {f for f, p in families.items() if p == "evaluate"}:
        raise ValueError("Incomplete manifest")
    if any(len(by_reset) != 2 or any(cells != targets for cells in by_reset.values())
           for by_reset in held.values()):
        raise ValueError("Need both matched launches and all four outcomes for each family")
    return tuple(sorted(held))


def source_tensor(library, body, surface, bridges, bodies, surfaces):
    """Build only one candidate's library, by whitelist. No metadata reaches the forecast."""
    held = rectangle(bodies, surfaces)
    if (body, surface) not in held or len(bridges) != 3 or len(set(bridges)) != 3:
        raise ValueError("Invalid query or source paths")
    data = np.empty((3, 3, 2, 120, 20), dtype=np.float64)
    for i, (other, ref) in enumerate(bridges):
        if other in bodies or ref in surfaces or not all(isinstance(s, str) and s.strip() for s in (other, ref)):
            raise ValueError("Reference aliases a held factor or is missing")
        for j, edge in enumerate(((body, ref), (other, ref), (other, surface))):
            if edge in held:
                raise ValueError("Query experience")
            for k, action in enumerate(SOURCE_ACTIONS):
                ticks, values = library[(*edge, action)]
                if not np.array_equal(ticks, np.arange(20, 2401, 20)):
                    raise ValueError("Expected 50 Hz sensor timestamps after launch")
                x = np.asarray(values)
                if x.shape != (120, 20) or x.dtype.kind != "f" or not np.isfinite(x).all():
                    raise ValueError("Expected finite 120 by 20 source readings")
                data[i, j, k] = x
    return data


def numerical_screen(xy_mm, families, *, upstream_passed):
    """Axes: family, integration step (2.5/1.25 ms), launch, load, surface, action, horizon, XY.

    Input order is light/heavy and fast/slow. Families and matched starts come from an
    evaluator-verified manifest. Only the terminal forward component drives the screen.
    """
    if upstream_passed is not True:
        return {"decision": "hold_simulator"}
    x = np.asarray(xy_mm, dtype=float)
    n = len(families)
    if len(set(families)) != n or x.shape != (n, 2, 2, 2, 2, 8, 4, 2) or not np.isfinite(x).all():
        raise ValueError("Incomplete or duplicated development evaluation")
    if n < 2:
        return {"decision": "insufficient_families"}
    d = x[:, :, :, :, 0, :, -1, 0] - x[:, :, :, :, 1, :, -1, 0]
    gamma = d[:, :, :, 1] - d[:, :, :, 0]
    repeated = (gamma[:, :, 0] * gamma[:, :, 1]).mean(axis=-1)
    sensitivity = np.square(gamma[:, 0] - gamma[:, 1]).mean(axis=(1, 2))
    margins = repeated - sensitivity[:, None]
    rng = np.random.default_rng(72130001)
    resamples = rng.integers(0, n, size=(5000, n))
    low = np.quantile(margins[resamples].mean(1).min(1), .025)
    r = gamma - gamma.mean(-1, keepdims=True)
    rep = (r[:,:,0] * r[:,:,1]).mean(axis=-1)
    noise = np.square(r[:,0]-r[:,1]).mean(axis=(1,2))
    r_low = np.quantile((rep-noise[:,None])[resamples].mean(1).min(1), .025)
    decision = "hold_interaction" if low<=0 else ("hold_action" if r_low<=0 else "audit_sources_only")
    return dict(decision=decision, action_lower_mm2=float(r_low),
                signed_rms_mm=float(np.sqrt((d**2).mean())),
                interaction_rms_mm=float(np.sqrt((gamma**2).mean())),
                coarse_product_mm2=float(repeated[:, 0].mean()),
                fine_product_mm2=float(repeated[:, 1].mean()),
                sensitivity_mm2=float(sensitivity.mean()), lower_mm2=float(low))
