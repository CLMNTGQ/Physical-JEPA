"""Audit the two-message ratio estimates on the same exposed families."""
from pathlib import Path
import sys
import numpy as np
from mass_scores import (rows, digest, metrics, rms, N, BLOCK, DONOR, PANELS, design,
                         targets, save, HERE, METHODS)


def run(folder, dest):
    previous = {r["key"]: r for r in rows(dest/"frozen.csv")}
    records = rows(folder/"paired.csv")
    if len(records) != len(previous) or {r["key"] for r in records} != set(previous):
        raise ValueError("Incomplete paired packet manifest")
    mass = design()[0]
    truth_ratio = np.concatenate((mass, mass[DONOR]))
    output, fits = [], []
    for panel in PANELS:
        name = panel[0]
        truth = targets(panel, .002)
        all_ids = np.arange(N)
        groups = {"mobile": all_ids} if name == "mobile" else {
            "mixed": all_ids, "spring": all_ids[::3], "relax": all_ids[1::3],
            "threshold": all_ids[2::3]}
        for model in METHODS:
            for rate in (0, 16, 32):
                data = []
                for r in records:
                    if r["panel"] != name or r["model"] != model or int(r["bits"]) != rate:
                        continue
                    with np.load(folder/(r["key"]+".npz"), allow_pickle=False) as archive:
                        v = dict(archive)
                    if (digest(np.concatenate([a.ravel() for a in v.values()])) != r["values_sha256"]
                            or r["packet_sha256"] != previous[r["key"]]["packet_sha256"]):
                        raise ValueError("Forecast or packet mismatch")
                    data.append(v)
                if len(data) != 6:
                    raise ValueError("Missing fit")
                for rule in ("constant", "relaxation"):
                    p = np.stack([r[rule] for r in data])
                    q = np.stack([r[rule+"_ratio"] for r in data])
                    for group, ids in groups.items():
                        meta = dict(group=group, model=model, bits=rate, rule=rule)
                        for label, ix in (("1", ids[ids < BLOCK]), ("2", ids[ids >= BLOCK]), ("both", ids)):
                            both = np.r_[ix, ix+N]
                            pred = q[:, both]
                            output.append(dict(**meta, block=label, **metrics(p, truth, ix, True),
                                               ratio_rmse=rms(pred-truth_ratio[both, None]),
                                               mismatch=rms(pred[..., 0]-pred[..., 1]),
                                               estimated_mean=pred.mean()))
                        for seed, a in enumerate(p, 1801):
                            fits.append(dict(**meta, seed=seed, **metrics(a[None], truth, ids, True)))
    save(dest/"paired_scores.csv", output)
    save(dest/"paired_fits.csv", fits)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
