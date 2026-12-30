"""Score response-curve capsules after both arms have been sealed."""
from pathlib import Path
import sys
import numpy as np
from mass_scores import rows, digest, rms, N, BLOCK, PANELS, targets, save, METHODS


def run(folder, previous, dest):
    records = rows(folder/"curve_hashes.csv")
    if len(records) != len(METHODS)*6*len(PANELS)*2*2*2:
        raise ValueError("Missing or repeated configuration")
    manifest = {r["key"]: r for r in rows(previous/"frozen.csv")}
    table, fits = [], []
    for panel in PANELS:
        name = panel[0]
        truth = targets(panel, .002)[..., 9]
        ids = np.arange(N)
        groups = {"mobile": ids} if name == "mobile" else {
            "mixed": ids, "spring": ids[::3], "relax": ids[1::3], "threshold": ids[2::3]}
        for model in METHODS:
            full = []
            for seed in range(1801, 1807):
                key = f"{name}_{model}_{seed}_0"
                with np.load(previous/(key+".npz"), allow_pickle=False) as archive:
                    values = dict(archive)
                if digest(np.concatenate([a.ravel() for a in values.values()])) != manifest[key]["values_sha256"]:
                    raise ValueError("Bad uncompressed reference")
                full.append(values["linear"][..., 9])
            ref = np.stack(full)
            for bits in (16, 32):
                for rule in ("ordinary", "weighted"):
                    for arm in ("proxy", "catalogue"):
                        rows_for_fit = [r for r in records if r["panel"] == name and r["model"] == model
                                        and int(r["bits"]) == bits and r["rule"] == rule and r["arm"] == arm]
                        if [int(r["seed"]) for r in rows_for_fit] != list(range(1801, 1807)):
                            raise ValueError("Fit order")
                        preds = []
                        for row in rows_for_fit:
                            prediction = np.load(folder/(row["key"]+".npy"), allow_pickle=False)
                            if digest(prediction) != row["prediction_sha256"]:
                                raise ValueError("Forecast hash")
                            preds.append(prediction)
                        p = np.stack(preds)
                        err = p-truth
                        delta = err[:, N:]-err[:, :N]
                        for group, ix in groups.items():
                            meta = dict(group=group, model=model, bits=bits, rule=rule, arm=arm)
                            for label, h in (("1", ix[ix < BLOCK]), ("2", ix[ix >= BLOCK]), ("both", ix)):
                                table.append(dict(**meta, block=label, families=len(h),
                                                  endpoint_mm=rms(err[:, h]), change_mm=rms(delta[:, h]),
                                                  full_shift_mm=rms((p-ref)[:, h]) if arm=="proxy" else "",
                                                  full_change_shift_mm=rms(((p-ref)[:, N:]-(p-ref)[:, :N])[:, h])
                                                  if arm=="proxy" else ""))
                            for i in range(len(p)):
                                fits.append(dict(**meta, seed=i+1801, endpoint_mm=rms(err[i, ix]),
                                                 change_mm=rms(delta[i, ix])))
    save(dest/"curve_scores.csv", table)
    save(dest/"curve_fits.csv", fits)


if __name__ == "__main__":
    run(*[Path(p) for p in sys.argv[1:]])
