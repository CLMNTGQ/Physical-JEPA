"""Score frozen response functions and an isolated privileged mass diagnostic."""
from pathlib import Path
import csv
import hashlib
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from panels_capsule import ACTIONS, BLOCK, DONOR, N, PANELS, both_assignments, save
from experiment import design
from score_capsule import targets
from mass import predict

METHODS = ("interventions", "sensor_jepa", "fixed", "direct_both", "signed")


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def old_read(sealed, key, signatures):
    x = np.load(sealed/(key+".npy"), allow_pickle=False)
    if digest(x) != signatures[key]:
        raise ValueError(f"Original mismatch for {key}")
    return x


def rms(x):
    return np.sqrt(np.mean(x*x))


def metrics(p, t, ids, path):
    f = p[..., 9][:, ids]
    d = p[..., 9][:, ids+N]-f
    original = t[ids, :, 9]
    truth = t[N+ids, :, 9]-original
    product = d*truth
    return dict(families=len(ids), fits=len(p), endpoint_mm=rms(f-original),
                path_mm=rms(p[:, ids]-t[ids]) if path else "",
                change_mm=rms(d-truth), zero_change_mm=rms(truth),
                agreement=np.mean((product > 0) + .5*(product == 0)),
                projection=np.mean(d*truth)/np.mean(truth**2))


def score(sealed, folder, dest):
    dest.mkdir(exist_ok=True, parents=True)
    records = rows(folder/"frozen.csv")
    archived = rows(HERE.parent/"results/predictions.csv")
    signatures = {r["key"]: r["sha256"] for r in archived}
    packets = {r["key"]: r["packet_sha256"] for r in archived}
    expected = {(p, method, seed, b) for p, _ in PANELS for method in METHODS
                for seed in range(1801, 1807) for b in (0, 16, 32)}
    actual = {(r["panel"], r["model"], int(r["seed"]), int(r["bits"])) for r in records}
    if expected != actual or len(actual) != len(records):
        raise ValueError("Missing or repeated rows")
    output, fits, proxies = [], [], []
    mass = design()[0]
    for panel in PANELS:
        name = panel[0]
        truth = targets(panel, .002)
        all_ids = np.arange(N)
        groups = {"mobile": all_ids} if name == "mobile" else {
            "mixed": all_ids, "spring": all_ids[::3], "relax": all_ids[1::3],
            "threshold": all_ids[2::3]}
        models = {}

        def add(model, bits, rule, y):
            if y.shape != (2*N, 3, 25) or not np.isfinite(y).all():
                raise ValueError("Bad trajectory")
            models.setdefault((model, bits, rule), []).append(y)

        for r in records:
            if r["panel"] != name:
                continue
            key, model, bits = r["key"], r["model"], int(r["bits"])
            with np.load(folder/(key+".npz"), allow_pickle=False) as data:
                v = dict(data)
            if (digest(np.concatenate([a.ravel() for a in v.values()])) != r["values_sha256"]
                    or packets[r["original"]] != r["packet_sha256"]):
                raise ValueError(key)
            add(model, bits, "original", old_read(sealed, r["original"], signatures))
            for rule in ("linear", "interpolate", "identity"):
                add(model, bits, rule, v[rule])
            for group, ids in groups.items():
                q = v["ratio"]
                proxies.append(dict(group=group, model=model, bits=bits, seed=r["seed"],
                                    true_mean=mass[ids].mean(), estimated_mean=q[ids].mean(),
                                    ratio_rmse=rms(q[ids]-mass[ids]),
                                    delta_rmse=rms((q-mass)[DONOR[ids]]-(q-mass)[ids])))
            if not bits:
                # The only extra information is the mass, for diagnosis only.
                m, s = both_assignments(mass, v["supports"])
                y = predict(s, m, ACTIONS, "linear")
                add(model, bits, "oracle_mass", y[:, 0]-y[:, 1])
        for method in ("mechanics", "kernel"):
            for bits in (0, 16, 32):
                kind = ("parameters" if method == "mechanics" else "response") if bits else "full"
                key = f"{name}_{method}__{kind}_{bits}"
                add(method, bits, "original", old_read(sealed, key, signatures))
        for (method, bits, rule), values in models.items():
            p = np.stack(values)
            path = not (method == "signed" and rule == "original")
            for group, ids in groups.items():
                meta = dict(group=group, model=method, bits=bits, rule=rule)
                for label, ix in (("1", ids[ids < BLOCK]), ("2", ids[ids >= BLOCK]), ("both", ids)):
                    output.append(dict(**meta, block=label, **metrics(p, truth, ix, path)))
                if len(values) == 6:
                    for seed, a in enumerate(values, 1801):
                        fits.append(dict(**meta, seed=seed, **metrics(a[None], truth, ids, path)))
    save(dest/"scores.csv", output)
    save(dest/"fits.csv", fits)
    save(dest/"ratio.csv", proxies)


if __name__ == "__main__":
    score(*[Path(p) for p in sys.argv[1:]])
