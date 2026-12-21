"""Frozen paired JEPA. Source histories only. No simulator or sibling at inference."""

import argparse
from pathlib import Path

import numpy as np
import torch
from common import ROOT
from sensor_jepa import SensorJEPA, digest


class Forecast:
    def __init__(self, file):
        with np.load(file, allow_pickle=False) as z:
            self.net = SensorJEPA("paired_jepa", torch.as_tensor(z["commands"]))
            self.net.load_state_dict({k: torch.from_numpy(z[k]) for k in self.net.state_dict()})
            self.net.eval()
            assert digest(self.net) == str(z["weights_sha256"])
            for k in ("mean", "std", "center", "scale", "reader", "offset", "source_commands"):
                setattr(self, k, z[k])

    @torch.no_grad()
    def __call__(self, histories):
        """One or more independent source sets [N,3 paths,3 edges,2 walks,8 times,20 sensors] to [N,8,2] mm."""
        x = np.asarray(histories, dtype=np.float32)
        if x.ndim != 6 or x.shape[1:] != (3, 3, 2, 8, 20) or not np.isfinite(x).all():
            raise ValueError("Expected finite source histories [N,3,3,2,8,20]")
        x = ((x - self.mean) / self.std).reshape(len(x), 3, 3, 320)
        h = np.concatenate([x, np.broadcast_to(self.source_commands, (*x.shape[:-1], 6))], -1)
        pred = self.net(torch.from_numpy(h))[0].numpy()
        xy = np.einsum("naj,ajk->nak", pred, self.reader) + self.offset
        return (self.center + xy.astype("f") * self.scale).astype(float) * 1000.0


def export(d, checkpoints, out):
    import csv

    from predictions import CMDS, SEEDS, TR, history_index
    from sensor_jepa import sensor_tensor

    out.mkdir(exist_ok=True, parents=True)
    with (out.parent / "results" / "training.csv").open() as f:
        hashes = {
            int(r["seed"]): r["weights_sha256"]
            for r in csv.DictReader(f)
            if r["mode"] == "paired_jepa"
        }
    for seed in SEEDS:
        model = SensorJEPA("paired_jepa", torch.tensor(CMDS))
        model.load_state_dict(
            torch.load(
                checkpoints / f"paired_jepa-{seed}.pt", map_location="cpu", weights_only=True
            )
        )
        assert digest(model) == hashes[seed]
        truth = d.raw[TR, :, -26:-24].astype(float)
        z = model.teacher(sensor_tensor(d, TR)).detach().numpy().astype(float)
        # Affine equivalent of memory.ridge(lambda=.05), folded once for inference.
        reader, offset = [], []
        for x, y in zip(z.swapaxes(0, 1), truth.swapaxes(0, 1)):
            a = (x - x.mean(0)) / np.sqrt(x.shape[1])
            dual = np.linalg.solve(a @ a.T + 0.05 * np.eye(len(a)), y - y.mean(0))
            w = a.T @ dual / np.sqrt(x.shape[1])
            reader.append(w)
            offset.append(y.mean(0) - x.mean(0) @ w)
        np.savez_compressed(
            out / f"paired-{seed}.npz",
            **{k: v.numpy() for k, v in model.state_dict().items()},
            mean=d.mean,
            std=d.std,
            center=d.center[:, -1, :2],
            scale=d.scale[:2],
            offset=np.stack(offset),
            reader=np.stack(reader),
            weights_sha256=hashes[seed],
            source_commands=CMDS[history_index("primary")[1]].reshape(3, 3, 6),
        )


def verify(weights):
    from common import FAMILIES, FIT

    h = []
    for f in FAMILIES[FIT::8]:
        with np.load(ROOT / f"bank/inputs-{f}.npz") as raw:
            np.testing.assert_array_equal(raw["family"], np.arange(f, f + 8))
            h.append(raw["history"])
    h = np.concatenate(h)
    assert h.shape == (32, 3, 12, 3, 3, 2, 8, 20)
    with np.load(ROOT / "results/paired_jepa.npz") as data:
        stored = data["paired_jepa"]
    for i, seed in enumerate(range(62181, 62186)):
        fn = Forecast(weights / f"paired-{seed}.npz")

        def one(k):
            return fn(h[:, :, k].reshape(-1, 3, 3, 2, 8, 20)).reshape(32, 3, 8, 2)

        result = np.stack([one(k) for k in range(12)], axis=2)
        np.testing.assert_allclose(result, stored[i], atol=1.0e-4, rtol=0.0)
        print(seed, "max deviation in mm", np.abs(result - stored[i]).max())
        # Query target is absent. Neither teacher nor another batch member can affect this prediction.
        batch = h[:, 0, 0].copy()
        original = fn(batch)
        batch[1:] = 0
        with torch.no_grad():
            for p in fn.net.teacher.parameters():
                p.fill_(0)
        np.testing.assert_array_equal(fn(batch)[0], original[0])
        assert original.std(axis=1).min() > 1.0


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, metavar="CHECKPOINTS")
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "weights")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.export:
        from predictions import Data, check_transform

        d = Data(a.root / "families")
        check_transform(d, a.root)
        export(d, a.export, a.out)
    if a.verify:
        verify(a.out)
    if not (a.export or a.verify):
        with np.load(ROOT / "bank/inputs-320.npz") as z:
            h = z["history"][0, 0, 0][None]
        print(Forecast(ROOT / "weights/paired-62181.npz")(h)[0])
