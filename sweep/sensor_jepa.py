"""Action-conditioned joint embedding prediction on off-target proprioceptive histories."""

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from common import save
from torch import nn
from torch.nn import functional as F

VARIANTS = ("jepa", "paired_jepa", "fixed_teacher", "direct_xy")
STEPS = 420
DECAY = 0.99


class SensorJEPA(nn.Module):
    """The predictor's only input is the source bank. EMA targets are used in training only."""

    def __init__(self, mode, commands):
        super().__init__()
        assert mode in VARIANTS
        self.mode = mode
        self.register_buffer("commands", commands)

        def mlp(i, h, o):
            return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))

        self.encoder = nn.Sequential(mlp(160, 96, 32), nn.LayerNorm(32))
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)
        self.paths = mlp(3 * (2 * 32 + 6), 96, 64)
        self.predictor = mlp(64 + 3, 96, 2 if mode == "direct_xy" else 32)

    def forward(self, h):
        # Three ordered interactions per path. Two commanded walks per interaction.
        assert h.shape[1:] == (3, 3, 326)
        token = self.encoder(h[..., :320].reshape(-1, 3, 3, 2, 160))
        edges = torch.cat((token.flatten(-2), h[..., 320:]), dim=-1)
        context = self.paths(edges.flatten(-2)).mean(1)
        candidates = self.commands.expand(len(h), -1, -1)
        z = self.predictor(torch.cat((context[:, None].expand(-1, 8, -1), candidates), dim=-1))
        return z, token

    @torch.no_grad()
    def update_target(self):
        if self.mode in ("jepa", "paired_jepa"):
            for target, student in zip(
                self.teacher.parameters(), self.encoder.parameters(), strict=True
            ):
                target.lerp_(student, 1 - DECAY)

    def objective(self, h, future):
        pred, tokens = self(h)
        with torch.no_grad():
            target = future if self.mode == "direct_xy" else self.teacher(future)
        base = F.mse_loss(pred, target)
        contrast = base.new_zeros(())
        if self.mode == "paired_jepa":
            # Siblings meet only here, after the two forward predictions.
            contrast = F.mse_loss(pred[0::2] - pred[1::2], target[0::2] - target[1::2])
        spread = (tokens.flatten(0, -2).var(0, unbiased=False) + 1e-4).sqrt()
        penalty = F.relu(0.5 - spread).mean()
        return base + contrast + 0.1 * penalty, (base, contrast, penalty)


def sensor_tensor(d, sl):
    a = (d.y[sl, ..., 6:] - d.mean) / d.std
    return torch.tensor(a.reshape(len(a), 8, 160))


def check_module(net):
    assert not any(p.requires_grad or p.grad is not None for p in net.teacher.parameters())
    assert not (
        {p.data_ptr() for p in net.encoder.parameters()}
        & {p.data_ptr() for p in net.teacher.parameters()}
    )


def digest(net):
    return hashlib.sha256(
        b"".join(t.cpu().numpy().tobytes() for t in net.state_dict().values())
    ).hexdigest()


def train(h, y, mode, seed, logs):
    torch.manual_seed(seed)
    from predictions import CMDS, TR

    net = SensorJEPA(mode, torch.tensor(CMDS))
    check_module(net)
    initial = [p.clone() for p in net.teacher.parameters()]
    gen = torch.Generator().manual_seed(seed + 500)
    optimizer = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad), lr=0.002, weight_decay=0.005
    )
    for step in range(STEPS):
        if step == 336:
            optimizer.param_groups[0]["lr"] = 0.0006
        families = torch.randint(256, (24,), generator=gen)
        idx = (2 * families[:, None] + torch.arange(2)).flatten()
        assert int(idx.max()) < TR.stop
        loss, terms = net.objective(h[idx], y[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        if step == 0:
            previous = next(net.teacher.parameters()).clone()
        optimizer.step()
        net.update_target()
        if step in (0, 99, 199, 299, 335, 419):
            drift = sum(
                (t - old).square().sum() for t, old in zip(net.teacher.parameters(), initial)
            ).sqrt()
            logs.append(
                dict(
                    mode=mode,
                    seed=seed,
                    step=step + 1,
                    base=float(terms[0].detach()),
                    pair=float(terms[1].detach()),
                    variance_penalty=float(terms[2].detach()),
                    total=float(loss.detach()),
                    teacher_drift=float(drift),
                )
            )
        if step == 0 and mode in ("jepa", "paired_jepa"):
            now = next(net.teacher.parameters())
            torch.testing.assert_close(
                now, DECAY * previous + (1 - DECAY) * next(net.encoder.parameters()).detach()
            )
    check_module(net)
    changed = any(not torch.equal(p, q) for p, q in zip(net.teacher.parameters(), initial))
    assert changed == (mode in ("jepa", "paired_jepa"))
    return net.eval(), float(loss.detach())


def train_and_read(d, inputs, out, checkpoints):
    from memory import EV, ridge
    from predictions import SEEDS, TR, worlds

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    training = torch.tensor(d.history()[TR])
    assert training.shape == (512, 3, 3, 326)
    y = sensor_tensor(d, TR)
    pos = d.raw[TR, :, -26:-24]
    future_xy = torch.tensor(pos)
    detail = []
    logs = []
    forecasts = {}
    for mode in VARIANTS:
        forecasts[mode] = []
        for seed in SEEDS:
            target = future_xy if mode == "direct_xy" else y
            net, loss = train(training, target, mode, seed, logs)
            if checkpoints:
                checkpoints.mkdir(parents=True, exist_ok=True)
                torch.save(net.state_dict(), checkpoints / f"{mode}-{seed}.pt")
            with torch.no_grad():
                if mode != "direct_xy":
                    z = net.teacher(y).numpy()
                    # One supervised probe per action after representation learning. No gradient to JEPA.
                    readers = [ridge(z[:, a], pos[:, a]) for a in range(8)]
                    spread = float(z.std(0).mean())
                    spectrum = np.linalg.svd((z - z.mean(0)).reshape(-1, 32), compute_uv=False) ** 2
                    participation = spectrum.sum() ** 2 / np.square(spectrum).sum()
                    assert spread > 0 and np.isfinite(participation)

                def decoded(h):
                    v, _ = net(torch.as_tensor(h))
                    v = v.numpy()
                    if mode != "direct_xy":
                        v = np.stack([fn(v[:, a]) for a, fn in enumerate(readers)], axis=1)
                    return d.center[:, -1, :2] + v * d.scale[:2]

                reconstruction = latent_error = ""
                if mode != "direct_xy":
                    true_z = net.teacher(sensor_tensor(d, EV)).numpy()
                    predicted_z = net(torch.tensor(d.history()[EV]))[0].numpy()
                    latent_error = float(np.mean((true_z - predicted_z) ** 2))
                    oracle = np.stack([fn(true_z[:, a]) for a, fn in enumerate(readers)], axis=1)
                    resid = (oracle - d.raw[EV, :, -26:-24]) * d.scale[:2] * 1000.0
                    reconstruction = np.sqrt(np.mean((resid[::2, :, 0] - resid[1::2, :, 0]) ** 2))
                raw = worlds(decoded, inputs)
                # Reordering worlds cannot change predictions. Original test families are development.
                np.testing.assert_array_equal(
                    raw[:, :, 0], worlds(decoded, inputs[:, :, ::-1].copy())[:, :, -1]
                )
                original = decoded(d.history()[EV]) * 1000.0
                truth = d.y[EV, :, -1, :2] * 1000.0
                error = original - truth
                pair = error[::2, :, 0] - error[1::2, :, 0]
                forecasts[mode].append(raw)
                detail.append(
                    dict(
                        mode=mode,
                        seed=seed,
                        steps=STEPS,
                        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                        last_loss=loss,
                        original_128_latent_mse=latent_error,
                        privileged_reader_rmse_mm=reconstruction,
                        teacher_std=spread if mode != "direct_xy" else "",
                        effective_dimensions=participation if mode != "direct_xy" else "",
                        original_128_xy_rmse_mm=np.sqrt(np.square(error).mean()),
                        original_128_effect_rmse_mm=np.sqrt(np.square(pair).mean()),
                        original_128_command2_rmse_mm=np.sqrt(np.square(pair[:, 2]).mean()),
                        weights_sha256=digest(net),
                    )
                )
                print(mode, seed, round(float(np.sqrt(np.square(pair).mean())), 4), flush=True)
        forecasts[mode] = np.stack(forecasts[mode])
    for name, value in forecasts.items():
        np.savez_compressed(out / (name + ".npz"), **{name: value})
    save(out / "training.csv", detail)
    save(out / "loss.csv", logs)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    arg = argparse.ArgumentParser()
    arg.add_argument("--root", type=Path, required=True)
    arg.add_argument("--raw", type=Path, required=True)
    arg.add_argument("--out", type=Path, required=True)
    arg.add_argument("--checkpoints", type=Path)
    opt = arg.parse_args()
    from predictions import Data, check_transform, read_histories

    d = Data(opt.root / "families")
    check_transform(d, opt.root)
    opt.out.mkdir(exist_ok=True, parents=True)
    train_and_read(d, read_histories(d, opt.raw), opt.out, opt.checkpoints)
