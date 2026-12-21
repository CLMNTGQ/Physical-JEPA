"""Fixed training budget. The target encoder and all fitted transforms use train only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from memory import CMDS, FEATURES, NA, SEEDS, TR, Data, W
from torch import nn
from torch.nn import functional as F

METHODS = ("sensor", "command", "direct", "disagree", "cnp", "no_query")
STEPS = 420
RANK = 4


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Model(nn.Module):
    def __init__(self, mode, dec):
        super().__init__()
        self.mode = mode
        self.register_buffer("cmd", torch.tensor(CMDS))
        self.register_buffer("dec", torch.tensor(dec))
        self.edge = mlp(FEATURES, 48, 32)
        self.path = nn.GRU(32, 32, batch_first=True)
        self.gate = mlp(32 + 18 + 3, 32, 1)
        self.head = mlp(32 + 1 + 3, 64, (1 + RANK) * (208 if mode == "direct" else W))
        self.cnp = mlp(32 + 3, 48, 32)

    def forward(self, x, swap=False):
        n, p, length, _ = x.shape
        query = self.cmd[None, None].expand(n, p, -1, -1)
        enc = self.edge(x)
        if self.mode == "cnp":
            # Permutation-invariant conditional neural process with within-path role labels.
            role = F.one_hot(torch.arange(length).clamp(max=2), 3).float().expand(n, p, -1, -1)
            pooled = self.cnp(torch.cat([enc, role], -1)).mean((1, 2))
            value = pooled[:, None].expand(-1, NA, -1)
            info = torch.zeros_like(value[..., :1])
            alpha = torch.ones_like(query[..., :1]) / p
        else:
            mem = self.path(enc.reshape(n * p, length, -1))[1].reshape(n, p, 32)
            feats = mem[:, :, None, :].expand(-1, -1, NA, -1)
            if self.mode in ("direct", "disagree"):
                alpha = torch.ones_like(query[..., :1]) / p
                info = feats.std(1, unbiased=False).mean(-1, keepdim=True)
                if self.mode == "direct":
                    info = info * 0
                if swap:
                    info = info.roll(2, 0)
            else:
                cmd = torch.stack([x[:, :, 0, -6:], x[:, :, length // 2, -6:], x[:, :, -1, -6:]], 2)
                gate_in = torch.cat(
                    [
                        feats * 0 if self.mode == "command" else feats,
                        cmd.flatten(2)[:, :, None].expand(-1, -1, NA, -1),
                        query * 0 if self.mode == "no_query" else query,
                    ],
                    -1,
                )
                logit = self.gate(gate_in).clamp(-6, 6)
                if swap:
                    logit = logit.reshape(n // 2, 2, p, NA, 1).flip(1).reshape_as(logit)
                alpha = logit.softmax(1)
                info = logit.logsumexp(1)
            value = (feats * alpha).sum(1)
        output = self.head(torch.cat([value, info, query[:, 0]], -1)).reshape(n, NA, RANK + 1, -1)
        mean = output[:, :, 0]
        factor = output[:, :, 1:].transpose(1, 2)
        return mean, factor, torch.cat([value, info], -1), alpha.squeeze(-1)


def contrast(y):
    return y[..., 1:, :] - y[..., :1, :]


def energy(mean, U, y, eps):
    delta = contrast(mean - y)
    noise = torch.einsum("brad,bkr->bkad", contrast(U), eps)
    a, b = noise.chunk(2, dim=1)

    def norm(x):
        return x.square().mean((-1, -2)).clamp_min(1e-12).sqrt()

    return norm(delta[:, None] + noise).mean(1) - 0.5 * norm(a - b).mean(1)


def train(data, method, seed, folder):
    torch.manual_seed(seed)
    net = Model(method, data.dec)
    rng = torch.Generator().manual_seed(seed + 500)
    inputs = torch.tensor(
        np.stack(
            [
                data.history(key)[TR]
                for key in ("primary", "primary", "weak", "strong", "placebo", "medium")
            ]
        )
    )
    target = torch.tensor(data.raw[TR] if method == "direct" else data.z[TR])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.005)
    for step in range(STEPS):
        if step == int(0.8 * STEPS):
            opt.param_groups[0]["lr"] = 0.0006
        row = torch.randint(len(target), (48,), generator=rng)
        task = torch.randint(len(inputs), (48,), generator=rng)
        x = inputs[task, row].clone()
        noise = torch.randn(x[..., :-6].shape, generator=rng)
        x[..., :-6] += 0.02 * noise
        y = target[row]
        mu, u, *_ = net(x)
        eps = torch.randn(len(row), 6, RANK, generator=rng)
        if method == "cnp":
            # Conditional diagonal Gaussian with shared-action factors at evaluation.
            var = u.square().sum(1) + 0.01
            loss = 0.5 * ((mu - y).square() / var + var.log()).mean()
        else:
            loss = energy(mu, u, y, eps).mean() + 0.5 * (mu - y).square().mean()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    torch.save(net.state_dict(), folder / f"{method}-{seed}.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--skip-fitted", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = Data(args.root / "families")
    out = args.root / "fits"
    out.mkdir(exist_ok=True, parents=True)
    np.savez(
        out / "training.npz",
        mean=d.mean,
        std=d.std,
        center=d.center,
        scale=d.scale,
        pc=d.pc,
        sd=d.sd,
    )
    for s in SEEDS:
        for method in METHODS:
            if args.skip_fitted and (out / f"{method}-{s}.pt").exists():
                continue
            train(d, method, s, out)
            print("Fitted", method, s, flush=True)


if __name__ == "__main__":
    main()
