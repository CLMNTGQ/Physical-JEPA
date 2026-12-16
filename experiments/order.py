"""Held-back initialization test. Equal exposure, swapped order, no new data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from finite import X, OBS, LAW, MASS, cross, metrics, write_csv


def run(job):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    t, seed, order = job
    torch.manual_seed(seed)
    x, y, mass, law = map(torch.as_tensor, (X, OBS, MASS, LAW))
    def mlp(inp):
        return nn.Sequential(nn.Linear(inp, 48), nn.Tanh(), nn.Linear(48, 48),
                             nn.Tanh(), nn.Linear(48, 1))
    model, target = mlp(7), mlp(4)
    def forward(op):
        out = target(y)
        out = out-mass@out
        z = out/torch.sqrt(mass@(out**2))
        pred, optimal = model(x), law@z
        loss = 1+((pred-2*optimal)*pred).mean()-13*(z*(op@z)).sum()
        return loss, z, pred, optimal
    result = []
    schedule = [(float(order[0]), 200), (float(order[1]), 200), (t, 800)]
    if t == .85:
        schedule.append((t, 2400))
    total = 0
    for i, (retention, length) in enumerate(schedule):
        op = torch.as_tensor(cross(retention))
        opt = torch.optim.Adam(list(model.parameters())+list(target.parameters()), lr=.004)
        for j in range(length):
            if i >= 2 and j in (length*3//4, length*9//10):
                opt.param_groups[0]['lr'] *= .25
            opt.zero_grad(set_to_none=True)
            forward(op)[0].backward()
            opt.step()
        total += length
        if i >= 2:
            with torch.no_grad():
                loss, z, pred, m = (a.numpy() for a in forward(op))
            best = max(3.5, .9**6*(1+26*t**3/3))
            err = ((pred-m)**2).mean()
            result.append(dict(order='t'+order, t=t, seed=seed, steps=total,
                               **metrics(z, pred, best-(1-loss+err), err)))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=int, default=4)
    args = p.parse_args()
    jobs = list(product((.85, .88, .5), range(7000, 7032), ('01', '10')))
    with ProcessPoolExecutor(args.jobs) as pool:
        write_csv('order.csv', [row for group in pool.map(run, jobs) for row in group])
