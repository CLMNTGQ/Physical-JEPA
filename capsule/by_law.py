"""Exploratory localization using existing full-precision forecasts only."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from panels_capsule import N, BLOCK, PANELS, ACTIONS, save
from partner import decompose
from score_capsule import read_predictions, targets


def run(folder, dest):
    panel = PANELS[0]
    y = targets(panel, .002)
    truth = (y[N:]-y[:N])[..., 9]
    grouped = read_predictions(folder, panel[0])
    rows = []
    for (name, kind, _), x in grouped.items():
        if kind != "full" or name == "sensor_jepa":
            continue
        change = (x[:, N:]-x[:, :N])[..., 9]
        for law in range(3):
            for block, index in (("1", np.arange(BLOCK)), ("2", np.arange(BLOCK, N)),
                                 ("both", np.arange(N))):
                ids = index[index % 3 == law]
                for j, speed in enumerate(ACTIONS):
                    rows.append(dict(model=name, law=law, speed=speed, block=block,
                                     families=len(ids),
                                     **decompose(change[:, ids, j], truth[ids, j])))
    save(dest/"by_law.csv", rows)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("forecasts", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    run(args.forecasts, args.destination)
