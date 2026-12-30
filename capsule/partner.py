"""Exploratory projection of partner-change errors. See AUDIT.md."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from panels_capsule import N, BLOCK, PANELS, save
from score_capsule import read_predictions, targets, rms


def decompose(pred, truth):
    scale = np.mean(pred*truth)/np.mean(truth**2)
    amplitude = rms(truth)
    along = abs(1-scale)*amplitude
    across = rms(pred-scale*truth)
    error = rms(pred-truth)
    np.testing.assert_allclose(error**2, along**2+across**2, atol=1e-12, rtol=1e-12)
    return dict(truth_mm=amplitude, forecast_mm=rms(pred), projection=scale,
                parallel_mm=along, orthogonal_mm=across, error_mm=error)


def run(folder, dest):
    rows = []
    for panel in PANELS:
        y = targets(panel, .002)
        truth = (y[N:]-y[:N])[..., 9]
        for (name, kind, bits), x in read_predictions(folder, panel[0]).items():
            pred = (x[:, N:]-x[:, :N])[..., 9]
            for label, ix in (("1", slice(0, BLOCK)), ("2", slice(BLOCK, N)),
                              ("both", slice(None))):
                rows.append(dict(panel=panel[0], model=name, allocation=kind, bits=bits,
                                 block=label, **decompose(pred[:, ix], truth[ix])))
    save(dest/"partner.csv", rows)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("forecasts", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    run(args.forecasts, args.destination)
