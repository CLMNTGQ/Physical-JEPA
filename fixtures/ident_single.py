"""Post hoc diagnostic excluding the partner surface when identifying the law."""
import argparse
from pathlib import Path

import numpy as np

from ident_check import effect, rms, write
from ident_inverse import WINDOWS, independent
from panels import PANELS, outcomes, public


def score():
    for panel in PANELS:
        source, _ = public(panel)
        forecasts = {w: independent(source, w) for w in WINDOWS}
        target = outcomes(panel)
        for window, pred in forecasts.items():
            error = effect(pred) - effect(target)
            yield dict(panel=panel, window=window, n=len(source), effect_rmse_mm=rms(error),
                       first_mm=rms(error[:96]), second_mm=rms(error[96:]),
                       path_rmse_mm=rms(pred - target))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    folder = cli.parse_args().out
    folder.mkdir(exist_ok=True, parents=True)
    write(folder / 'single.csv', score())
