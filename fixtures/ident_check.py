"""Development-only observability checks. No fitting and no model selection."""
import argparse
import csv
from pathlib import Path

import numpy as np

from dynamics import simulate
from ident_inverse import WINDOWS, candidates, forward, select
from panels import ACTIONS, PANELS, SOURCE, design, outcomes, public


def effect(x):
    return x[:, 0, :, 9] - x[:, 1, :, 9]


def rms(z):
    return np.sqrt(np.mean(z**2))


def collision():
    """Fixed two-law control with the same weak sources and different answers."""
    m = .55
    k = np.array([340., 300.])
    level = np.array([1, 2])[:, None, None]
    body = simulate(m, 200., .16, SOURCE, level)
    material = simulate(1., k[:, None], .16, SOURCE, level)
    h = np.concatenate((body, material), axis=1)
    np.testing.assert_array_equal(h[0, :, 0], h[1, :, 0])
    strong = np.max(np.abs(h[0, :, 1] - h[1, :, 1]))
    d = effect(simulate(m, k[:, None], .16, ACTIONS, level))
    for j, speed in enumerate(ACTIONS):
        yield dict(speed_m_s=speed, max_weak_discrepancy_mm=0.,
                   max_strong_discrepancy_mm=strong, level1_mm=d[0, j],
                   level2_mm=d[1, j], min_rmse_mm=abs(d[0, j] - d[1, j]) / 2)


def data(panel):
    h, law = public(panel)
    saved = {}
    for window in WINDOWS:
        fit = candidates(h, window)
        for access in ('known', 'inferred'):
            params = select(fit, law if access == 'known' else None)
            saved[window, access] = params, forward(*params)
    # Access hidden parameters and query outcomes here only after predictions.
    m, k, tau, actual, _ = design(panel)
    target = outcomes(panel)
    d = effect(target)
    np.testing.assert_array_equal(actual, law)
    for (window, access), ((mp, kp, tp, lp), pred) in saved.items():
        err = effect(pred) - d
        for i in range(len(h)):
            yield dict(panel=panel, window=window, access=access, family=i,
                       level=law[i], selected=lp[i], zero_mse_mm2=np.mean(d[i]**2),
                       effect_mse_mm2=np.mean(err[i]**2),
                       path_mse_mm2=np.mean((pred[i] - target[i])**2),
                       mass_abs_g=1000 * abs(mp[i] - m[i]),
                       stiffness_mae_N_m=np.mean(abs(kp[i] - k[i])),
                       tau_mae_ms=1000 * np.mean(abs(tp[i] - tau[i])) if law[i] else '')


def aggregate(rows):
    for panel in PANELS:
        for window in WINDOWS:
            for access in ('known', 'inferred'):
                panel_rows = [r for r in rows if (r['panel'], r['window'], r['access'])
                              == (panel, window, access)]
                if len(panel_rows) != 192:
                    raise ValueError('Missing panel rows')
                groups = dict(all=panel_rows, first=panel_rows[:96], second=panel_rows[96:])
                for law in np.unique([r['level'] for r in panel_rows]):
                    groups['level' + str(law)] = [r for r in panel_rows if r['level'] == law]
                for group, items in groups.items():
                    def average(key):
                        values = [r[key] for r in items if r[key] != '']
                        return np.mean(values) if values else ''
                    yield dict(panel=panel, window=window, access=access, group=group, n=len(items),
                               correct_law=sum(int(r['level'] == r['selected']) for r in items),
                               zero_rmse_mm=np.sqrt(average('zero_mse_mm2')),
                               effect_rmse_mm=np.sqrt(average('effect_mse_mm2')),
                               path_rmse_mm=np.sqrt(average('path_mse_mm2')),
                               mass_mae_g=average('mass_abs_g'),
                               stiffness_mae_N_m=average('stiffness_mae_N_m'),
                               tau_mae_ms=average('tau_mae_ms'))


def write(path, rows):
    rows = list(rows)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, '.10g') if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    records = [r for panel in PANELS for r in data(panel)]
    write(out / 'summary.csv', aggregate(records))
    for panel in PANELS:
        write(out / (panel + '.csv'), [r for r in records if r['panel'] == panel])
    write(out / 'collision.csv', collision())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    run(cli.parse_args().out)
