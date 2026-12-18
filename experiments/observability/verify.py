"""Post-pilot checks. Scalar integration, analytic alternatives and CSV checks."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import expit
from design import Design, RESULTS, N, SIGNS, W, MENU, AMP, NOISE, LAYOUTS
from controls import predict
from action_pilot import posterior_fraction


def scalar_path(drive, support, steps=1):
    """Integrate scalar speed parallel to the constant drive direction."""
    radius = np.sqrt(drive[..., 0]**2+drive[..., 1]**2)
    v = np.zeros_like(radius)
    x = v.copy()
    dt = .01/steps
    saved = []
    for k in range(8):
        scale = 1. if support else .85-.5*np.cos((2*k+1)*np.pi/8)
        for _ in range(10*steps):
            v = v+dt*(radius*scale-.75*v-.4*v**2)
            x = x+dt*v
        saved.append(x)
    return (np.stack(saved, -1)[..., None]*drive[..., None, :]/radius[..., None, None]).reshape(
        *drive.shape[:-1], 16)


def from_endpoint(m, steps=1):
    """Infer both alternatives from the final position only. No path labels."""
    xy = m.positions[..., -2:]
    size = np.linalg.norm(xy, axis=-1)
    grid = np.linspace(1.e-10, 4., 65537)
    radius = scalar_path(np.stack((grid, np.zeros_like(grid)), -1), True, steps)[:, -2]
    assert (np.diff(radius) > 0).all() and size.max() < radius[-1]
    drive = xy*(np.interp(size, radius, grid)/size)[..., None]
    # Solve G_middle x = f_start for each drive. Multiply by G_terminal.
    coef = np.linalg.solve(drive[:, :, 1].swapaxes(-1, -2), drive[:, :, 0].swapaxes(-1, -2))
    drives = (drive[:, :, 2].swapaxes(-1, -2) @ coef).swapaxes(-1, -2)
    paths = drives[m.commands[:, :, 0, 1, 1] > .5].reshape(N, 2, 2, 2)
    return scalar_path(m.menu @ paths, False, steps)


def table(out, name):
    with (out/(name+'.csv')).open() as h:
        return list(csv.DictReader(h))


def run(out, ref):
    if not __debug__:
        raise RuntimeError('Run the audit with assertions enabled')
    if ref:
        with np.load(ref) as f:
            assert np.array_equal(f['w'], W) and .035*f['unit'] == NOISE
    d = Design()
    assert len(table(out, 'scores')) == 216 and len(table(out, 'bounds')) == 72
    err = 0.
    for steps in (1, 2):
        for s in SIGNS:
            u = MENU*[1., np.exp(s*AMP)]
            actual = scalar_path(u@d.query.transpose(0, 2, 1), False, steps)
            err = max(err, np.abs(actual-d.truth(s, steps)).max())
            for case in (1., 'separate_bad', 'unknown', 'target_only'):
                m = d.memory(case, s, 'informative', steps)
                b1, b2 = d.offsets(case, s)
                mat = d.base.copy()
                mat[:, :, 0, :, 1] *= np.exp(np.column_stack([b1, b1, b2]))[..., None]
                drive = m.commands @ mat[d.order].swapaxes(-1, -2)
                err = max(err, np.abs(scalar_path(drive, True, steps)-m.positions).max())
        y = np.stack([d.truth(s, steps) for s in SIGNS], axis=1)
        m = d.memory('unknown', 1, 'informative', steps)
        pred = from_endpoint(m, steps)
        # Compare as an unordered two-point distribution.
        paired = np.minimum(abs(pred-y).max((1, 2, 3)), abs(pred[:, ::-1]-y).max((1, 2, 3)))
        assert paired.max() < 1.e-8
        cost = ((y[:, :, 2:]-d.goals[:, None, None])**2).mean(-1)
        est = ((pred[:, :, 2:]-d.goals[:, None, None])**2).mean(-1)
        best = cost.mean(1).argmin(-1)
        assert np.array_equal(est.mean(1).argmin(-1), best)
        lower = (cost-cost.min(-1, keepdims=True)).mean(1).min(-1)
        count = (np.diff(cost.argmin(-1), axis=1) != 0).sum()
        if steps == 1:
            choice, = table(out, 'choice')
            assert int(choice['switched']) == count
            assert np.isclose(float(choice['mean']), lower.mean(), atol=1.e-14, rtol=0.)
            assert np.allclose([float(r['raw_floor']) for r in table(out, 'actions')],
                               y.var(axis=1).mean((0, 2)), rtol=1.e-10, atol=1.e-15)
        print(f'substeps={10*steps}, changed optima={count}, mean minimum regret={lower.mean():.12g}, '
              f'max unordered endpoint error={paired.max():.4g}')
    assert err < 1.e-13
    print(f'Max position error with scalar integration {err:.4g}')
    # Compare bounds by integrating posterior variance conditional on the + world.
    sep = np.array([0., .1, 1., 2., 4., 8., 10., 14., 18., 22.])
    ref_risk = np.array([quad(lambda z: 4*np.exp(-z*z/2)/np.sqrt(2*np.pi)
                              * expit(z*r+r*r/2)*expit(-z*r-r*r/2), -15, 15, epsabs=1.e-14)[0]
                         for r in sep])
    assert abs(posterior_fraction(sep)-ref_risk).max() < 2.e-13
    for layout in LAYOUTS:
        m = d.noisify(d.memory(1., 1, layout))
        perm = [2, 0, 1]
        other = m._replace(tags=23-3*m.tags[:, perm], commands=m.commands[:, perm],
                           positions=m.positions[:, perm])
        outputs = predict(m)
        for k, f in predict(other).items():
            np.testing.assert_allclose(f, outputs[k], atol=1.e-12, rtol=0)
        # The same circuit should prefer the wrong surface in the adverse control.
        check = [row for row in table(out, 'scores') if row['method'] == 'prefer_C'
                 and row['layout'] == layout and row['arm'] == 'noisy']
        for row in check:
            if row['case'] in ('unknown', 'target_only'):
                assert float(row['response']) == 0.
            if row['case'] == '1' and layout == 'informative':
                assert all(float(row[k]) < .05 for k in ('raw_fraction', 'latent_fraction'))
            if row['case'] == 'separate_bad' and layout == 'informative':
                assert float(row['response']) == 0.
    print('Passed posterior quadrature, reference checks, label and path permutations, negative controls.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=RESULTS)
    parser.add_argument('--ref', type=Path, help='Optional frozen platform-ref.npz from the evidence study')
    args = parser.parse_args()
    run(args.out, args.ref)
