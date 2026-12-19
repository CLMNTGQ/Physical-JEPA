"""Independent of fitting. Mirrored adjustments and a local grazing calculation."""
from argparse import ArgumentParser
import numpy as np
from scipy.special import ndtr
from pathlib import Path
from plant import Families, SHIM, M, H, K, SIGMA, RESULTS, MM, forecast, free, motion
from inverse import endpoint_inverse
from assess import write, digest


def central(n):
    return np.repeat(np.array([[2.]*4+[5.]*4]), n, 0)


def offset(x, s):
    # Co-translate one whole component of the weak engagement graph.
    x[:, [0,2,5,6]] += s[:, None]
    return x


def shim():
    # Physical symmetry enforced on a much finer grid than sensor precision.
    mag = np.random.default_rng(SHIM).uniform(0., .7, 512)
    mag = np.rint(mag*2.**40)/2.**40
    a = np.r_[mag, -mag]
    y = []
    histories = []
    for sign in (1., -1.):
        x = offset(central(len(a)), sign*a)
        x[:,3] += a
        f = Families(len(a), SHIM, x)
        y.append(f.targets())
        histories.append({arm:f.history(arm) for arm in ('weak','strong')})
    np.testing.assert_array_equal(y[0], np.roll(y[1], 512, axis=0))
    assert np.all(np.abs(y[0][:,-1,-1]-y[1][:,-1,-1]) > 0)
    np.testing.assert_array_equal(y[0][:,0],y[1][:,0])
    rows = []
    for arm in ('weak','strong'):
        left, right = [h[arm] for h in histories]
        same = np.all(left.z == right.z, axis=(1,2,3,4))
        for x, v in zip(left[:2], right[:2]):
            np.testing.assert_array_equal(x,v)
        assert np.all(same == (arm == 'weak'))
        # A rule calibrated to the positive linkage observes the C terminal
        # through a known H reading. It never uses the unobserved target.
        c = left.u[:, :, 0,1].argmin(1)
        z = left.z[np.arange(len(c)),c,2,1,-1]
        estimate = endpoint_inverse(z, np.full(len(c), H))
        plus = forecast(estimate)
        minus = forecast(6.-estimate)
        neutral = .5*(plus+minus)
        for sign, target in zip((1,-1), y):
            score = lambda f: np.mean(np.square(MM*(f-target)))
            rows.append(dict(layout=arm,orientation=sign,n=len(a),same_inputs=same.sum(),
                             support_digest=digest(*(left if sign==1 else right)),
                             fixed_positive_mse=score(plus),neutral_mse=score(neutral),
                             paired_floor=np.square(MM*(y[0]-y[1])).mean()/4 if arm=='weak' else 0.))
    return rows


def grazing():
    # A submodel. Only the middle of route A can distinguish the alternatives.
    h = free(M)
    delta = .025*2.**(-np.arange(12))
    rows = []
    for case, g in [('grazing',h), ('regular',h-.35), ('inactive',h+.25)]:
        base = central(len(delta))
        base[:,5] = 2.+g
        ref = Families(len(delta),SHIM,base)
        moved = Families(len(delta),SHIM,offset(base.copy(), -delta))
        u = ref.history('intermediate',False)
        v = moved.history('intermediate',False)
        diff = v.z-u.z
        # Discard arithmetic roundoff when checking inactive edges.
        assert np.max(np.abs(diff[u.u != M])) < 2.e-14
        direct = np.linalg.norm(motion(g-delta,M)-motion(g,M),axis=1)
        np.testing.assert_allclose(np.linalg.norm(diff.reshape(len(delta),-1),axis=1),
                                   direct,atol=2.e-14,rtol=1.e-10)
        if case == 'grazing':
            assert np.max(np.abs(diff[..., :-1])) < 2.e-14
        query = np.abs(moved.targets()[:,-1,-1]-ref.targets()[:,-1,-1])
        assert (query > 0).all()
        for i,d in enumerate(delta):
            kl = .5*(direct[i]/SIGMA)**2
            # One reading vector. Counts computed analytically, no repeated runs.
            rows.append(dict(case=case,depth_N=d,history_distance_N=direct[i],
                terminal_query_distance_N=query[i],kl_one=kl,
                history_log_slope=np.log2(direct[i-1]/direct[i]) if i and direct[i]>0 else '',
                relative_repeats= (direct[i-1]/direct[i])**2 if i and direct[i]>0 else '',
                sign_error_one=ndtr(-.5*direct[i]/SIGMA)))
        if case == 'grazing':
            assert np.isclose(direct[-1]/delta[-1]**2, K/(2*(M-h)),rtol=.001)
            assert np.isclose(rows[-1]['relative_repeats'],16.,rtol=.002)
        elif case == 'regular':
            assert np.isclose(rows[-1]['relative_repeats'],4.,rtol=.002)
        else:
            assert np.max(direct)==0.
    return rows


if __name__ == '__main__':
    a = ArgumentParser()
    a.add_argument('--out',type=Path,default=RESULTS)
    cfg = a.parse_args()
    write(cfg.out,dict(shim=shim(),grazing=grazing()))
