"""Exact sign-flip inference over paired initializations. Only t=.85 at 1200 is primary."""
import numpy as np
import pandas as pd
from finite import ROOT, write_csv


def summarize():
    table = pd.read_csv(ROOT/'results/order.csv')
    rows = []
    for (steps, t), g in table.groupby(['steps', 't']):
        pair = g.pivot(index='seed', columns='order', values='regret')
        assert len(pair) == 32 and not pair.isna().any().any()
        diff = (pair['t10']-pair['t01']).to_numpy()
        # Every regret is a multiple of 1/256 because there are 64 records
        # and a tie incurs half the conditional cost of 1/2.
        m = np.rint(256*diff).astype(int)
        assert np.allclose(m/256, diff)
        counts = np.array([1], dtype=np.int64)
        for a in abs(m):
            counts = np.pad(counts, (2*a, 0))+np.pad(counts, (0, 2*a))
        grid = np.arange(len(counts))-sum(abs(m))
        assert counts.sum() == 2**len(m)
        p = counts[abs(grid) >= abs(m.sum())].sum()/counts.sum()
        boot = np.random.default_rng(9817).choice(diff, (20000, len(m))).mean(1)
        lo, hi = np.quantile(boot, [.025, .975])
        rows.append(dict(steps=int(steps), t=float(t), t01=pair.t01.mean(), t10=pair.t10.mean(),
                         mean=diff.mean(), lo=lo, hi=hi, p=p, lower01=int(sum(m>0)),
                         tied=int(sum(m==0)), lower10=int(sum(m<0))))
    print(pd.DataFrame(rows).to_string(index=False))
    write_csv('order_summary.csv', rows)


if __name__ == '__main__':
    summarize()
