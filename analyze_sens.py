"""Paired significance tests for the sensitivity studies (30 seeds per setting).
For each experiment setting: GridPG vs PSO-C, GridPG vs EEUC, GridPG-NJ vs EEUC on FND and HND.
Two-sided paired Wilcoxon signed-rank tests, Holm-corrected within each experiment family (density / der / bs).
Output: results/sens_stats.json and results/sens_stats.md"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
S = pd.read_csv(os.path.join(HERE, 'results', 'summary.csv'))
PAIRS = [('GridPG', 'PSO-C'), ('GridPG', 'EEUC'), ('GridPG-NJ', 'EEUC')]
METRICS = ['FND', 'HND']


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


out, lines = {}, ['| Experiment | Setting | Comparison | Metric | Mean A | Mean B | Diff (%) | Seeds | Holm p | Sig. |',
                  '|---|---|---|---|---|---|---|---|---|---|']
for exp in ('density', 'der', 'bs_center'):
    d = S[S.experiment == exp]
    rows = []
    for val in sorted(d['value'].astype(str).unique(), key=lambda v: (len(v), v)):
        dv = d[d['value'].astype(str) == val]
        for a, b in PAIRS:
            for m in METRICS:
                xa = dv[dv.proto == a].sort_values('seed')
                xb = dv[dv.proto == b].sort_values('seed')
                common = sorted(set(xa.seed) & set(xb.seed))
                va = xa.set_index('seed').loc[common, m].values.astype(float)
                vb = xb.set_index('seed').loc[common, m].values.astype(float)
                diff = va - vb
                p = 1.0 if np.all(diff == 0) else float(stats.wilcoxon(va, vb).pvalue)
                rows.append(dict(exp=exp, setting=val, a=a, b=b, metric=m, mean_a=float(va.mean()),
                                 mean_b=float(vb.mean()), diff_pct=float(100 * (va.mean() / vb.mean() - 1)),
                                 n=len(common), p=p))
    adj = holm(np.array([r['p'] for r in rows]))
    for r, q in zip(rows, adj):
        r['p_holm'] = float(q)
        r['sig'] = bool(q < 0.05)
        lines.append(f"| {exp} | {r['setting']} | {r['a']} vs {r['b']} | {r['metric']} | {r['mean_a']:.1f} | "
                     f"{r['mean_b']:.1f} | {r['diff_pct']:+.1f} | {r['n']} | {r['p_holm']:.1e} | "
                     f"{'yes' if r['sig'] else 'no'} |")
    out[exp] = rows
json.dump(out, open(os.path.join(HERE, 'results', 'sens_stats.json'), 'w'), indent=1)
open(os.path.join(HERE, 'results', 'sens_stats.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
