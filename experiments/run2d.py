# 1D vs 2D with the user's notebook functions. Same lab schedule, DDIM on all 100 steps, theta = 0.9,
# 500 samples, seed 0, nested training sets. 2D points: each coordinate drawn independently from the
# 1D lab mixture (x-coordinate from the 1D pool itself, y-coordinate from a second pool).
import json, numpy as np
# the functions below are taken verbatim from the notebook (cells: schedules, perfect_denoiser, ddim_step,
# sample, collapse_step, sample_lab_mixture); run this file next to user_functions.py extracted from it
exec(open('user_functions.py').read())
THETA, n, SEED = 0.9, 500, 0
NS = [20, 100, 1000]
X1 = sample_lab_mixture(max(NS), seed=1)                                   # same pool as notebook Part 6
X2 = np.concatenate([X1, sample_lab_mixture(max(NS), seed=2)], axis=1)     # (1000, 2)
rows, export = [], {}
for N in NS:
    for name, X in [('1D', X1[:N]), ('2D', X2[:N])]:
        zf, W, A, _ = sample(X, AB_LAB, T_LAB, n, SEED)
        tc = collapse_step(W, A, T_LAB, THETA)
        rows.append((N, name, 100 * (tc >= 0).mean(), np.median(W[-1])))
        if name == '2D':
            export[N] = {'train': np.round(X, 4).tolist(), 'samples': np.round(zf, 4).tolist(),
                         'collapsed': round(100 * (tc >= 0).mean(), 1), 'wlast': round(float(np.median(W[-1])), 3)}
        else:
            export.setdefault('oneD', {})[N] = {'collapsed': round(100 * (tc >= 0).mean(), 1), 'wlast': round(float(np.median(W[-1])), 3)}
print(f"{'N':>6} | {'dim':>3} | collapse rate | median max weight at last noisy step")
for N, d, c, w in rows: print(f"{N:>6} | {d:>3} | {c:12.1f}% | {w:.3f}")
json.dump(export, open('result2d.json', 'w'))   # -> js/data2d.js
