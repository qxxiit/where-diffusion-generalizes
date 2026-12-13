"""Brute-force numpy reference (no windowing) for the JS sampler. Replays the same noise."""
import json
import numpy as np

d = json.load(open('js_run.json'))
xs, zT = np.array(d['xs']), np.array(d['zT'])
M, T = d['M'], d['T']
xi = np.array(d['xi']).reshape(T, M)          # xi[(t-1)] used at step t
beta = 0.01511
ab = (1 - beta) ** np.arange(T + 1)
mu = np.array([1.5, -0.216, 0.45, -1.875]); sd = np.array([0.3, 0.15, 0.525, 0.075]); w = np.array([0.2, 0.3, 0.35, 0.15])


def emp(z, a):
    logits = -(z[:, None] - np.sqrt(a) * xs[None, :]) ** 2 / (2 * (1 - a))
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    return p @ xs, p.max(1), p.argmax(1)


def true(z, a):
    vk = a * sd ** 2 + (1 - a)
    dk = z[:, None] - np.sqrt(a) * mu[None, :]
    lg = np.log(w) - 0.5 * np.log(vk) - dk ** 2 / (2 * vk)
    r = np.exp(lg - lg.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    Ek = mu + (np.sqrt(a) * sd ** 2 / vk) * dk
    return (r * Ek).sum(1), None, None


def run(den, mode):
    z = zT.copy(); Zs = {T: z.copy()}; W = {}; A = {}
    for t in range(T, 0, -1):
        x0, wm, am = den(z, ab[t])
        eps = (z - np.sqrt(ab[t]) * x0) / np.sqrt(1 - ab[t])
        W[t], A[t] = wm, am
        if mode == 'ddim':
            z = np.sqrt(ab[t - 1]) * x0 + np.sqrt(1 - ab[t - 1]) * eps
        else:
            z = (z - beta / np.sqrt(1 - ab[t]) * eps) / np.sqrt(1 - beta)
            if t > 1:
                z = z + np.sqrt(beta) * xi[t - 1]
        Zs[t - 1] = z.copy()
    return Zs, W, A


def collapse(W, A, m, th):
    if W[1][m] < th: return None
    tc = 1
    for t in range(2, T + 1):
        if W[t][m] >= th and A[t][m] == A[1][m]: tc = t
        else: break
    return tc


sx = np.sort(xs)
for mode in ['ddpm', 'ddim']:
    Zs, W, A = run(emp, mode)
    js = d['out'][mode]
    print(mode, 'max|z0 diff| =', np.abs(Zs[0] - js['z0']).max(), ' max|z50 diff| =', np.abs(Zs[50] - js['z50']).max(),
          ' max|W1 diff| =', np.abs(W[1] - js['W1']).max())
    tcs = [collapse(W, A, m, 0.9) for m in range(M)]
    print('   collapse steps identical:', tcs == js['tc'], '| collapsed', sum(t is not None for t in tcs), '/', M,
          '| median tc', np.median([t for t in tcs if t is not None]))
    print('   final dist to nearest training point (median):', np.median(np.abs(Zs[0][:, None] - sx[None, :]).min(1)))
Zt, _, _ = run(true, 'ddpm')
print('true ddpm max|z0 diff| =', np.abs(Zt[0] - d['out']['true_ddpm_z0']).max())
