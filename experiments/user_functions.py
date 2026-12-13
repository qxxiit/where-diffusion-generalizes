import matplotlib; matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import time
np.set_printoptions(precision=4, suppress=True)

def alpha_bar_linear(T=1000, b0=1e-4, b1=0.02):
    return np.concatenate([[1.0], np.cumprod(1 - np.linspace(b0, b1, T))])   # index 0..T

def alpha_bar_lab(T=100, beta=0.01511):
    return (1 - beta) ** np.arange(T + 1)

def step_sequence(T, S):
    # S DDIM steps: t_seq[0] = T > ... > t_seq[-1] = 0
    return np.unique(np.linspace(0, T, S + 1).round().astype(int))[::-1]

AB_IMG, T_IMG = alpha_bar_linear(), step_sequence(1000, 50)
AB_LAB, T_LAB = alpha_bar_lab(), step_sequence(100, 100)
for name, ab, ts in [('image', AB_IMG, T_IMG), ('lab', AB_LAB, T_LAB)]:
    snr = lambda t: ab[t] / (1 - ab[t])
    print(f'{name:5s} schedule: {len(ts) - 1} steps | t=T: sigma {np.sqrt(1 - ab[ts[0]]):.3f}, SNR {snr(ts[0]):.1e} '
          f'| last noisy step t={ts[-2]}: sigma {np.sqrt(1 - ab[ts[-2]]):.3f}, SNR {snr(ts[-2]):.1f}')

def perfect_denoiser(z, ab, X, Xsq):
    # z: (B, D) noisy samples at a step with alpha_bar = ab;  X: (N, D) training set;  Xsq: (N,) squared norms
    # ---- TODO start ----
    # TODO -- replace these lines with the posterior mean, its largest weight and that weight's index
    logits = (np.sqrt(ab) * (z @ X.T) - 0.5 * ab * Xsq[None, :]) / (1 - ab) # (B, N)
    logits -= logits.max(axis=1, keepdims=True) # avoid overflow
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    x0_hat = w @ X
    arg = w.argmax(axis=1)
    wmax = w[np.arange(len(z)), arg]
    # ---- TODO end ----
    return x0_hat, wmax, arg

def ddim_step(z, x0_hat, ab_t, ab_next):
    # ---- TODO start ----
    # TODO -- replace this line
    eps_hat = (z - np.sqrt(ab_t) * x0_hat) / np.sqrt(1 - ab_t)
    z_next = np.sqrt(ab_next) * x0_hat + np.sqrt(1 - ab_next) * eps_hat
    # ---- TODO end ----
    return z_next

def sample(X, ab, t_seq, n, seed, n_snap=0):
    # DDIM with the perfectly trained denoiser for training set X.
    # The same seed gives the same starting noise whatever X is, so runs with different N are comparable.
    # Returns: final samples (n, D); W, A = largest weight and its index at every noisy step, shape (K, n)
    # (row k is step t_seq[k]); snaps = x0_hat of the first n_snap samples at every noisy step.
    D = X.shape[1]
    Xsq = (X**2).sum(1)
    z = np.random.default_rng(seed).standard_normal((n, D))
    K = len(t_seq) - 1
    W, A, snaps = np.zeros((K, n)), np.zeros((K, n), dtype=int), np.zeros((K, n_snap, D))
    for k in range(K):
        x0_hat, W[k], A[k] = perfect_denoiser(z, ab[t_seq[k]], X, Xsq)
        snaps[k] = x0_hat[:n_snap]
        z = ddim_step(z, x0_hat, ab[t_seq[k]], ab[t_seq[k + 1]])
    return z, W, A, snaps



def collapse_step(W, A, t_seq, theta):
    # ---- TODO start ----
    # TODO -- replace this line
    ok = (W >= theta) & (A == A[-1])
    run = np.cumprod(ok[::-1], axis=0).sum(axis=0)
    K = W.shape[0]
    tc = np.where(run > 0, np.asarray(t_seq)[K - run], -1).astype(int)
    return tc

def sample_lab_mixture(n, seed):
    rng = np.random.default_rng(seed)
    mu, sd = np.array([1.5, -0.216, 0.45, -1.875]), np.array([0.3, 0.15, 0.525, 0.075])
    k = rng.choice(4, size=n, p=[0.2, 0.3, 0.35, 0.15])
    return (mu[k] + sd[k] * rng.standard_normal(n))[:, None]

