/*
 * diffusion-core.js
 * Pure math for the 1D demos. No DOM. Runs in the browser and in Node (for testing).
 *
 * Setup is identical to UDL Notebook 18.3 / 18.4 (Lab 6):
 *   data      : mixture of four Gaussians (same mu, sigma, weights as the notebook)
 *   schedule  : T = 100, constant beta = 0.01511, alpha_bar_t = (1 - beta)^t
 *   DDPM step : z_{t-1} = (z_t - beta / sqrt(1 - alpha_bar_t) * eps_hat) / sqrt(1 - beta) + sigma_t * xi,
 *               sigma_t = sqrt(beta), no noise on the last step            (Algorithm 18.2)
 *   DDIM step : z_{t-1} = sqrt(alpha_bar_{t-1}) * x0_hat + sqrt(1 - alpha_bar_{t-1}) * eps_hat   (sigma = 0)
 *
 * The denoiser is NOT the notebook's lookup table. It is the exact minimiser of the
 * noise-prediction loss for a given training set (lecture slide 19 / 51):
 *   x0_hat(z_t) = sum_i w_i x_i,   w_i = softmax_i( -(z_t - sqrt(ab) x_i)^2 / (2 (1 - ab)) )
 *   eps_hat     = (z_t - sqrt(ab) x0_hat) / sqrt(1 - ab)
 * "N = Infinity" uses the exact posterior mean of the true mixture instead.
 */
(function (root) {
  'use strict';

  const LAB = {
    mu: [1.5, -0.216, 0.45, -1.875],
    sd: [0.3, 0.15, 0.525, 0.075],
    w: [0.2, 0.3, 0.35, 0.15],
    T: 100,
    beta: 0.01511,
  };

  // ---------- schedule ----------
  function alphaBar(T, beta) {
    const ab = new Float64Array(T + 1);
    for (let t = 0; t <= T; t++) ab[t] = Math.pow(1 - beta, t);
    return ab;
  }

  // ---------- seeded randomness ----------
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rng) {
    let spare = null;
    return function () {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let u = 0;
      while (u === 0) u = rng();
      const v = rng();
      const r = Math.sqrt(-2 * Math.log(u));
      spare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    };
  }
  function normals(n, seed) {
    const g = gaussian(mulberry32(seed));
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = g();
    return out;
  }

  // ---------- data ----------
  function mixturePdf(x) {
    let p = 0;
    for (let k = 0; k < 4; k++) {
      const d = (x - LAB.mu[k]) / LAB.sd[k];
      p += LAB.w[k] * Math.exp(-0.5 * d * d) / (Math.sqrt(2 * Math.PI) * LAB.sd[k]);
    }
    return p;
  }
  // Draw n points from the mixture. A fixed seed gives a fixed stream, so the
  // training set of size N is always the first N points of the same pool (nested sets).
  function sampleMixture(n, seed) {
    const u = mulberry32(seed);
    const g = gaussian(mulberry32((seed ^ 0x9E3779B9) >>> 0));
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const r = u();
      let k = 0, c = LAB.w[0];
      while (r > c && k < 3) { k++; c += LAB.w[k]; }
      out[i] = LAB.mu[k] + LAB.sd[k] * g();
    }
    return out;
  }

  // ---------- binary search helpers ----------
  function lowerBound(xs, v) { // first index with xs[i] >= v
    let lo = 0, hi = xs.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (xs[m] < v) lo = m + 1; else hi = m; }
    return lo;
  }
  function upperBound(xs, v) { // first index with xs[i] > v
    let lo = 0, hi = xs.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (xs[m] <= v) lo = m + 1; else hi = m; }
    return lo;
  }

  // ---------- the perfectly trained denoiser for a finite training set ----------
  // Works in x-space: c = z / sqrt(ab) is where z "points to", h = sqrt(1-ab)/sqrt(ab) is the blur width.
  // Only points within sqrt(d0^2 + 80 h^2) of c are summed: everything else has relative weight < e^-40.
  // Speed-up (display only): when the blur width h is large (h >= 0.25) and N is large, nearby
  // training points are grouped into bins of width <= h/32 and each bin is treated as one point at
  // its mean, weighted by its count. Checked against the exact sum in ref/errcheck.js. Exact sums are used otherwise.
  const BIN_WIDTHS = [1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16];
  class EmpiricalDenoiser {
    constructor(points, opts) {
      this.xs = Float64Array.from(points).sort();
      this.N = this.xs.length;
      this.exactOnly = !!(opts && opts.exactOnly);
      this.levels = BIN_WIDTHS.map((bw) => {
        const c = [], n = [], sx = [], first = [];
        let cur = null;
        for (let i = 0; i < this.N; i++) {
          const b = Math.floor(this.xs[i] / bw);
          if (b !== cur) { cur = b; c.push(0); n.push(0); sx.push(0); first.push(i); }
          n[n.length - 1]++; sx[sx.length - 1] += this.xs[i];
        }
        for (let k = 0; k < c.length; k++) c[k] = sx[k] / n[k]; // representative point = bin mean
        return { bw, c: Float64Array.from(c), n: Float64Array.from(n), sx: Float64Array.from(sx), first: Int32Array.from(first) };
      });
    }
    _level(h) { // coarsest bin width <= h/32
      let L = null;
      for (const lv of this.levels) if (lv.bw <= h / 32) L = lv;
      return L;
    }
    // returns x0_hat, the largest posterior weight on a single training point, and that point's index
    denoise(z, ab) {
      const xs = this.xs, N = this.N;
      const s = Math.sqrt(ab), c = z / s, h = Math.sqrt(1 - ab) / s;
      if (!this.exactOnly && h >= 0.25 && N > 64) {
        const L = this._level(h);
        if (L && L.c.length < N) {
          const inv = 1 / (2 * h * h);
          let lmax = -Infinity, bmax = 0;
          for (let b = 0; b < L.c.length; b++) { const d = L.c[b] - c, l = -d * d * inv; if (l > lmax) { lmax = l; bmax = b; } }
          let S = 0, SX = 0;
          for (let b = 0; b < L.c.length; b++) { const d = L.c[b] - c, e = Math.exp(-d * d * inv - lmax); S += e * L.n[b]; SX += e * L.sx[b]; }
          return { x0: SX / S, wmax: 1 / S, arg: L.n[bmax] === 1 ? L.first[bmax] : -1 };
        }
      }
      const j = lowerBound(xs, c);
      let d0 = Infinity;
      if (j < N) d0 = Math.abs(xs[j] - c);
      if (j > 0) d0 = Math.min(d0, Math.abs(xs[j - 1] - c));
      const r = Math.sqrt(d0 * d0 + 80 * h * h);
      const a = lowerBound(xs, c - r), b = upperBound(xs, c + r);
      const inv = 1 / (2 * h * h), base = d0 * d0 * inv;
      let S = 0, SX = 0, wmax = 0, arg = -1;
      for (let i = a; i < b; i++) {
        const d = xs[i] - c;
        const w = Math.exp(base - d * d * inv);
        S += w; SX += w * xs[i];
        if (w > wmax) { wmax = w; arg = i; }
      }
      return { x0: SX / S, wmax: wmax / S, arg: arg };
    }
    // density of z_t implied by this training set: (1/N) sum_i Normal(z; sqrt(ab) x_i, 1 - ab)
    density(z, ab) {
      const xs = this.xs, s = Math.sqrt(ab), v = 1 - ab;
      const c = z / s, h = Math.sqrt(v) / s, r = 9 * h;
      const L = (!this.exactOnly && this.N > 64) ? this._level(h) : null;
      if (L && L.c.length < this.N) {
        let p = 0;
        const a = lowerBound(L.c, c - r), b = upperBound(L.c, c + r);
        for (let i = a; i < b; i++) { const d = z - s * L.c[i]; p += L.n[i] * Math.exp(-d * d / (2 * v)); }
        return p / (this.N * Math.sqrt(2 * Math.PI * v));
      }
      const a = lowerBound(xs, c - r), b = upperBound(xs, c + r);
      let p = 0;
      for (let i = a; i < b; i++) { const d = z - s * xs[i]; p += Math.exp(-d * d / (2 * v)); }
      return p / (this.N * Math.sqrt(2 * Math.PI * v));
    }
  }

  // ---------- the true distribution (N = Infinity): exact posterior mean of the mixture ----------
  class TrueDenoiser {
    constructor() { this.N = Infinity; }
    denoise(z, ab) {
      const s = Math.sqrt(ab), v = 1 - ab;
      let S = 0, SX = 0;
      const logs = [], means = [];
      let lmax = -Infinity;
      for (let k = 0; k < 4; k++) {
        const vk = ab * LAB.sd[k] * LAB.sd[k] + v;
        const d = z - s * LAB.mu[k];
        const l = Math.log(LAB.w[k]) - 0.5 * Math.log(vk) - d * d / (2 * vk);
        logs.push(l); if (l > lmax) lmax = l;
        means.push(LAB.mu[k] + (s * LAB.sd[k] * LAB.sd[k] / vk) * d);
      }
      for (let k = 0; k < 4; k++) { const r = Math.exp(logs[k] - lmax); S += r; SX += r * means[k]; }
      return { x0: SX / S, wmax: NaN, arg: -1 };
    }
    density(z, ab) {
      const s = Math.sqrt(ab), v = 1 - ab;
      let p = 0;
      for (let k = 0; k < 4; k++) {
        const vk = ab * LAB.sd[k] * LAB.sd[k] + v, d = z - s * LAB.mu[k];
        p += LAB.w[k] * Math.exp(-d * d / (2 * vk)) / Math.sqrt(2 * Math.PI * vk);
      }
      return p;
    }
  }

  // ---------- sampler ----------
  // zT: Float64Array(M) starting noise. xi: Float64Array(M*T) per-step noise (DDPM only), so the
  // same random numbers are reused when N changes ("common random numbers").
  // Returns z[t*M + m] for t = 0..T, plus wmax / arg of the posterior at each (t, m), t = 1..T.
  function sample(model, zT, opts) {
    const T = opts.T || LAB.T, beta = opts.beta || LAB.beta;
    const ab = opts.ab || alphaBar(T, beta);
    const M = zT.length, mode = opts.mode || 'ddpm', xi = opts.xi;
    const Z = new Float64Array((T + 1) * M);
    const W = new Float32Array((T + 1) * M);
    const A = new Int32Array((T + 1) * M);
    for (let m = 0; m < M; m++) Z[T * M + m] = zT[m];
    const sb = Math.sqrt(beta), s1b = Math.sqrt(1 - beta);
    for (let t = T; t >= 1; t--) {
      const abt = ab[t], s = Math.sqrt(abt), sv = Math.sqrt(1 - abt);
      const abp = ab[t - 1], sp = Math.sqrt(abp), svp = Math.sqrt(1 - abp);
      for (let m = 0; m < M; m++) {
        const z = Z[t * M + m];
        const r = model.denoise(z, abt);
        const eps = (z - s * r.x0) / sv;
        let zn;
        if (mode === 'ddim') {
          zn = sp * r.x0 + svp * eps;
        } else {
          zn = (z - (beta / sv) * eps) / s1b;
          if (t > 1) zn += sb * xi[(t - 1) * M + m];
        }
        Z[(t - 1) * M + m] = zn;
        W[t * M + m] = r.wmax;
        A[t * M + m] = r.arg;
      }
    }
    return { Z, W, A, M, T };
  }

  // Collapse step of trajectory m: the largest t such that, for every step from t down to 1,
  // one and the same training point holds posterior weight >= theta. null = never collapses.
  function collapseStep(res, m, theta) {
    const { W, A, M, T } = res;
    if (!(W[M + m] >= theta)) return null;
    const id = A[M + m];
    let tc = 1;
    for (let t = 2; t <= T; t++) {
      if (W[t * M + m] >= theta && A[t * M + m] === id) tc = t; else break;
    }
    return tc;
  }

  // Split step of two trajectories started from the same noise: the largest t such that, from t
  // all the way down to 0, the two paths stay more than delta apart. null = they end within delta.
  function splitStep(resA, resB, m, delta) {
    const T = resA.T, M = resA.M;
    if (!(Math.abs(resA.Z[m] - resB.Z[m]) > delta)) return null;
    let ts = 0;
    for (let t = 1; t <= T; t++) {
      if (Math.abs(resA.Z[t * M + m] - resB.Z[t * M + m]) > delta) ts = t; else break;
    }
    return ts;
  }

  function median(arr) {
    if (!arr.length) return null;
    const s = Array.from(arr).sort((a, b) => a - b), k = s.length >> 1;
    return s.length % 2 ? s[k] : 0.5 * (s[k - 1] + s[k]);
  }

  const api = {
    LAB, alphaBar, mulberry32, gaussian, normals, mixturePdf, sampleMixture,
    EmpiricalDenoiser, TrueDenoiser, sample, collapseStep, splitStep, median,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DiffusionCore = api;
})(typeof window !== 'undefined' ? window : this);
