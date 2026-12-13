/*
 * demos.js — the two interactive figures. Depends on diffusion-core.js (window.DiffusionCore).
 *   <div data-demo="trajectory"></div>   Figure 1: trajectories + N slider, collapse step
 *   <div data-demo="disjoint"></div>     Figure 2: two models on disjoint training sets, same noise
 */
(function () {
  'use strict';
  const C = window.DiffusionCore;
  const T = C.LAB.T, BETA = C.LAB.beta, AB = C.alphaBar(T, BETA);
  const N_STEPS = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 500, 1000, 2000, Infinity];
  const POOL = 2000;            // training sets are the first N points of a fixed pool (nested)
  const ZMIN = -3, ZMAX = 3;

  // ---------- small helpers ----------
  const $ = (tag, attrs, html) => {
    const el = document.createElement(tag);
    if (attrs) for (const k in attrs) el.setAttribute(k, attrs[k]);
    if (html !== undefined) el.innerHTML = html;
    return el;
  };
  const fmtN = (N) => (N === Infinity ? '∞' : String(N));
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? '—' : (Math.abs(v) < 1e-12 ? 0 : v).toFixed(d).replace('-', '−'));
  function cssVar(el, name) { return getComputedStyle(el).getPropertyValue(name).trim(); }
  function hexToRgb(h) {
    h = h.replace('#', '');
    if (h.length === 3) h = h.split('').map((c) => c + c).join('');
    const n = parseInt(h, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function rgba(hex, a) { const [r, g, b] = hexToRgb(hex); return `rgba(${r},${g},${b},${a})`; }
  function setupCanvas(cv, w, h) {
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    cv.style.width = w + 'px'; cv.style.height = h + 'px';
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }
  function theme(el) {
    const v = (n) => cssVar(el, n);
    return {
      surface: v('--surface-1'), text: v('--text-primary'), text2: v('--text-secondary'),
      grid: v('--grid'), axis: v('--axis'), s1: v('--series-1'), s2: v('--series-2'), ink: v('--ink-on-plot'),
      ramp: [0, 1, 2, 3, 4, 5, 6].map((i) => hexToRgb(v('--ramp-' + i))),
    };
  }
  function rampColor(ramp, x) { // x in [0,1]
    x = Math.max(0, Math.min(1, x)) * (ramp.length - 1);
    const i = Math.min(ramp.length - 2, Math.floor(x)), f = x - i;
    return [0, 1, 2].map((k) => Math.round(ramp[i][k] + f * (ramp[i + 1][k] - ramp[i][k])));
  }
  function slider(label, nIdx) {
    const wrap = $('label');
    wrap.append(label + ' ');
    const input = $('input', { type: 'range', min: 0, max: N_STEPS.length - 1, step: 1, value: nIdx, 'aria-label': 'training set size N' });
    const val = $('span', { class: 'nval' });
    wrap.append(input, val);
    return { wrap, input, val };
  }
  function segmented(options, value) {
    const seg = $('span', { class: 'seg', role: 'group' });
    const buttons = options.map(([v, label]) => {
      const b = $('button', { type: 'button', 'aria-pressed': String(v === value) }, label);
      b.dataset.v = v; seg.append(b); return b;
    });
    return { seg, buttons };
  }
  function drawXAxis(ctx, th, x0, x1, y, xs) {
    ctx.strokeStyle = th.axis; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x0, y + 0.5); ctx.lineTo(x1, y + 0.5); ctx.stroke();
    ctx.fillStyle = th.text2; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let v = ZMIN; v <= ZMAX; v++) { const x = xs(v); ctx.fillText(String(v).replace('-', '−'), x, y + 5); }
  }
  function placeTip(tip, wrap, px, py) {
    tip.style.display = 'block';
    const W = wrap.clientWidth, tw = tip.offsetWidth, thh = tip.offsetHeight;
    let left = px + 14, top = py - thh - 10;
    if (left + tw > W) left = px - tw - 14;
    if (top < 0) top = py + 14;
    tip.style.left = Math.max(0, left) + 'px'; tip.style.top = top + 'px';
  }
  function debounceFrame(fn) {
    let pending = false;
    return function () { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; fn(); }); };
  }
  function makeModel(pool, N) {
    return N === Infinity ? new C.TrueDenoiser() : new C.EmpiricalDenoiser(pool.subarray(0, N));
  }

  // =====================================================================
  // Figure 1 — trajectories, training points, collapse step
  // =====================================================================
  class TrajectoryDemo {
    constructor(root) {
      this.root = root;
      this.M = 600;          // samples used for histogram + readouts
      this.MSHOW = 24;       // trajectories drawn
      this.state = { nIdx: Number(root.dataset.n || 3), mode: 'ddim', theta: 0.9, dataSeed: 1, noiseSeed: 5, tView: T };
      this.hover = null;
      this.build();
      this.newPool(); this.newNoise();
      this.recompute();
      new ResizeObserver(debounceFrame(() => this.draw())).observe(this.root);
      if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.draw());
    }
    build() {
      const r = this.root;
      const controls = $('div', { class: 'controls' });
      this.sl = slider('Training set', this.state.nIdx);
      const samp = segmented([['ddpm', 'DDPM (σ<sub>t</sub>=√β)'], ['ddim', 'DDIM (σ<sub>t</sub>=0)']], this.state.mode);
      const thLab = $('label', null, 'Collapse threshold θ');
      this.thSel = $('select', { 'aria-label': 'collapse threshold' });
      for (const v of [0.75, 0.9, 0.99]) { const o = $('option', { value: v }, String(v)); if (v === this.state.theta) o.selected = true; this.thSel.append(o); }
      thLab.append(this.thSel);
      const zoom = segmented([[String(T), 'All 100 steps'], ['20', 'Zoom: t ≤ 20']], String(this.state.tView));
      const bData = $('button', { type: 'button', class: 'btn' }, 'New training set');
      const bNoise = $('button', { type: 'button', class: 'btn' }, 'New noise');
      controls.append(this.sl.wrap, samp.seg, zoom.seg, thLab, bData, bNoise);

      this.legend = $('div', { class: 'legend' });
      const wrap = $('div', { class: 'plotwrap' });
      this.cv = $('canvas', { role: 'img', 'aria-label': 'Sampling trajectories from noise (bottom, t = 100) to data (top, t = 0) over the density of z_t' });
      this.tip = $('div', { class: 'tooltip' });
      wrap.append(this.cv, this.tip);
      this.readouts = $('div', { class: 'readouts', 'aria-live': 'polite' });
      r.append(controls, this.legend, wrap, this.readouts);
      this.wrap = wrap;

      const recompute = debounceFrame(() => this.recompute());
      this.sl.input.addEventListener('input', () => { this.state.nIdx = +this.sl.input.value; recompute(); });
      samp.buttons.forEach((b) => b.addEventListener('click', () => {
        samp.buttons.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
        this.state.mode = b.dataset.v; this.recompute();
      }));
      zoom.buttons.forEach((b) => b.addEventListener('click', () => {
        zoom.buttons.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
        this.state.tView = +b.dataset.v; this.draw();
      }));
      this.thSel.addEventListener('change', () => { this.state.theta = +this.thSel.value; this.recompute(); });
      bData.addEventListener('click', () => { this.state.dataSeed++; this.newPool(); this.recompute(); });
      bNoise.addEventListener('click', () => { this.state.noiseSeed += 2; this.newNoise(); this.recompute(); });
      this.cv.addEventListener('pointermove', (e) => this.onMove(e));
      this.cv.addEventListener('pointerleave', () => { this.hover = null; this.tip.style.display = 'none'; this.draw(); });
    }
    newPool() { this.pool = C.sampleMixture(POOL, 1000 + this.state.dataSeed); }
    newNoise() { this.zT = C.normals(this.M, this.state.noiseSeed); this.xi = C.normals(this.M * T, this.state.noiseSeed + 1); }
    get N() { return N_STEPS[this.state.nIdx]; }

    recompute() {
      const N = this.N;
      this.sl.val.textContent = 'N = ' + fmtN(N);
      this.model = makeModel(this.pool, N);
      this.res = C.sample(this.model, this.zT, { mode: this.state.mode, xi: this.xi, ab: AB });
      // collapse steps
      this.tc = new Array(this.M).fill(null);
      if (N !== Infinity) for (let m = 0; m < this.M; m++) this.tc[m] = C.collapseStep(this.res, m, this.state.theta);
      // density of z_t (rows t = 1..T, NX columns)
      const NX = 240; this.NX = NX;
      const H = new Float32Array(T * NX);
      for (let t = 1; t <= T; t++) for (let j = 0; j < NX; j++) {
        const z = ZMIN + (ZMAX - ZMIN) * (j + 0.5) / NX;
        H[(t - 1) * NX + j] = this.model.density(z, AB[t]);
      }
      this.heat = H; this.heatImg = null;
      // histogram of final samples
      const BW = 0.05, NB = Math.round((ZMAX - ZMIN) / BW), hist = new Float64Array(NB);
      for (let m = 0; m < this.M; m++) { const b = Math.floor((this.res.Z[m] - ZMIN) / BW); if (b >= 0 && b < NB) hist[b]++; }
      for (let b = 0; b < NB; b++) hist[b] /= this.M * BW;
      this.hist = hist; this.BW = BW;
      this.renderLegend(); this.renderReadouts(); this.draw();
    }
    renderLegend() {
      const th = theme(this.root), finite = this.N !== Infinity;
      this.legend.innerHTML =
        `<span><i style="border-color:${th.s2}"></i>trajectories</span>` +
        `<span><i class="box" style="background:rgb(${th.ramp[4].join(',')})"></i>density of z<sub>t</sub></span>` +
        (finite ? `<span><i class="tick" style="border-color:${th.ink}"></i>training points</span>` +
          `<span><i class="dot" style="background:${th.ink}"></i>collapse step</span>` : '') +
        `<span><i class="box" style="background:${rgba(th.s2, 0.45)}"></i>final samples</span>` +
        `<span><i style="border-color:${th.text2}"></i>true Pr(x)</span>`;
    }
    renderReadouts() {
      if (this.N === Infinity) {
        this.readouts.innerHTML = '<div><b>—</b>true distribution</div>';
        return;
      }
      const tcs = this.tc.filter((v) => v !== null);
      const pct = (100 * tcs.length / this.M).toFixed(0);
      const med = C.median(tcs);
      this.readouts.innerHTML =
        `<div><b>${pct}%</b>collapse</div>` +
        `<div><b>${med === null ? '—' : 't = ' + Math.round(med)}</b>median collapse step</div>`;
    }
    layout() {
      const W = this.root.clientWidth;
      const L = { W, left: 40, right: 10, topH: 96, gap: 8, mainH: Math.max(260, Math.min(380, Math.round(W * 0.5))), bottom: 34 };
      L.top0 = 6; L.top1 = L.top0 + L.topH;
      L.main0 = L.top1 + L.gap; L.main1 = L.main0 + L.mainH;
      L.H = L.main1 + L.bottom;
      L.plotW = W - L.left - L.right;
      L.xs = (z) => L.left + (z - ZMIN) / (ZMAX - ZMIN) * L.plotW;
      L.tv = this.state.tView;
      L.ts = (t) => L.main0 + (t / L.tv) * L.mainH;
      return L;
    }
    draw() {
      if (!this.res) return;
      const th = theme(this.root), L = this.layout(); this.L = L;
      const ctx = setupCanvas(this.cv, L.W, L.H);
      ctx.clearRect(0, 0, L.W, L.H);
      const Zs = this.res.Z, M = this.M;

      // ---- heatmap ----
      const NX = this.NX, img = ctx.createImageData(NX, T), VMAX = 0.6;
      for (let t = 1; t <= T; t++) for (let j = 0; j < NX; j++) {
        const c = rampColor(th.ramp, Math.pow(this.heat[(t - 1) * NX + j] / VMAX, 0.8));
        const o = ((t - 1) * NX + j) * 4; img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
      }
      const off = document.createElement('canvas'); off.width = NX; off.height = T;
      off.getContext('2d').putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      // row r of the image is t = r + 1; show rows t = 1..tView, each centred on its step
      ctx.save(); ctx.beginPath(); ctx.rect(L.left, L.main0, L.plotW, L.mainH); ctx.clip();
      ctx.drawImage(off, 0, 0, NX, L.tv, L.left, L.ts(0.5), L.plotW, L.ts(L.tv + 0.5) - L.ts(0.5));
      ctx.restore();

      // ---- top panel: data space at t = 0 ----
      const YMAX = 1.2, ys = (p) => L.top1 - Math.min(p, YMAX) / YMAX * (L.topH - 8);
      ctx.strokeStyle = th.grid; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(L.left, L.top1 + 0.5); ctx.lineTo(L.left + L.plotW, L.top1 + 0.5); ctx.stroke();
      ctx.fillStyle = rgba(th.s2, 0.45);
      for (let b = 0; b < this.hist.length; b++) {
        if (!this.hist[b]) continue;
        const x0 = L.xs(ZMIN + b * this.BW), x1 = L.xs(ZMIN + (b + 1) * this.BW), y = ys(this.hist[b]);
        ctx.fillRect(x0 + 0.5, y, Math.max(1, x1 - x0 - 1), L.top1 - y);
        if (this.hist[b] > YMAX) { ctx.fillStyle = th.s2; ctx.fillRect(x0 + 0.5, y, Math.max(1, x1 - x0 - 1), 2); ctx.fillStyle = rgba(th.s2, 0.45); }
      }
      ctx.strokeStyle = th.text2; ctx.lineWidth = 1.5; ctx.beginPath();
      for (let i = 0; i <= 300; i++) { const z = ZMIN + (ZMAX - ZMIN) * i / 300, x = L.xs(z), y = ys(C.mixturePdf(z)); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke();
      if (this.N !== Infinity) { // training points: rug on the t = 0 line
        ctx.strokeStyle = th.ink; ctx.lineWidth = 1.2; ctx.globalAlpha = this.N > 200 ? 0.35 : 0.9;
        ctx.beginPath();
        for (const x of this.model.xs) { if (x < ZMIN || x > ZMAX) continue; const px = Math.round(L.xs(x)) + 0.5; ctx.moveTo(px, L.top1 - 9); ctx.lineTo(px, L.top1); }
        ctx.stroke(); ctx.globalAlpha = 1;
      }
      ctx.fillStyle = th.text2; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      ctx.fillText('data space (t = 0): samples vs training points', L.left + 4, L.top0);

      // ---- trajectories (clipped to the visible steps) ----
      ctx.save(); ctx.beginPath(); ctx.rect(L.left - 6, L.main0 - 6, L.plotW + 12, L.mainH + 6); ctx.clip();
      const tTop = Math.min(T, L.tv + 1);
      const hl = this.hover && this.hover.m;
      for (let m = 0; m < this.MSHOW; m++) {
        if (m === hl) continue;
        ctx.strokeStyle = rgba(th.s2, hl !== null && hl !== undefined ? 0.35 : 0.9); ctx.lineWidth = 1.4;
        ctx.beginPath();
        for (let t = tTop; t >= 0; t--) { const x = L.xs(Zs[t * M + m]), y = L.ts(t); t === tTop ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
        ctx.stroke();
      }
      if (hl !== null && hl !== undefined) {
        ctx.strokeStyle = th.surface; ctx.lineWidth = 4.5; ctx.beginPath();
        for (let t = tTop; t >= 0; t--) { const x = L.xs(Zs[t * M + hl]), y = L.ts(t); t === tTop ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
        ctx.stroke();
        ctx.strokeStyle = th.s2; ctx.lineWidth = 2.5; ctx.stroke();
      }
      // collapse markers
      for (let m = 0; m < this.MSHOW; m++) {
        const tc = this.tc[m]; if (tc === null || tc > L.tv) continue;
        const x = L.xs(Zs[tc * M + m]), y = L.ts(tc);
        ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI);
        ctx.fillStyle = th.ink; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = th.surface; ctx.stroke();
      }
      // median collapse step
      ctx.restore();
      const tcs = this.tc.filter((v) => v !== null), med = C.median(tcs);
      if (med !== null && this.N !== Infinity && med <= L.tv) {
        const y = Math.round(L.ts(med)) + 0.5;
        ctx.setLineDash([5, 4]); ctx.strokeStyle = th.ink; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(L.left, y); ctx.lineTo(L.left + L.plotW, y); ctx.stroke(); ctx.setLineDash([]);
        const label = `median collapse step t = ${Math.round(med)}`;
        ctx.font = '600 11px system-ui, sans-serif'; const tw = ctx.measureText(label).width;
        const lx = L.left + L.plotW - tw - 10, ly = y + 4;
        ctx.fillStyle = rgba(th.surface.startsWith('#') ? th.surface : '#ffffff', 0.85); ctx.fillRect(lx - 4, ly - 1, tw + 8, 16);
        ctx.fillStyle = th.text; ctx.textBaseline = 'top'; ctx.fillText(label, lx, ly + 1);
      }

      // ---- axes ----
      drawXAxis(ctx, th, L.left, L.left + L.plotW, L.main1, L.xs);
      ctx.fillStyle = th.text2; ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillText('value of z_t', L.left + L.plotW / 2, L.main1 + 19);
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      const ticks = L.tv === T ? [0, 25, 50, 75, 100] : [0, 5, 10, 15, 20];
      for (const t of ticks) ctx.fillText(String(t), L.left - 6, L.ts(t));
      ctx.save(); ctx.translate(11, (L.main0 + L.main1) / 2); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center'; ctx.fillText('time step t  (noise ↓, data ↑)', 0, 0); ctx.restore();

      // ---- hover crosshair ----
      if (this.hover) {
        const y = Math.round(L.ts(this.hover.t)) + 0.5;
        ctx.strokeStyle = rgba(th.text.startsWith('#') ? th.text : '#191919', 0.35); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(L.left, y); ctx.lineTo(L.left + L.plotW, y); ctx.stroke();
      }
    }
    onMove(e) {
      const L = this.L; if (!L) return;
      const rect = this.cv.getBoundingClientRect(), px = e.clientX - rect.left, py = e.clientY - rect.top;
      if (py < L.main0 || py > L.main1 || px < L.left || px > L.left + L.plotW) {
        if (this.hover) { this.hover = null; this.tip.style.display = 'none'; this.draw(); }
        return;
      }
      const t = Math.max(0, Math.min(L.tv, Math.round((py - L.main0) / L.mainH * L.tv)));
      let best = null, bd = 16;
      for (let m = 0; m < this.MSHOW; m++) { const d = Math.abs(L.xs(this.res.Z[t * this.M + m]) - px); if (d < bd) { bd = d; best = m; } }
      this.hover = { t, m: best };
      this.draw();
      let html = `<div><span class="k">time step</span> t = ${t}</div>`;
      if (best !== null) {
        const z = this.res.Z[t * this.M + best];
        html += `<div><span class="k">z<sub>t</sub></span> = ${fmt(z)}</div>`;
        if (this.N !== Infinity && t >= 1) html += `<div><span class="k">largest posterior weight on one training point</span> ${fmt(this.res.W[t * this.M + best])}</div>`;
        if (this.N !== Infinity) {
          const tc = this.tc[best];
          html += `<div><span class="k">collapse step</span> ${tc === null ? 'never (θ = ' + this.state.theta + ')' : 't = ' + tc}</div>`;
          html += `<div><span class="k">final sample</span> x = ${fmt(this.res.Z[best], 3)}</div>`;
        }
      }
      this.tip.innerHTML = html;
      placeTip(this.tip, this.wrap, px, py);
    }
  }

  // =====================================================================
  // Figure 2 — two models trained on disjoint sets, same starting noise (DDIM, deterministic)
  // =====================================================================
  class DisjointDemo {
    constructor(root) {
      this.root = root;
      this.M = 300;
      this.DELTA = 0.05;     // "same output" and "split" tolerance
      this.state = { nIdx: Number(root.dataset.n || 3), seedA: 1, seedB: 2, noiseSeed: 21, sel: 0 };
      this.build();
      this.newPools(); this.newNoise();
      this.recompute();
      new ResizeObserver(debounceFrame(() => this.draw())).observe(this.root);
      if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.draw());
    }
    build() {
      const controls = $('div', { class: 'controls' });
      this.sl = slider('Each set', this.state.nIdx);
      const bData = $('button', { type: 'button', class: 'btn' }, 'New training sets');
      const bNoise = $('button', { type: 'button', class: 'btn' }, 'New noise');
      controls.append(this.sl.wrap, bData, bNoise);
      this.legend = $('div', { class: 'legend' });
      const plots = $('div', { class: 'plots-2' });
      const left = $('div'), right = $('div');
      left.append($('div', { class: 'plot-title' }, 'Final samples: A vs B, one dot per noise'));
      right.append($('div', { class: 'plot-title' }, 'One noise through both models'));
      this.wrapA = $('div', { class: 'plotwrap' }); this.wrapB = $('div', { class: 'plotwrap' });
      this.cvS = $('canvas', { role: 'img', 'aria-label': 'Scatter of model A output against model B output for the same noise' });
      this.cvT = $('canvas', { role: 'img', 'aria-label': 'Trajectories of model A and model B from the same starting noise' });
      this.tip = $('div', { class: 'tooltip' });
      this.wrapA.append(this.cvS, this.tip); this.wrapB.append(this.cvT);
      left.append(this.wrapA); right.append(this.wrapB); plots.append(left, right);
      this.plots = plots;
      this.readouts = $('div', { class: 'readouts', 'aria-live': 'polite' });
      this.root.append(controls, this.legend, plots, this.readouts);

      const recompute = debounceFrame(() => this.recompute());
      this.sl.input.addEventListener('input', () => { this.state.nIdx = +this.sl.input.value; recompute(); });
      bData.addEventListener('click', () => { this.state.seedA += 2; this.state.seedB += 2; this.newPools(); this.recompute(); });
      bNoise.addEventListener('click', () => { this.state.noiseSeed += 2; this.newNoise(); this.recompute(); });
      this.cvS.addEventListener('pointermove', (e) => this.onMove(e, false));
      this.cvS.addEventListener('pointerdown', (e) => this.onMove(e, true));
      this.cvS.addEventListener('pointerleave', () => { this.tip.style.display = 'none'; });
    }
    newPools() { this.poolA = C.sampleMixture(POOL, 5000 + this.state.seedA); this.poolB = C.sampleMixture(POOL, 5000 + this.state.seedB); }
    newNoise() { this.zT = C.normals(this.M, this.state.noiseSeed); }
    get N() { return N_STEPS[this.state.nIdx]; }
    recompute() {
      const N = this.N;
      this.sl.val.textContent = 'N = ' + fmtN(N);
      this.mA = makeModel(this.poolA, N); this.mB = makeModel(this.poolB, N);
      this.rA = C.sample(this.mA, this.zT, { mode: 'ddim', ab: AB });
      this.rB = C.sample(this.mB, this.zT, { mode: 'ddim', ab: AB });
      this.split = []; this.diff = [];
      for (let m = 0; m < this.M; m++) {
        this.split.push(C.splitStep(this.rA, this.rB, m, this.DELTA));
        this.diff.push(Math.abs(this.rA.Z[m] - this.rB.Z[m]));
      }
      this.renderLegend(); this.renderReadouts(); this.draw();
    }
    renderLegend() {
      const th = theme(this.root), finite = this.N !== Infinity;
      this.legend.innerHTML =
        `<span><i style="border-color:${th.s1}"></i>model A</span>` +
        `<span><i class="dash" style="border-color:${th.s2}"></i>model B</span>` +
        `<span><i class="dot" style="background:${th.ink}"></i>one noise</span>` +
        `<span><i class="dash" style="border-color:${th.axis}"></i>x<sub>A</sub> = x<sub>B</sub></span>`;
    }
    renderReadouts() {
      const same = this.diff.filter((d) => d < this.DELTA).length;
      const sp = this.split.filter((v) => v !== null), med = C.median(sp);
      this.readouts.innerHTML =
        `<div><b>${(100 * same / this.M).toFixed(0)}%</b>same sample</div>` +
        `<div><b>${fmt(C.median(this.diff))}</b>median |x<sub>A</sub> − x<sub>B</sub>|</div>` +
        `<div><b>${med === null ? '—' : 't = ' + Math.round(med)}</b>median split step</div>`;
    }
    draw() {
      if (!this.rA) return;
      const th = theme(this.root), M = this.M;
      const w = Math.max(240, Math.floor(this.wrapA.clientWidth));
      // ---- scatter ----
      const pad = { l: 40, r: 10, t: 8, b: 34 }, S = Math.min(w, 380), size = S - pad.l - pad.r;
      const H = pad.t + size + pad.b;
      const ctx = setupCanvas(this.cvS, S, H);
      const sx = (v) => pad.l + (v - ZMIN) / (ZMAX - ZMIN) * size, sy = (v) => pad.t + size - (v - ZMIN) / (ZMAX - ZMIN) * size;
      this.SL = { sx, sy, pad, size };
      ctx.strokeStyle = th.grid; ctx.lineWidth = 1;
      for (let v = ZMIN; v <= ZMAX; v++) {
        ctx.beginPath(); ctx.moveTo(sx(v) + 0.5, pad.t); ctx.lineTo(sx(v) + 0.5, pad.t + size); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(pad.l, sy(v) + 0.5); ctx.lineTo(pad.l + size, sy(v) + 0.5); ctx.stroke();
      }
      ctx.setLineDash([5, 4]); ctx.strokeStyle = th.axis; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(sx(ZMIN), sy(ZMIN)); ctx.lineTo(sx(ZMAX), sy(ZMAX)); ctx.stroke(); ctx.setLineDash([]);
      if (this.N !== Infinity) { // rugs: A along the bottom, B along the left
        ctx.lineWidth = 1.2; const a = this.N > 200 ? 0.35 : 0.9;
        ctx.strokeStyle = rgba(th.s1, a); ctx.beginPath();
        for (const x of this.mA.xs) if (x > ZMIN && x < ZMAX) { const p = Math.round(sx(x)) + 0.5; ctx.moveTo(p, pad.t + size); ctx.lineTo(p, pad.t + size - 8); }
        ctx.stroke();
        ctx.strokeStyle = rgba(th.s2, a); ctx.beginPath();
        for (const x of this.mB.xs) if (x > ZMIN && x < ZMAX) { const p = Math.round(sy(x)) + 0.5; ctx.moveTo(pad.l, p); ctx.lineTo(pad.l + 8, p); }
        ctx.stroke();
      }
      for (let m = 0; m < M; m++) {
        ctx.beginPath(); ctx.arc(sx(this.rA.Z[m]), sy(this.rB.Z[m]), 3, 0, 2 * Math.PI);
        ctx.fillStyle = rgba(th.ink.startsWith('#') ? th.ink : '#191919', 0.55); ctx.fill();
      }
      const s = this.state.sel;
      ctx.beginPath(); ctx.arc(sx(this.rA.Z[s]), sy(this.rB.Z[s]), 6.5, 0, 2 * Math.PI);
      ctx.lineWidth = 2; ctx.strokeStyle = th.ink; ctx.stroke();
      // axes
      ctx.fillStyle = th.text2; ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let v = ZMIN; v <= ZMAX; v++) ctx.fillText(String(v).replace('-', '−'), sx(v), pad.t + size + 5);
      ctx.fillText('x_A  (final sample of model A)', pad.l + size / 2, pad.t + size + 19);
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (let v = ZMIN; v <= ZMAX; v++) ctx.fillText(String(v).replace('-', '−'), pad.l - 6, sy(v));
      ctx.save(); ctx.translate(11, pad.t + size / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center';
      ctx.fillText('x_B  (final sample of model B)', 0, 0); ctx.restore();

      // ---- paired trajectories for the selected noise ----
      const w2 = Math.max(240, Math.floor(this.wrapB.clientWidth));
      const p2 = { l: 40, r: 14, t: 22, b: 34 }, W2 = Math.min(w2, 420), H2 = H;
      const ctx2 = setupCanvas(this.cvT, W2, H2);
      const pw = W2 - p2.l - p2.r, ph = H2 - p2.t - p2.b;
      const xs = (z) => p2.l + (z - ZMIN) / (ZMAX - ZMIN) * pw, ts = (t) => p2.t + t / T * ph;
      ctx2.strokeStyle = th.grid; ctx2.lineWidth = 1;
      for (const t of [0, 25, 50, 75, 100]) { ctx2.beginPath(); ctx2.moveTo(p2.l, Math.round(ts(t)) + 0.5); ctx2.lineTo(p2.l + pw, Math.round(ts(t)) + 0.5); ctx2.stroke(); }
      if (this.N !== Infinity) { // training points of A and B at t = 0 (two rows above the plot)
        ctx2.lineWidth = 1.2; const a = this.N > 200 ? 0.35 : 0.9;
        ctx2.strokeStyle = rgba(th.s1, a); ctx2.beginPath();
        for (const x of this.mA.xs) if (x > ZMIN && x < ZMAX) { const p = Math.round(xs(x)) + 0.5; ctx2.moveTo(p, p2.t - 18); ctx2.lineTo(p, p2.t - 11); }
        ctx2.stroke();
        ctx2.strokeStyle = rgba(th.s2, a); ctx2.beginPath();
        for (const x of this.mB.xs) if (x > ZMIN && x < ZMAX) { const p = Math.round(xs(x)) + 0.5; ctx2.moveTo(p, p2.t - 9); ctx2.lineTo(p, p2.t - 2); }
        ctx2.stroke();
      }
      const path = (res, color, dash) => {
        ctx2.setLineDash(dash); ctx2.strokeStyle = color; ctx2.lineWidth = 2; ctx2.beginPath();
        for (let t = T; t >= 0; t--) { const x = xs(res.Z[t * M + s]), y = ts(t); t === T ? ctx2.moveTo(x, y) : ctx2.lineTo(x, y); }
        ctx2.stroke(); ctx2.setLineDash([]);
      };
      path(this.rA, th.s1, []); path(this.rB, th.s2, [6, 4]);
      // direct labels at t = 0
      ctx2.font = '600 11px system-ui, sans-serif'; ctx2.textBaseline = 'top';
      const xa = this.rA.Z[s], xb = this.rB.Z[s];
      const la = xs(xa), lb = xs(xb), sep = Math.abs(la - lb) < 18;
      ctx2.fillStyle = th.text; ctx2.textAlign = 'center';
      ctx2.fillText('A', la + (sep ? -7 : 0), ts(0) + 3); ctx2.fillText('B', lb + (sep ? 7 : 0), ts(0) + 3);
      const sp = this.split[s];
      if (sp !== null) {
        const y = Math.round(ts(sp)) + 0.5;
        ctx2.setLineDash([3, 3]); ctx2.strokeStyle = th.ink; ctx2.lineWidth = 1;
        ctx2.beginPath(); ctx2.moveTo(p2.l, y); ctx2.lineTo(p2.l + pw, y); ctx2.stroke(); ctx2.setLineDash([]);
        ctx2.fillStyle = th.text; ctx2.textAlign = 'right'; ctx2.textBaseline = 'bottom';
        ctx2.fillText(`apart from t = ${sp} on`, p2.l + pw - 2, y - 3);
      }
      ctx2.fillStyle = th.text2; ctx2.font = '11px system-ui, sans-serif';
      ctx2.textAlign = 'center'; ctx2.textBaseline = 'top';
      for (let v = ZMIN; v <= ZMAX; v++) ctx2.fillText(String(v).replace('-', '−'), xs(v), p2.t + ph + 5);
      ctx2.fillText('value of z_t', p2.l + pw / 2, p2.t + ph + 19);
      ctx2.textAlign = 'right'; ctx2.textBaseline = 'middle';
      for (const t of [0, 25, 50, 75, 100]) ctx2.fillText(String(t), p2.l - 6, ts(t));
      ctx2.save(); ctx2.translate(11, p2.t + ph / 2); ctx2.rotate(-Math.PI / 2); ctx2.textAlign = 'center';
      ctx2.fillText('time step t', 0, 0); ctx2.restore();
    }
    onMove(e, click) {
      const Lr = this.SL; if (!Lr) return;
      const rect = this.cvS.getBoundingClientRect(), px = e.clientX - rect.left, py = e.clientY - rect.top;
      let best = null, bd = 14;
      for (let m = 0; m < this.M; m++) {
        const d = Math.hypot(Lr.sx(this.rA.Z[m]) - px, Lr.sy(this.rB.Z[m]) - py);
        if (d < bd) { bd = d; best = m; }
      }
      if (best === null) { this.tip.style.display = 'none'; return; }
      if (best !== this.state.sel) { this.state.sel = best; this.draw(); }
      const sp = this.split[best];
      this.tip.innerHTML =
        `<div><span class="k">x<sub>A</sub></span> = ${fmt(this.rA.Z[best], 3)} &nbsp; <span class="k">x<sub>B</sub></span> = ${fmt(this.rB.Z[best], 3)}</div>` +
        `<div><span class="k">|x<sub>A</sub> − x<sub>B</sub>|</span> = ${fmt(this.diff[best], 3)}</div>` +
        `<div><span class="k">paths stay apart from</span> ${sp === null ? '— (same sample)' : 't = ' + sp}</div>`;
      placeTip(this.tip, this.wrapA, px, py);
    }
  }

  // =====================================================================
  // Two training points: the denoiser returns a weighted average, not the likelier point
  // =====================================================================
  class TwoPointDemo {
    constructor(root) {
      this.root = root;
      this.x1 = -1; this.x2 = 1;            // training points
      this.sigma = 0.51;                     // noise level sigma_t (blur width h ≈ 0.6 in data units)
      this.c = -0.153;                       // noisy point in data units, z_t / sqrt(alpha_bar_t): weights 70% / 30%
      this.anim = 1;                         // 0..1 progress of the explanation; 1 = finished
      const controls = $('div', { class: 'controls' });
      const play = $('button', { type: 'button', class: 'btn' }, '▶ Play');
      const lab = $('label', null, 'noise σ<sub>t</sub>');
      this.sl = $('input', { type: 'range', min: 0.15, max: 0.9, step: 0.01, value: this.sigma, 'aria-label': 'noise level' });
      lab.append(this.sl);
      controls.append(play, lab);
      this.wrap = $('div', { class: 'plotwrap' });
      this.cv = $('canvas', { role: 'img', 'aria-label': 'Two training points, a noisy point, and the denoiser output between them' });
      this.wrap.append(this.cv);
      root.append(controls, this.wrap);
      play.addEventListener('click', () => this.play());
      this.sl.addEventListener('input', () => { this.sigma = +this.sl.value; this.anim = 1; this.draw(); });
      const drag = (e) => { const r = this.cv.getBoundingClientRect(); this.c = Math.max(-2, Math.min(2, this.xinv(e.clientX - r.left))); this.anim = 1; this.draw(); };
      this.cv.addEventListener('pointerdown', (e) => { this.dragging = true; this.cv.setPointerCapture(e.pointerId); drag(e); });
      this.cv.addEventListener('pointermove', (e) => { if (this.dragging) drag(e); });
      this.cv.addEventListener('pointerup', () => { this.dragging = false; });
      new ResizeObserver(debounceFrame(() => this.draw())).observe(root);
      if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.draw());
      this.draw();
    }
    play() {
      if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) { this.anim = 1; this.draw(); return; }
      const start = performance.now(), dur = 4200;
      cancelAnimationFrame(this.raf);
      const tick = (now) => { this.anim = Math.min(1, (now - start) / dur); this.draw(); if (this.anim < 1) this.raf = requestAnimationFrame(tick); };
      this.raf = requestAnimationFrame(tick);
    }
    weights() {
      const h = this.sigma / Math.sqrt(1 - this.sigma * this.sigma);
      const l1 = -((this.c - this.x1) ** 2) / (2 * h * h), l2 = -((this.c - this.x2) ** 2) / (2 * h * h), m = Math.max(l1, l2);
      const e1 = Math.exp(l1 - m), e2 = Math.exp(l2 - m);
      return { h, w1: e1 / (e1 + e2), w2: e2 / (e1 + e2) };
    }
    draw() {
      const th = theme(this.root), W = this.root.clientWidth, H = 280;
      const ctx = setupCanvas(this.cv, W, H);
      const L = 20, R = W - 20, base = H - 84, top = 34;
      const xs = (x) => L + (x + 2.4) / 4.8 * (R - L);
      this.xinv = (px) => (px - L) / (R - L) * 4.8 - 2.4;
      const { h, w1, w2 } = this.weights();
      const ease = (a, b) => { const u = Math.max(0, Math.min(1, (this.anim - a) / (b - a))); return u * u * (3 - 2 * u); };
      const pIn = ease(0, 0.18), pBump = ease(0.18, 0.42), pW = ease(0.42, 0.6), pSlide = ease(0.62, 0.9), pNote = ease(0.88, 1);
      // axis
      ctx.strokeStyle = th.axis; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(L, base + 0.5); ctx.lineTo(R, base + 0.5); ctx.stroke();
      // likelihood bumps around each training point, scaled so the larger weight reaches full height
      const amp = (base - top - 30);
      // heights at the noisy point are proportional to the weights: draw each bump with peak ∝ 1, then read it at c
      const peak = (xi) => Math.exp(-((this.c - xi) ** 2) / (2 * h * h));
      const scale = amp;                     // each bump peaks at the same height; its height at the noisy point ∝ weight
      const curve = (xi) => {
        ctx.beginPath();
        for (let i = 0; i <= 240; i++) {
          const x = -2.4 + 4.8 * i / 240, y = base - pBump * scale * Math.exp(-((x - xi) ** 2) / (2 * h * h));
          i ? ctx.lineTo(xs(x), Math.max(top - 10, y)) : ctx.moveTo(xs(x), Math.max(top - 10, y));
        }
        ctx.strokeStyle = rgba(th.text2.startsWith('#') ? th.text2 : '#666666', 0.8); ctx.lineWidth = 1.4; ctx.stroke();
      };
      if (pBump > 0) { curve(this.x1); curve(this.x2); }
      // vertical readings at the noisy point
      const cx = xs(this.c);
      if (pW > 0) {
        ctx.setLineDash([3, 3]); ctx.strokeStyle = th.ink; ctx.lineWidth = 1;
        for (const xi of [this.x1, this.x2]) {
          const y = base - scale * peak(xi);
          ctx.beginPath(); ctx.moveTo(cx, base); ctx.lineTo(cx, base - pW * (base - y)); ctx.stroke();
          ctx.beginPath(); ctx.arc(cx, base - pW * (base - y), 3, 0, 2 * Math.PI); ctx.fillStyle = th.ink; ctx.fill();
        }
        ctx.setLineDash([]);
      }
      // training points with their weights
      ctx.font = '600 12px system-ui, sans-serif'; ctx.textAlign = 'center';
      [[this.x1, w1, 'x₁'], [this.x2, w2, 'x₂']].forEach(([xi, w, name]) => {
        const px = xs(xi);
        ctx.fillStyle = th.ink; ctx.fillRect(px - 1.5, base - 12, 3, 24);
        ctx.textBaseline = 'top'; ctx.fillText(name, px, base + 15);
        if (pW > 0) {
          ctx.textBaseline = 'bottom'; ctx.globalAlpha = pW;
          ctx.fillText(`weight ${Math.round(100 * w)}%`, px, top - 4); ctx.globalAlpha = 1;
        }
      });
      // noisy point
      if (pIn > 0) {
        const y = base - 30 * (1 - pIn);
        ctx.globalAlpha = pIn; ctx.fillStyle = th.ink;
        ctx.beginPath(); ctx.moveTo(cx, y - 7); ctx.lineTo(cx + 7, y); ctx.lineTo(cx, y + 7); ctx.lineTo(cx - 7, y); ctx.closePath(); ctx.fill();
        ctx.font = '11px system-ui, sans-serif'; ctx.textBaseline = 'top'; ctx.fillStyle = th.text2;
        ctx.fillText('noisy point', cx, base + 15); ctx.globalAlpha = 1;
      }
      // denoiser output on its own track: starts on the likelier point, slides to the weighted average
      ctx.strokeStyle = th.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L, base + 52.5); ctx.lineTo(R, base + 52.5); ctx.stroke();
      ctx.fillStyle = th.text2; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.fillText('denoiser output', L, base + 47); ctx.textAlign = 'center';
      if (pSlide > 0) {
        const xhat = w1 * this.x1 + w2 * this.x2, from = w1 >= w2 ? this.x1 : this.x2;
        const px = xs(from + pSlide * (xhat - from)), py = base + 52;
        ctx.beginPath(); ctx.arc(px, py, 7, 0, 2 * Math.PI);
        ctx.fillStyle = th.s2; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = th.surface; ctx.stroke();
        if (pNote > 0) {
          ctx.globalAlpha = pNote; ctx.fillStyle = th.text; ctx.font = '600 12px system-ui, sans-serif'; ctx.textBaseline = 'bottom';
          const label = `x̂₀ = ${w1.toFixed(2)}·x₁ + ${w2.toFixed(2)}·x₂`;
          const tw = ctx.measureText(label).width, lx = Math.max(L + tw / 2, Math.min(R - tw / 2, px));
          ctx.textBaseline = 'top'; ctx.fillText(label, lx, py + 11); ctx.globalAlpha = 1;
        }
      }
    }
  }

  // =====================================================================
  // 2D: precomputed sweep (training points vs final samples), switch N with buttons
  // =====================================================================
  class TwoDDemo {
    constructor(root) {
      this.root = root; this.data = window.DATA2D; this.N = '20';
      const controls = $('div', { class: 'controls' });
      const seg = segmented([['20', 'N = 20'], ['100', 'N = 100'], ['1000', 'N = 1,000']], this.N);
      controls.append(seg.seg);
      this.legend = $('div', { class: 'legend' });
      this.wrap = $('div', { class: 'plotwrap' });
      this.cv = $('canvas', { role: 'img', 'aria-label': '2D training points and generated samples' });
      this.wrap.append(this.cv);
      this.readouts = $('div', { class: 'readouts', 'aria-live': 'polite' });
      root.append(controls, this.legend, this.wrap, this.readouts);
      seg.buttons.forEach((b) => b.addEventListener('click', () => {
        seg.buttons.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
        this.N = b.dataset.v; this.render();
      }));
      new ResizeObserver(debounceFrame(() => this.draw())).observe(root);
      if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.render());
      this.render();
    }
    render() { this.renderLegend(); this.renderReadouts(); this.draw(); }
    renderLegend() {
      const th = theme(this.root);
      this.legend.innerHTML = `<span><i class="dot" style="background:transparent;border:1.5px solid ${th.ink}"></i>training points</span>` +
        `<span><i class="dot" style="background:${th.s2}"></i>generated samples</span>`;
    }
    renderReadouts() {
      const d = this.data[this.N], o = this.data.oneD[this.N];
      this.readouts.innerHTML = `<div><b>${d.collapsed}%</b>collapse (1D: ${o.collapsed}%)</div>` +
        `<div><b>${d.wlast.toFixed(2)}</b>median top weight, last step (1D: ${o.wlast.toFixed(2)})</div>`;
    }
    draw() {
      const th = theme(this.root), d = this.data[this.N];
      const S = Math.min(this.root.clientWidth, 440), pad = 30, size = S - 2 * pad + 10;
      const ctx = setupCanvas(this.cv, S, size + pad + 8);
      const sx = (v) => pad + (v + 3) / 6 * size, sy = (v) => 8 + size - (v + 3) / 6 * size;
      ctx.strokeStyle = th.grid; ctx.lineWidth = 1;
      for (let v = -3; v <= 3; v++) {
        ctx.beginPath(); ctx.moveTo(sx(v) + 0.5, 8); ctx.lineTo(sx(v) + 0.5, 8 + size); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(pad, sy(v) + 0.5); ctx.lineTo(pad + size, sy(v) + 0.5); ctx.stroke();
      }
      ctx.fillStyle = th.text2; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let v = -3; v <= 3; v++) ctx.fillText(String(v).replace('-', '−'), sx(v), 8 + size + 5);
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (let v = -3; v <= 3; v++) ctx.fillText(String(v).replace('-', '−'), pad - 6, sy(v));
      ctx.fillStyle = rgba(th.s2, 0.75);
      for (const [x, y] of d.samples) { ctx.beginPath(); ctx.arc(sx(x), sy(y), 2.6, 0, 2 * Math.PI); ctx.fill(); }
      const r = this.N === '1000' ? 2.2 : 4;
      ctx.strokeStyle = th.ink; ctx.lineWidth = this.N === '1000' ? 1 : 1.5;
      for (const [x, y] of d.train) { ctx.beginPath(); ctx.arc(sx(x), sy(y), r, 0, 2 * Math.PI); ctx.stroke(); }
    }
  }

  function init() {
    const demos = [];
    document.querySelectorAll('[data-demo="trajectory"]').forEach((el) => demos.push(new TrajectoryDemo(el)));
    document.querySelectorAll('[data-demo="disjoint"]').forEach((el) => demos.push(new DisjointDemo(el)));
    document.querySelectorAll('[data-demo="twopoint"]').forEach((el) => demos.push(new TwoPointDemo(el)));
    if (window.DATA2D) document.querySelectorAll('[data-demo="twod"]').forEach((el) => demos.push(new TwoDDemo(el)));
    // redraw when a host page switches theme through <html data-theme="...">
    const themeWatch = new MutationObserver(() => demos.forEach((d) => { if (d.renderLegend) d.renderLegend(); d.draw(); }));
    themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
