// Dumps a JS run (training set, noise, outputs) to JSON so the Python reference can replay it.
const C = require('../js/diffusion-core.js');
const fs = require('fs');
const N = 50, M = 200, T = C.LAB.T;
const xs = C.sampleMixture(N, 7);
const zT = C.normals(M, 11);
const xi = C.normals(M * T, 12);
const model = new C.EmpiricalDenoiser(xs);
const out = {};
for (const mode of ['ddpm', 'ddim']) {
  const r = C.sample(model, zT, { mode, xi });
  out[mode] = { z0: Array.from(r.Z.slice(0, M)), z50: Array.from(r.Z.slice(50 * M, 51 * M)),
                W1: Array.from(r.W.slice(M, 2 * M)), tc: Array.from({ length: M }, (_, m) => C.collapseStep(r, m, 0.9)) };
}
const truth = new C.TrueDenoiser();
const rt = C.sample(truth, zT, { mode: 'ddpm', xi });
out.true_ddpm_z0 = Array.from(rt.Z.slice(0, M));
fs.writeFileSync('js_run.json', JSON.stringify({ xs: Array.from(xs), zT: Array.from(zT), xi: Array.from(xi), N, M, T, out }));

// speed: N = 2000, M = 1000 (stats run), both samplers
const big = new C.EmpiricalDenoiser(C.sampleMixture(2000, 3));
const z2 = C.normals(1000, 5), x2 = C.normals(1000 * T, 6);
for (const mode of ['ddpm', 'ddim']) {
  const t0 = Date.now(); C.sample(big, z2, { mode, xi: x2 }); console.log(mode, 'N=2000 M=1000:', Date.now() - t0, 'ms');
}
const t1 = Date.now(); C.sample(truth, z2, { mode: 'ddpm', xi: x2 }); console.log('true M=1000:', Date.now() - t1, 'ms');
