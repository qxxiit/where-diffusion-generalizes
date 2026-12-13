const C = require('../js/diffusion-core.js');
const T = C.LAB.T, ab = C.alphaBar(T, C.LAB.beta);
for (const N of [300, 2000]) {
  const xs = C.sampleMixture(N, 3);
  const fast = new C.EmpiricalDenoiser(xs), exact = new C.EmpiricalDenoiser(xs, { exactOnly: true });
  // one-step x0_hat error over a grid of z and all t
  let e1 = 0;
  for (let t = 1; t <= T; t++) for (let j = 0; j < 400; j++) { const z = -3.5 + 7 * j / 399; e1 = Math.max(e1, Math.abs(fast.denoise(z, ab[t]).x0 - exact.denoise(z, ab[t]).x0)); }
  const M = 1000, zT = C.normals(M, 5), xi = C.normals(M * T, 6);
  const rf = C.sample(fast, zT, { mode: 'ddpm', xi }), re = C.sample(exact, zT, { mode: 'ddpm', xi });
  const d = Array.from({ length: M }, (_, m) => Math.abs(rf.Z[m] - re.Z[m])).sort((a, b) => a - b);
  console.log(`N=${N}: max one-step |x0 err| ${e1.toExponential(2)} | final diff median ${d[500].toExponential(2)} p99 ${d[990].toExponential(2)} max ${d[999].toExponential(2)} | #>0.01: ${d.filter(x => x > 0.01).length}`);
}
