# When Diffusion Locks Onto a Training Example

Interactive blog post for *Principles of Deep Learning* (POSTECH, Fall 2026).

## Files
```
index.html               the post
css/style.css            page and figure styles (light + dark)
js/diffusion-core.js     the math: data, schedule, exact denoiser, DDPM / DDIM samplers (no DOM)
js/demos.js              Fig. 1 (two training points), Fig. 2 (trajectories + N slider), Fig. 3 (disjoint sets), Fig. 4 (2D)
verify/                  checks that the JS math matches an independent numpy implementation
experiments/             CIFAR-10 notebook (perfectly trained denoiser), with outputs;
                         run2d.py + user_functions.py: the 1D vs 2D sweep behind Figure 4 (js/data2d.js)
assets/                  figures produced by the notebook
tools/wordcount.py       word count of the post (limit 1,200, references excluded)
```

## Reproduce the CIFAR-10 figures
Open `experiments/cifar10_perfect_denoiser.ipynb` (Jupyter or Colab, CPU is enough). It downloads CIFAR-10,
runs the perfectly trained denoiser for N = 10 … 50,000 and writes the three PNGs used in `assets/`.

## Run locally
Open `index.html` in a browser, or `python3 -m http.server` in this folder and visit http://localhost:8000.

## Publish with GitHub Pages
1. Create a public repository and push these files to the `main` branch (root of the repo).
2. Repository → Settings → Pages → Build and deployment → Source: *Deploy from a branch*, Branch: `main`, folder `/ (root)`.
3. After a minute the post is live at `https://<username>.github.io/<repository>/`.

## Setup shared with Lab 6 (UDL Notebooks 18.3 / 18.4)
- Data: mixture of four Gaussians, μ = (1.5, −0.216, 0.45, −1.875), σ = (0.3, 0.15, 0.525, 0.075), weights (0.2, 0.3, 0.35, 0.15).
- Schedule: T = 100, β = 0.01511, ᾱ_t = (1 − β)^t.
- Samplers: Algorithm 18.2 with σ_t = √β (DDPM) and DDIM with σ_t = 0.
- Denoiser: instead of the notebook's lookup table, the exact minimiser of the noise-prediction loss for a
  finite training set {x_i}: x̂₀(z_t) = Σ_i w_i x_i with w_i = softmax_i(−(z_t − √ᾱ_t x_i)² / 2(1 − ᾱ_t)).
  N = ∞ uses the exact posterior mean of the true mixture.

## Verify the figures' math
```
cd verify
node crosscheck.js      # runs the JS sampler, writes js_run.json, prints timings
python3 crosscheck.py   # replays the same noise with brute-force numpy, prints max differences
node errcheck.js        # error of the binned speed-up used for large N
```
