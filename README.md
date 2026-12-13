# Inter-layer Jacobian orthogonalization in deep MLPs

CIFAR-10 MLPs (512 hidden layer width, ReLU) trained with plain SGD on Modal, comparing ways of keeping the inter-layer
Jacobians well conditioned with depth.

```
models/
  model.py             MLP base class (the baseline) + logged diagnostics: Jacobian spectra, shattered gradients, rank
  forward.py           forward mode:      h = relu(√2·polar(W) h + b)
  forward_rescaled.py  forward mode + backward-only per-sample gradient-norm rescale
  backward.py          backward mode:     plain forward pass; backward through polar(D W) (Newton–Schulz)
  residual.py          residual:          h = relu(W h + b) + h (skip into every hidden layer from the 3rd), 1/√L init
  alpha.py             Alpha-IJO:         h = h + α·relu(Q h + b), Q = Newton–Schulz polar(W); four ways to set α
main.py                training on Modal (one container per run)
visualization/visualize.py figures from one run per (method, depth)
```

## Setup

```bash
uv sync                                  # local env: modal, wandb, torch, matplotlib
uv run modal setup                       # Modal account token
uv run modal secret create wandb-secret WANDB_API_KEY=<your key>
uv run wandb login                       # only needed for visualization/visualize.py
```

Training runs entirely on Modal; CIFAR-10 is downloaded into the `cs182-cifar10` volume on first use. To log to your
own wandb account, change the project in `main.py` (`wandb.init(project=...)`) and `PROJECT` in
`visualization/visualize.py` (`<entity>/<project>`).

## Methods

Every model has `L` hidden layers: an input projection `h⁽⁰⁾ = relu(W₀x + b₀)`, then `L−1` hidden→hidden layers,
then a linear readout. Weights are Kaiming-normal, biases zero. The methods differ only in the hidden→hidden layers
(`i ≥ 1`):

| method | hidden→hidden layer |
|---|---|
| `baseline` | `h⁽ⁱ⁾ = relu(Wᵢ h⁽ⁱ⁻¹⁾ + bᵢ)` |
| `forward` | `h⁽ⁱ⁾ = relu(√2·polar(Wᵢ) h⁽ⁱ⁻¹⁾ + bᵢ)`, polar via SVD, gradients flow through it into `Wᵢ` |
| `forward_rescaled` | `forward`, plus in backward `‖∂L/∂h⁽ⁱ⁻¹⁾‖ := ‖∂L/∂h⁽ⁱ⁾‖` per sample |
| `backward` | baseline forward pass; in backward, `∂L/∂h⁽ⁱ⁻¹⁾ = Qᵀ ∂L/∂h⁽ⁱ⁾` with `Q = polar(D Wᵢ)` (15 Newton–Schulz steps) rescaled to `‖∂L/∂h⁽ⁱ⁾‖`; weight gradients are the true ones |
| `residual` | `h⁽ⁱ⁾ = relu(Wᵢ h⁽ⁱ⁻¹⁾ + bᵢ) + h⁽ⁱ⁻¹⁾` for `i ≥ 2`; those layers' weights and biases scaled by `1/√L` at init |
| `alpha_analytical` | `h⁽ⁱ⁾ = h⁽ⁱ⁻¹⁾ + αᵢ·relu(Qᵢ h⁽ⁱ⁻¹⁾ + bᵢ)`, `Qᵢ` = Newton–Schulz polar factor of `Wᵢ` (no √2), `αᵢ = c/L` fixed. The Jacobian `I + αᵢ Dᵢ Qᵢ` has every singular value in `[1 − αᵢ, 1 + αᵢ]` |
| `alpha_analytical_weak` | same, `αᵢ = c` fixed |
| `alpha_learned` | same, `αᵢ` trainable, initialized at `c/L`, unbounded (the bound holds only while `αᵢ ∈ [0, 1)`) |
| `alpha_learned_sigmoid` | same, `αᵢ = sigmoid(θᵢ)` with `θᵢ` trainable, initialized so `αᵢ = c/L`; always in `(0, 1)` |

The alpha methods log `alpha/l{i}` every step.

## Training

```bash
modal run --detach main.py --methods baseline,forward --num-layers 4,8,16,32,64 --lrs 1e-2 --seeds 0,1,2 --group final
```

| flag | default | |
|---|---|---|
| `--methods` | `baseline,forward,backward` | any of the methods above |
| `--num-layers` | `4,8,16,32,64` | depths |
| `--lrs` | `1e-3` | every learning rate is run at every method and depth |
| `--seeds` | `0` | one run per seed (model init and data order) |
| `--epochs` | `20` | |
| `--group` | random | wandb group |
| `--gpu` | `T4` | e.g. `L4` for backward mode at depth ≥ 32 (20 epochs may not fit the 24 h timeout on a T4) |
| `--cs` | `0.01,0.05,0.1,0.2` | `c` values swept for `alpha_analytical` (`α = c/L`) and `alpha_analytical_weak` (`α = c`) |
| `--c-learned` | `1.0` | `c` for `alpha_learned` / `alpha_learned_sigmoid` (`α` initialized to `c/L`) |
