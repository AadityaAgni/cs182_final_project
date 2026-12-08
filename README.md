# Inter-layer Jacobian orthogonalization in deep MLPs

CIFAR-10 MLPs (width 512, ReLU) trained with plain SGD on Modal, comparing ways of keeping the inter-layer
Jacobians well conditioned with depth.

```
models/
  model.py             MLP base class (the baseline) + logged diagnostics: Jacobian spectra, shattered gradients, rank
  forward.py           forward mode:      h = relu(√2·polar(W) h + b)
  forward_rescaled.py  forward mode + backward-only per-sample gradient-norm rescale
  backward.py          backward mode:     plain forward pass; backward through polar(D W) (Newton–Schulz)
  residual.py          residual:          a = W h + b + h (skip into every hidden layer from the 3rd), 1/√L init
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
| `residual` | `h⁽ⁱ⁾ = relu(Wᵢ h⁽ⁱ⁻¹⁾ + bᵢ + h⁽ⁱ⁻¹⁾)` for `i ≥ 2`; those layers' weights scaled by `1/√L` at init |

## Training

```bash
modal run --detach main.py --methods baseline,forward --num-layers 4,8,16,32,64 --lrs 1e-2 --seeds 0,1,2 --group final
```

| flag | default | |
|---|---|---|
| `--methods` | `baseline,forward,backward` | any of the five methods above |
| `--num-layers` | `4,8,16,32,64` | depths |
| `--lrs` | `1e-3` | every learning rate is run at every method and depth |
| `--seeds` | `0` | one run per seed (model init and data order) |
| `--epochs` | `20` | |
| `--group` | random | wandb group |
| `--gpu` | `T4` | e.g. `L4` for backward mode at depth ≥ 32 (20 epochs may not fit the 24 h timeout on a T4) |

Fixed: SGD (no momentum, no weight decay), batch size 128, width 512, checkpoint every 5 epochs.
`--detach` keeps the runs going if the local `modal run` exits. On pre-Ampere GPUs (T4) backward mode's Newton–Schulz
steps run in float16 instead of bfloat16 (recorded as `ns_dtype` in the config).

### What each run logs

wandb (project `182_final_project`):
- every step: `train/loss_step`, `grad_norm/h{l}` (batch gradient norm at each hidden layer)
- every 50 steps: `shatter/*` (shattered-gradients cosines along an input path), `rank/*` (effective rank and mean
  pairwise cosine of each layer's representations on a fixed probe batch)
- every epoch: `train/loss`, `train/acc`, `test/loss`, `test/acc`
- the run config, and the checkpoints as model artifacts

Modal volume `182-checkpoints`, under `<wandb run id>/`:
- `config.json`: every hyperparameter of the run
- `jacobians/step_XXXXXX.npz` every 50 steps: `layer_{i}_to_{i+1}` (singular values of the Jacobian between
  consecutive recorded activations, first example of the batch) and `grad_norms_{i}_{i+1}` (batch gradient norm)
- `epoch_{5,10,15,20}.pt`: weights, optimizer state, config

The recorded activations are the post-activations `h⁽ⁱ⁾`, except for `residual`, which records the pre-activations
`a⁽ⁱ⁾` (so its Jacobians and gradient norms are w.r.t. `a⁽ⁱ⁾`). Jacobians are measured through each model's actual
backward pass, so for `backward` they are the modified map `Q`, not `D W`.

## Figures

```bash
uv run python visualization/visualize.py --group final --seed 0     # -> visualization/figures/final_s0/
```

Takes the latest finished run of each (method, depth) with that seed in the group, downloads its metrics (wandb) and
Jacobian files (Modal volume) into `visualization/data/<run id>/` once, and draws: per-epoch train/test loss and accuracy,
final test accuracy vs depth, gradient norm vs layer at several epochs, Jacobian condition number vs layer, heatmaps of
σ_max / smallest σ / spectral entropy / gradient norm over training, σ_max and σ_min vs layer, spectral spread, early-
layer spectral norm over training, depth profiles, first-to-last-layer gradient ratio, and pooled spectra. It also
reads runs made by the earlier `motivation/` scripts.
