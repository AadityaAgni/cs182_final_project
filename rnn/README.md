# Tiny Shakespeare RNNs

```text
rnn/
  dataset/             downloaded text (ignored)
  experiments/         one folder per run, with logs/checkpoints (ignored)
  scripts/             launch.sh, standard.sh, orthogonal.sh
  train.py             Modal app, remote training, evaluation, sweeps
  models.py            RNN and OrthRNN
  data.py              download and character-level data loader
  utils/
    orthogonal.py      OrthLinear and its polar projection
    monitor.py         Jacobian spectra and hidden-state gradient norms
```

## Models

`RNN` uses `nn.Linear` input/recurrent projections and a linear output head.
`OrthRNN` uses `OrthLinear` for all of these. Both explicitly compute
`h_t = tanh(W_ih x_t + W_hh h_(t-1) + b)` and train with ordinary autograd BPTT
through every timestep of a sampled window. Hidden states start at zero for each
window. Embedding lookups and biases are not orthogonalized.

`OrthLinear` computes the differentiable forward weight
`Q = W @ (W.T @ W)^(-1/2)` using thin SVD, with the same pseudoinverse cutoff as
the existing MLP. Tall weights have orthonormal columns; wide weights have
orthonormal rows. The tanh derivative remains part of the recurrent Jacobian.
SVD gradients can become ill-conditioned near repeated/zero singular values;
nonfinite training gradients raise before the optimizer update.

The model exposes `effective_weights()` so training can compute projections once
per optimizer update and share them across timesteps and microbatches. Each
microbatch accumulates gradients into detached copies of the projected weights.
One final backward applies these summed gradients through the projection graph.
This matches full-batch gradients without retaining all microbatch BPTT graphs.
Calling an `OrthLinear` or `OrthRNN` directly also works: it prepares its own
projected weights and backpropagates normally.

## Run on Modal

All dataset preparation and training execute on Modal. `train.py` contains the
Modal image, volume mounts, CPU data-preparation function, T4 training function,
and sweep entrypoint. No separate wrapper or local training CLI is needed.

```bash
uv run modal run --detach rnn/train.py --seq-lengths 64,128,256 --modes none,forward \
  --batch-size 1024 --microbatch-size 128
```

This dispatches six remote experiments. `--batch-size` is the effective batch
per update; `--microbatch-size` controls GPU activation memory. Uneven final
microbatches are weighted by token count. `--max-steps` counts optimizer updates.
Equal steps at different sequence lengths process different numbers of tokens;
use the logged token count when comparing runs.

The shell scripts launch detached Modal runs and accept the same training flags:

```bash
bash rnn/scripts/standard.sh --seq-lengths 64,128,256
bash rnn/scripts/orthogonal.sh --seq-lengths 64,128,256 --d-hidden 256
```

Training mounts the existing `wandb-secret`; `--wandb` enables logging to
`182_final_project`. `--no-monitor` disables Jacobian monitoring for profiling.
These commands launch training only when explicitly invoked.

## Data and outputs

`data.py` downloads Tiny Shakespeare on Modal into `/root/rnn/dataset/input.txt`
in the `cs182-tinyshakespeare` volume, encodes characters and splits the text
contiguously into 90% train / 10% validation.
Validation windows are fixed across evaluations. Each experiment saves under
`/root/rnn/experiments/<run_name>/` in the `182-rnn-runs` volume:

- `config.json` and `vocab.json`.
- `metrics.csv`: loss, pre-clipping parameter gradient norm, validation
  loss/perplexity/accuracy, tokens, throughput and Jacobian archive path.
- `best.pt` / `last.pt`: model, optimizer, config, step and vocabulary.
- `jacobians/step_XXXXXX.npz`: compressed singular-value and gradient-norm arrays.

Results are committed to the Modal volume when training exits. Local
`dataset/` and `experiments/` folders are ignored locations for optional downloads.
Existing experiment folders are never overwritten. Dataset files, experiments,
and local development/profiling utilities are excluded from Git.

## Monitoring

Monitoring runs at each logged step: step 1, every `--log-interval`, and evaluation
steps (including the final step). `--no-monitor` disables it for throughput
profiling. The CSV's training time includes monitoring, but excludes validation
and checkpoint writes.

Like the MLP monitor, spectra use the first example of the effective batch.
For each layer and timestep, `monitor.py` computes the exact local Jacobians:

- Input/interlayer: `diag(1 - h_t**2) @ W_ih`.
- Recurrent: `diag(1 - h_t**2) @ W_hh`.
- Output head: `W_head`.

For `OrthRNN`, these use the projected weights actually used in the forward
pass. They are local edge Jacobians, not products across multiple timesteps or
total derivatives from the first token. Computing them analytically avoids
additional autograd sweeps. Only singular values are saved, not full Jacobians.

Archive keys:

- `layer_<i>_input_singular_values`: `[T, min(hidden, input)]`.
- `layer_<i>_recurrent_singular_values`: `[T, hidden]`.
- `layer_<i>_grad_norm`: `[T]`, the L2 norm of `dL/dh_t` over the full effective
  batch and hidden dimension. The loss is normalized over all batch tokens.
- `head_singular_values`: `[min(vocab, hidden)]`.
- `timesteps`: 1 through T; `sample_index`: 0.

Per-timestep gradient norms combine squared norms across microbatches before
square-rooting, so their scale matches a full-batch backward. Monitoring releases
activation references after each microbatch and never retains all batch graphs.
