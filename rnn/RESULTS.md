# RNN results

Snapshot: 2026-12-06 22:45 PST. Training source: commit `7f1c7ab` on `rishi-rnn`. Metrics retrieved from W&B; links below point to the source runs.

## Shared setup

- Tiny Shakespeare, character tokenization (65 characters), contiguous 90% training / 10% validation split.
- Sequence length 256; one tanh recurrent layer, hidden size 512, embedding size 128. Hidden state resets for each window; full BPTT within the window.
- Modal T4 GPU; effective batch size 256, microbatch size 128.
- AdamW, weight decay 0, gradient clipping at norm 1. Each run targets 1,250 updates (81,920,000 training tokens, about 81.6 dataset-equivalent passes). Training windows are sampled randomly, so these are not literal epochs.
- Validation every 250 updates and at the final step, using 10 batches of fixed validation windows per seed. Loss is mean next-character cross-entropy in nats; perplexity is exp(loss).
- Jacobian monitoring enabled at step 1, every 10 updates, and evaluation steps.
- Baseline mode is `none`; `forward` uses differentiable polar-projected weights for input, recurrent, and output linear layers. Embeddings and biases are unchanged. These runs do not use the newer backward-delta rescaling mode.

## Three-seed comparison

Learning rate 0.002; seeds 42, 43, 44. All six runs finished at update 1,250. Values below are final-checkpoint means ± sample standard deviation across seeds.

| Model | Validation loss | Perplexity | Validation accuracy | Mean W&B runtime (min) |
|---|---:|---:|---:|---:|
| Baseline | 1.5850 ± 0.0023 | 4.8792 ± 0.0111 | 53.9385 ± 0.2261% | 27.33 |
| Forward orth | 1.8698 ± 0.0034 | 6.4873 ± 0.0220 | 46.6914 ± 0.1985% | 20.44 |

Runtime includes the monitoring-enabled run; it is not a controlled compute-only benchmark.

| Model | Seed | Final validation loss | Best observed validation loss | Best update | Run |
|---|---:|---:|---:|---:|---|
| Baseline | 42 | 1.5867 | 1.5638 | 750 | [gc1u1xi4](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/gc1u1xi4) |
| Baseline | 43 | 1.5824 | 1.5552 | 750 | [gn6qrkr8](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/gn6qrkr8) |
| Baseline | 44 | 1.5859 | 1.5517 | 750 | [42gcg3qc](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/42gcg3qc) |
| Forward orth | 42 | 1.8719 | 1.8719 | 1250 | [jjszok2g](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/jjszok2g) |
| Forward orth | 43 | 1.8717 | 1.8717 | 1250 | [p05sokie](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/p05sokie) |
| Forward orth | 44 | 1.8659 | 1.8659 | 1250 | [6waksmco](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/6waksmco) |

At this shared learning rate and budget, baseline has lower validation loss for every seed. Baseline reached its best observed checkpoint at update 750 for all three seeds, while forward orth reached its best at the final update. This comparison does not establish the best achievable performance after tuning or longer training.

## Learning-rate sweep

Seed 42 only, with the same setup and budget. The 0.002 runs are fresh runs, separate from the three-seed comparison. Seven runs have finished; baseline at 0.004 is still running at this snapshot. For an unfinished run, latest validation loss belongs to the evaluation update shown, not its latest training update.

| Model | Learning rate | Status | Latest training update | Latest eval update | Latest validation loss | Best observed validation loss | Best update | Run |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Baseline | 0.0005 | finished | 1250 | 1250 | 1.5956 | 1.5956 | 1250 | [e7r4idb2](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/e7r4idb2) |
| Baseline | 0.001 | finished | 1250 | 1250 | 1.5512 | 1.5512 | 1250 | [76b0najj](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/76b0najj) |
| Baseline | 0.002 | finished | 1250 | 1250 | 1.5865 | 1.5636 | 750 | [wyf9gd11](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/wyf9gd11) |
| Baseline | 0.004 | running | 860 | 750 | 1.5614 | 1.5614 | 750 | [plk5uqsz](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/plk5uqsz) |
| Forward orth | 0.0005 | finished | 1250 | 1250 | 1.9792 | 1.9792 | 1250 | [v064m1vt](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/v064m1vt) |
| Forward orth | 0.001 | finished | 1250 | 1250 | 1.9205 | 1.9205 | 1250 | [3lec1ibz](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/3lec1ibz) |
| Forward orth | 0.002 | finished | 1250 | 1250 | 1.8731 | 1.8731 | 1250 | [sol99ohu](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/sol99ohu) |
| Forward orth | 0.004 | finished | 1250 | 1250 | 1.8407 | 1.8407 | 1250 | [3o1efmw5](https://forge.coreweave.com/wandb/rishi_a/182_final_project/runs/3o1efmw5) |

Among completed runs, the best observed baseline validation loss is at learning rate 0.001, and the best forward-orth loss is at 0.004. The baseline 0.004 comparison remains provisional. One seed per learning rate does not measure seed variability.

## Recurrent Jacobian spectra

These measurements are from update 1,250 of the original three-seed comparison, for the first example in the monitored batch. The local recurrent Jacobian at each timestep is `diag(1 - h_t**2) @ W_hh`, using the effective projected weight for forward orth. The top and bottom columns average the largest and smallest singular values over all 256 timesteps; the median pools all timesteps and singular values.

| Model | Seed | Mean top singular value | Mean bottom singular value | Median singular value |
|---|---:|---:|---:|---:|
| Baseline | 42 | 3.22729 | 1.39e-08 | 0.03634 |
| Baseline | 43 | 3.18918 | 2.12e-07 | 0.03687 |
| Baseline | 44 | 3.21353 | 1.37e-09 | 0.03911 |
| Forward orth | 42 | 1.00011 | 0.00362 | 0.44483 |
| Forward orth | 43 | 0.99999 | 0.00408 | 0.44839 |
| Forward orth | 44 | 1.00011 | 0.00377 | 0.44941 |

Forward orth has top local singular values near 1 and fewer extremely small local singular values in these snapshots. The tanh derivative still contracts directions, so the full recurrent Jacobian is not orthogonal. These are local one-step Jacobians, not products across the sequence; they do not by themselves show that long-range BPTT gradients are preserved. Hidden-state gradient norms also include local next-token losses at every timestep.

## Saved artifacts

- W&B project: [182_final_project](https://forge.coreweave.com/wandb/rishi_a/182_final_project). Run links require the project’s access permissions.
- Three-seed group: `char_T256_3seeds_90de7e1a`.
- Learning-rate sweep group: `char_T256_lr_sweep_bd099776`.
- Modal volume `182-rnn-runs`: each run directory contains `config.json`, `vocab.json`, `metrics.csv`, `best.pt`, `last.pt`, and compressed `jacobians/step_XXXXXX.npz` files.
- Jacobian archives store singular-value arrays and hidden-state gradient norms, rather than full Jacobian matrices. Input and recurrent spectra cover all timesteps for the first batch example; gradient norms aggregate over the effective batch.
