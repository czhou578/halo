# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @czhou578
- Branch of the public fork that holds the final code: work

## What changed and why

Eight changes to Halo's Inkling 2 path, in `halo/kernels/`, `halo/models/` and `halo/callbacks/`. Triton kernels fuse
the softcapped SwiGLU of the experts (a fifth combine in Halo's own fused GLU kernel), the block and message attention
residuals, the query, key and value head norms with the relative-logit clips, the four short convolutions of a layer,
and Inkling-2-Mini's message gate: its two norms as one kernel and its tanh and combine as another, around its
matmuls. The relative FlexAttention runs a padded batch as one call, not one call per row. The message gate's forget
and message projections run as one matmul, and where the gate kernel is off, its q, k and v gates share one
hidden-state norm. With `HALO_GRADIENT_CHECKPOINTING_PLAN=auto`, Halo's gradient checkpointing plan also prices
Inkling-2-Mini's looped layers and unpacked SFT rows. After one measured step, it checkpoints only every k-th layer,
or none, while the predicted peak fits the memory budget. The kernels replace chains of small launches and lower the
peak memory; the plan trades free memory for less recompute where a step leaves memory unused. The loss matches the
base within the kit's checks at all 11 points.

## Result

3,529.4 tokens/s/GPU on the base and 6,828.1 with the change, the geometric mean over the row's points: a gain of
1.935. One B300, Inkling-2-Mini, LoRA SFT, 25 steps, seed 42, 3 repeats per side, kit unmodified, all checks ok at the
11 points, with `HALO_GRADIENT_CHECKPOINTING_PLAN=auto` set for the run. The checkpointing plan adds 24 to 36% at
batch 1 from 1k to 8k; the other six points match the row without the plan (1.766) within 0.2%. The batch-1 points
from 1k to 8k depend on the host CPU, and this row ran on a fast host, so a slow host gives a lower total.

| Point | Tokens/s/GPU, base | Tokens/s/GPU, with the change | Peak GiB, base | Peak GiB, with the change |
|---|---|---|---|---|
| seq 1k, batch 1 | 2228.6 | 3619.7 | 53.6 | 68.5 |
| seq 1k, largest batch that fits (32) | 3380.9 | 9055.9 | 189.0 | 159.6 |
| seq 2k, batch 1 | 3481.2 | 6545.6 | 58.0 | 87.7 |
| seq 2k, largest batch that fits (16) | 3827.2 | 8604.9 | 189.0 | 159.6 |
| seq 4k, batch 1 | 3915.5 | 8387.5 | 66.7 | 126.2 |
| seq 4k, largest batch that fits (12) | 3902.3 | 8041.3 | 258.9 | 214.8 |
| seq 8k, batch 1 | 3944.9 | 8675.8 | 84.2 | 184.6 |
| seq 8k, largest batch that fits (6) | 3927.8 | 7323.4 | 258.9 | 214.8 |
| seq 16k, batch 1 | 3715.0 | 6132.5 | 119.1 | 104.4 |
| seq 16k, largest batch that fits (3) | 3702.4 | 6294.8 | 258.9 | 214.8 |
| seq 32k, batch 1, also the largest batch that fits | 3238.6 | 4924.6 | 189.0 | 159.6 |

Peak is the peak memory allocated on the GPU at each point, as the kit records it. The change uses less memory than
the base at the largest batches and at 16k and 32k. It uses more at batch 1 from 1k to 8k, where the checkpointing plan
keeps activations instead of recomputing them; each point still fits at the base's batch size.

## How to reproduce

```bash
HALO_GRADIENT_CHECKPOINTING_PLAN=auto python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 16384x1
```

One GPU, measured on a B300. From an empty scratch root and HF cache it took 5 to 8 minutes in our runs, the model
download and the data build included; a second launch takes 2 to 3 minutes.

## What it builds on

Nothing from outside Halo.

## Limits

- Measured on one B300 with LoRA on Inkling-2-Mini only: no other GPU type, no multi-GPU run and no full fine-tune was
  measured.
- At batch 1 up to 8k tokens the step is partly bound by the CPU, so the gain at those points depends on the host.
- With the checkpointing plan on, the head uses more memory than the base at batch 1 from 1k to 8k (up to 184.6
  against 84.2 GiB at 8k, batch 1); every point still fits at the base's batch size.
- The plan runs only with HALO_GRADIENT_CHECKPOINTING_PLAN=auto and only for SFT; other trainers refuse it on unpacked
  rows.
- It decides from one measured step, so close to its budget two runs can choose different plans.
- A full fine-tune trains the residual queries and the head-norm scales, so its attention residuals and head norms run
  the eager path.
- A LoRA adapter on the message gate's forget or message projection keeps the gate's norm kernel but runs its tanh and
  combine eagerly.
- The kernels take bf16 or fp32 inputs on CUDA; another dtype, a CPU run and a KV cache run the stock modules.
- On one GPU the attention graphs compile in the first steps of a run.
- The batched attention call, the shared gate norm and the joined gate projections have no environment switch; each of
  the five Triton kernels has one.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raylin01, 2026-12-01
- Rules read and accepted by: @czhou578, 2026-12-01
