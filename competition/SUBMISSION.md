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

Nine changes to Halo's Inkling 2 path, in `halo/kernels/`, `halo/models/` and `halo/callbacks/`. Triton kernels fuse
the softcapped SwiGLU of the experts (a fifth combine in Halo's own fused GLU kernel), the block and message attention
residuals, the query, key and value head norms with the relative-logit clips, the four short convolutions of a layer,
and Inkling-2-Mini's message gate: its two norms as one kernel and its tanh and combine as another, around its
matmuls. The relative FlexAttention runs a padded batch as one call, not one call per row. The message gate's forget
and message projections run as one matmul, and where the gate kernel is off, its q, k and v gates share one
hidden-state norm. With `HALO_GRADIENT_CHECKPOINTING_PLAN=auto`, Halo's gradient checkpointing plan also prices
Inkling-2-Mini's looped layers and unpacked SFT rows. After one measured step, it checkpoints only every k-th layer,
or none, while the predicted peak fits the memory budget. With `HALO_SAVE_ATTENTION_UNDER_CHECKPOINT=1`, a
checkpointed Inkling 2 layer keeps each relative-attention call's output and LSE from its first pass, so the recompute
runs no attention forward again; the plan turns this keep on only where its predicted peak with the kept bytes fits
the budget. The kernels replace chains of small launches and lower the peak memory; the plan and the keep trade free
memory for less recompute where a step leaves memory unused. The loss matches the base within the kit's checks at all
11 points.

## Result

3,499.4 tokens/s/GPU on the base and 6,993.5 with the change, the geometric mean over the row's points: a gain of
1.998. One B300, Inkling-2-Mini, LoRA SFT, 25 steps, seed 42, 3 repeats per side, kit unmodified, all checks ok at the
11 points, with `HALO_GRADIENT_CHECKPOINTING_PLAN=auto` and `HALO_SAVE_ATTENTION_UNDER_CHECKPOINT=1` set for the run.
Against the row without the attention keep (1.935), the keep adds 5 to 17% at 1k batch 32, 2k batch 16, 16k batch 1
and 32k batch 1, where the plan turned it on; at 4k batch 12, 8k batch 6 and 16k batch 3 the plan kept it off, within
0.5% of that row. 2k batch 1 is 4.4% below that row. The batch-1 points from 1k to 8k depend on the host CPU, so a slow
host gives a lower total.

| Point | Tokens/s/GPU, base | Tokens/s/GPU, with the change | Peak GiB, base | Peak GiB, with the change |
|---|---|---|---|---|
| seq 1k, batch 1 | 2063.2 | 3341.3 | 53.6 | 68.5 |
| seq 1k, largest batch that fits (32) | 3375.1 | 9531.0 | 189.0 | 168.9 |
| seq 2k, batch 1 | 3462.1 | 6225.7 | 58.0 | 87.7 |
| seq 2k, largest batch that fits (16) | 3826.5 | 9238.9 | 189.0 | 168.9 |
| seq 4k, batch 1 | 3911.2 | 8484.5 | 66.7 | 126.2 |
| seq 4k, largest batch that fits (12) | 3895.1 | 8001.7 | 258.9 | 214.8 |
| seq 8k, batch 1 | 3941.9 | 8592.9 | 84.2 | 184.9 |
| seq 8k, largest batch that fits (6) | 3919.8 | 7290.5 | 258.9 | 214.8 |
| seq 16k, batch 1 | 3711.5 | 6961.3 | 119.1 | 109.0 |
| seq 16k, largest batch that fits (3) | 3695.7 | 6269.7 | 258.9 | 214.8 |
| seq 32k, batch 1, also the largest batch that fits | 3235.6 | 5756.4 | 189.0 | 168.9 |

Peak is the peak memory allocated on the GPU at each point, as the kit records it. The change uses less memory than
the base at the largest batches and at 16k and 32k. It uses more at batch 1 from 1k to 8k, where the checkpointing plan
keeps activations instead of recomputing them; each point still fits at the base's batch size.

## How to reproduce

```bash
HALO_GRADIENT_CHECKPOINTING_PLAN=auto HALO_SAVE_ATTENTION_UNDER_CHECKPOINT=1 python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 16384x1
```

One GPU, measured on a B300. From an empty scratch root and HF cache, with no token, it took 335 s with the change
and 349 s on the base, the model download and the data build included; a second launch took 122 s and 175 s. Both
commits gave the same batch digests in all four launches.

## What it builds on

Nothing from outside Halo.

## Limits

- Measured on one B300 with LoRA on Inkling-2-Mini only: no other GPU type, no multi-GPU run and no full fine-tune was
  measured.
- At batch 1 up to 8k tokens the step is partly bound by the CPU, so the gain at those points depends on the host.
- With the checkpointing plan on, the head uses more memory than the base at batch 1 from 1k to 8k (up to 184.9
  against 84.2 GiB at 8k, batch 1); every point still fits at the base's batch size.
- The attention keep holds 6,240 bytes per token per call of a checkpointed layer on Inkling-2-Mini. Under the plan it
  is on only where the predicted peak fits (off at 4k batch 12, 8k batch 6 and 16k batch 3 here); without the plan
  every checkpointed layer keeps, with no budget check. It needs a reentrant checkpoint, and a second backward through
  the same graph (`retain_graph=True`) raises.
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
  the five Triton kernels and the attention keep has one.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raylin01, 2026-12-01
- Rules read and accepted by: @czhou578, 2026-12-01
