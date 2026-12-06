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

Six changes to Halo's Inkling 2 path, in `halo/kernels/` and `halo/models/`. Triton kernels fuse the softcapped SwiGLU
of the experts (a fifth combine in Halo's own fused GLU kernel), the block and message attention residuals, the query,
key and value head norms with the relative-logit clips, and the four short convolutions of a layer. The relative
FlexAttention runs a padded batch as one call, not one call per row. The message gates share one hidden-state norm
where their inputs are the same tensor, and two projections run as one matmul. Each change replaces a chain of small
launches, so a step launches fewer kernels and the peak memory falls at every measured point. The loss matches the
base within the kit's checks at all 11 points.

## Result

2,971.9 tokens/s/GPU on the base and 4,479.9 with the change, the geometric mean over the row's points: a gain of
1.5074. One B300, Inkling-2-Mini, LoRA SFT, 25 steps, seed 42, 3 repeats per side, kit unmodified. A second full row
of the same commit gave 1.560: the batch-1 points from 1k to 8k depend on the host CPU and differ with the machine,
and the other points agree within 0.6%.

| Point | Base | With the change |
|---|---|---|
| seq 1k, batch 1 (within noise) | 898.8 | 964.7 |
| seq 1k, largest batch that fits (32) | 3330.9 | 7793.0 |
| seq 2k, batch 1 | 2051.6 | 2433.4 |
| seq 2k, largest batch that fits (16) | 3798.6 | 7449.0 |
| seq 4k, batch 1 | 2674.1 | 3055.5 |
| seq 4k, largest batch that fits (12) | 3873.3 | 7039.0 |
| seq 8k, batch 1 | 3862.3 | 5790.6 |
| seq 8k, largest batch that fits (6) | 3907.3 | 6501.4 |
| seq 16k, batch 1 | 3690.8 | 5517.0 |
| seq 16k, largest batch that fits (3) | 3684.0 | 5676.9 |
| seq 32k, batch 1, also the largest batch that fits | 3221.5 | 4530.4 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 16384x1
```

One GPU, measured on a B300. From an empty scratch root and HF cache it takes about 5 minutes, the model download
and the data build included; a second launch takes about 2 minutes.

## What it builds on

Nothing from outside Halo.

## Limits

- Measured on one B300 with LoRA on Inkling-2-Mini only: no other GPU type, no multi-GPU run and no full fine-tune
  was measured.
- At 1k tokens and batch 1 the step is bound by the CPU, and one of the two rows counts that point as within noise.
- A full fine-tune trains the residual queries and the head-norm scales, so its attention residuals and head norms
  run the eager path.
- The kernels take bf16 or fp32 inputs on CUDA; another dtype, a CPU run and a KV cache run the stock modules.
- On one GPU the attention graphs compile in the first steps of a run.
- The batched attention call and the shared gate norm have no environment switch; each of the four Triton kernels
  has one.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raylin01, 2026-12-01
- Rules read and accepted by: @czhou578, 2026-12-01
