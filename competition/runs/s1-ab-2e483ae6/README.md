# S1 A/B: fused softcapped SwiGLU

S1 makes the 8k step 10% faster on one B300 and changes no training result. At 1k the gain is inside the noise, so
the kit counts it as 1.000. This is a one-idea A/B at 2 of the row's 12 points, not the submission's full run.

## The run

- Row: `inkling2-mini-sft-lora-1gpu`
- Base: `2e91de0e` (`base_commit`). Head: `2e483ae6` (branch `colin/s1`, merged into `work` as `cd9893c3`)
- GPU: one NVIDIA B300 SXM6 AC on Modal, 3 repeats per side, 25 steps, seed 42
- Points: 1k×1 and 8k×1. Wall time 1,058 s. Cost about $2.80 in Modal credits
- Kit unmodified, and the head did not change during the run

## The kit's report

```
inkling2-mini-sft-lora-1gpu: base 2e91de0e3aab, head 2e483ae6dccf
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 1k, batch 1                    2,347.5             2,359.7    1.000      53.6      53.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok (within noise)
seq 8k, batch 1                    3,920.9             4,318.9    1.102      84.2      84.2  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
gain (geometric mean over 2 of 2 points): 1.050 (+5.0%, 1 points outside noise)
```

`result.json` beside this file is the kit's own output, with every launch's tokens per second.

## Run it again

From a folder next to the checkout that holds `tools/modal/halo_bench.py` from `ray/modal-runner`:

```bash
HALO_BENCH_TIMEOUT_MIN=120 modal run halo_bench.py --ref 2e483ae6 --gpu B300 --cmd "run inkling2-mini-sft-lora-1gpu --points 1024x1,8192x1"
```
