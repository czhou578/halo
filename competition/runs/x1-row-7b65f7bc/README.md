# Full row with the checkpointing plan (G and X1)

With the message-gate kernels and the loop-aware checkpointing plan, Halo trains Inkling-2-Mini 93.5% faster than the
base over the whole reference row on one B300. The kit's verdict is pass: all checks hold at the 11 points, and all 11
are outside the noise. The plan adds 24 to 36% at batch 1 from 1k to 8k and leaves the other six points as they were.

## The run

- Row: `inkling2-mini-sft-lora-1gpu`, all 12 points. At 32k the largest batch is 1, so 11 distinct points run
- Base: `2e91de0e` (`base_commit`). Head: `7b65f7bc` (branch `ray/x1-on-g`), with
  `HALO_GRADIENT_CHECKPOINTING_PLAN=auto` set for the whole run
- GPU: one NVIDIA B300 SXM6 AC on Modal, 3 repeats per side, 25 steps, seed 42
- Wall time 16,202 s (4 h 30 min). Cost about $41 in Modal credits
- Kit unmodified, and the head did not change during the run
- `work` holds `77293a25`, which adds only the plan's check of each layer's call count; `measure` on it at 16k,
  batch 1 and 1k, batch 32 with the plan on finished each step, and the check passed

## The kit's report

```
inkling2-mini-sft-lora-1gpu: base 2e91de0e3aab, head 7b65f7bc36f0
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 1k, batch 1                    2,228.6             3,619.7    1.624      53.6      68.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 1k, batch 32                   3,380.9             9,055.9    2.679     189.0     159.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 1                    3,481.2             6,545.6    1.880      58.0      87.7  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 16                   3,827.2             8,604.9    2.248     189.0     159.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 1                    3,915.5             8,387.5    2.142      66.7     126.2  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 12                   3,902.3             8,041.3    2.061     258.9     214.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 1                    3,944.9             8,675.8    2.199      84.2     184.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 6                    3,927.8             7,323.4    1.865     258.9     214.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 16k, batch 1                   3,715.0             6,132.5    1.651     119.1     104.4  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 16k, batch 3                   3,702.4             6,294.8    1.700     258.9     214.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 32k, batch 1                   3,238.6             4,924.6    1.521     189.0     159.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
gain (geometric mean over 11 of 11 points): 1.935 (+93.5%, 11 points outside noise)
```

`result.json` beside this file is the kit's own output, with every launch's tokens per second.

## Reading it

- At batch 1 from 1k to 8k the speedup is 1.24 to 1.36 times the speedup of the `f1fec52b` row, and the head's peak
  rises above the base's, up to 184.6 against 84.2 GiB at 8k. Each point fits at the base's batch size.
- At the largest batches and at batch 1 of 16k and 32k the plan keeps every layer checkpointed, so the speedup and the
  peak match the `f1fec52b` row within 0.2%.
- The base ran 1k, batch 1 at 2,229 tokens per second here, a fast host.

## Run it again

From a folder next to the checkout that holds `halo_bench.py` from `ray/modal-runner`:

```bash
modal run --detach halo_bench.py --ref ray/x1-on-g --gpu B300 \
  --shell "export HALO_GRADIENT_CHECKPOINTING_PLAN=auto && python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 2e91de0e3aab1387d608845ecc3ec119c7924775"
```
