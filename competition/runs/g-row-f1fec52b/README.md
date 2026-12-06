# Full row of the message-gate kernels (G)

With G, Halo trains Inkling-2-Mini 76.6% faster than the base over the whole reference row on one B300. The kit's
verdict is pass: every check holds at all 11 points, and all 11 are outside the noise. G adds 8 to 15% over the rows
of `267d456a` at the seven points that the GPU bounds. The batch-1 points up to 8k also gained from a fast host.

## The run

- Row: `inkling2-mini-sft-lora-1gpu`, all 12 points. At 32k the largest batch is 1, so 11 distinct points run
- Base: `2e91de0e` (`base_commit`). Head: `f1fec52b` (branch `ray/g-message-gate`, merged into `work`)
- GPU: one NVIDIA B300 SXM6 AC on Modal, 3 repeats per side, 25 steps, seed 42
- Wall time 16,240 s (4 h 31 min). Cost about $41 in Modal credits
- Kit unmodified, and the head did not change during the run

## The kit's report

```
inkling2-mini-sft-lora-1gpu: base 2e91de0e3aab, head f1fec52b4c71
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 1k, batch 1                    2,354.8             2,811.6    1.194      53.6      52.7  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 1k, batch 32                   3,361.3             8,990.5    2.675     189.0     159.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 1                    3,490.8             5,129.8    1.470      58.0      56.1  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 16                   3,802.3             8,540.7    2.246     189.0     159.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 1                    3,896.0             6,724.7    1.726      66.7      63.0  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 12                   3,875.2             7,989.8    2.062     258.9     214.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 1                    3,920.5             6,795.8    1.733      84.2      76.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 6                    3,900.0             7,282.0    1.867     258.9     214.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 16k, batch 1                   3,690.0             6,098.5    1.653     119.1     104.4  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 16k, batch 3                   3,677.3             6,261.7    1.703     258.9     214.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 32k, batch 1                   3,219.6             4,905.2    1.524     189.0     159.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
gain (geometric mean over 11 of 11 points): 1.766 (+76.6%, 11 points outside noise)
```

`result.json` beside this file is the kit's own output, with every launch's tokens per second.

## Reading it

- At every largest batch and at batch 1 of 16k and 32k, the speedup is 1.08 to 1.15 times the speedup of the
  `267d456a` rows. These points agree within 0.6% between hosts.
- The base ran 1k, batch 1 at 2,355 tokens per second here, against 899 on the host of the v1 result block. The
  batch-1 points up to 8k depend on the CPU, so a slow host gives a lower total, near 1.69.

## Run it again

From a folder next to the checkout that holds `halo_bench.py` from `ray/modal-runner`:

```bash
modal run --detach halo_bench.py --ref ray/g-message-gate --gpu B300 --cmd "run inkling2-mini-sft-lora-1gpu"
```
