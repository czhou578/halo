# Full row of `ray/submission`, second run

`ray/submission` trains Inkling-2-Mini 50.7% faster than the base over the whole reference row on one B300. The kit's
verdict is pass: every check holds at all 11 points, and the head uses less memory than the base at each of them.
This is a repeat of the full row on a second machine. The first run of the same head gave +56.0%.

## The run

- Row: `inkling2-mini-sft-lora-1gpu`, all 12 points. At 32k the largest batch is 1, so 11 distinct points run
- Base: `2e91de0e` (`base_commit`). Head: `267d456a` (branch `ray/submission`, merged into `work` as `e65920ec`)
- GPU: one NVIDIA B300 SXM6 PC on Modal, 3 repeats per side, 25 steps, seed 42
- Wall time 20,362 s (5 h 39 min). Cost about $51 in Modal credits
- Kit unmodified, and the head did not change during the run

## The kit's report

```
inkling2-mini-sft-lora-1gpu: base 2e91de0e3aab, head 267d456aa308
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 1k, batch 1                      898.8               964.7    1.000      53.6      52.7  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok (within noise)
seq 1k, batch 32                   3,330.9             7,793.0    2.340     189.0     159.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 1                    2,051.6             2,433.4    1.186      58.0      56.1  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 16                   3,798.6             7,449.0    1.961     189.0     159.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 1                    2,674.1             3,055.5    1.143      66.7      63.0  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 12                   3,873.3             7,039.0    1.817     258.9     214.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 1                    3,862.3             5,790.6    1.499      84.2      76.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 6                    3,907.3             6,501.4    1.664     258.9     214.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 16k, batch 1                   3,690.8             5,517.0    1.495     119.1     104.4  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 16k, batch 3                   3,684.0             5,676.9    1.541     258.9     214.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 32k, batch 1                   3,221.5             4,530.4    1.406     189.0     159.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
gain (geometric mean over 11 of 11 points): 1.507 (+50.7%, 10 points outside noise)
```

`result.json` beside this file is the kit's own output, with every launch's tokens per second.

## Reading it

- The 1k×1 point is bound by the CPU, and this machine was slow there: the base ran at 899 tokens per second, against
  2,348 in the S1 A/B. The head was 7% faster, inside the noise, so the kit counts the point as 1.000.
- The largest gains are at the full batches, 1.54 to 2.34, where the head also needs 29 to 44 GiB less memory.
- The first run's `result.json` is not in the repo, so the 5-point difference between the two runs is not explained
  point by point.

## Run it again

From a folder next to the checkout that holds `tools/modal/halo_bench.py` from `ray/modal-runner`:

```bash
modal run --detach halo_bench.py --ref ray/submission --gpu B300 --cmd "run inkling2-mini-sft-lora-1gpu"
```
