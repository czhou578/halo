# Full row of `ray/submission`, first run

`ray/submission` trains Inkling-2-Mini 56.0% faster than the base over the whole reference row on one B300. The kit's
verdict is pass: every check holds at all 11 points, all 11 are outside the noise, and the head uses less memory than
the base at each of them. The second run of the same head, on another machine, gave +50.7%
([`v2-row-267d456a`](../v2-row-267d456a/README.md)).

## The run

- Row: `inkling2-mini-sft-lora-1gpu`, all 12 points. At 32k the largest batch is 1, so 11 distinct points run
- Base: `2e91de0e` (`base_commit`). Head: `267d456a` (branch `ray/submission`, not merged into `work` yet)
- GPU: one NVIDIA B300 SXM6 AC on Modal, 3 repeats per side, 25 steps, seed 42
- Wall time 18,579 s (5 h 10 min)
- Kit unmodified, and the head did not change during the run

## The kit's report

```
inkling2-mini-sft-lora-1gpu: base 2e91de0e3aab, head 267d456aa308
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB
seq 1k, batch 1                    1,256.3             1,451.9    1.156      53.6      52.7
seq 1k, batch 32                   3,371.9             7,883.5    2.338     189.0     159.6
seq 2k, batch 1                    2,478.1             2,866.3    1.157      58.0      56.1
seq 2k, batch 16                   3,820.8             7,533.3    1.972     189.0     159.6
seq 4k, batch 1                    3,856.9             5,410.7    1.403      66.7      63.0
seq 4k, batch 12                   3,896.4             7,105.9    1.824     258.9     214.8
seq 8k, batch 1                    3,934.7             6,102.7    1.551      84.2      76.8
seq 8k, batch 6                    3,921.9             6,535.4    1.666     258.9     214.8
seq 16k, batch 1                   3,708.4             5,559.4    1.499     119.1     104.4
seq 16k, batch 3                   3,695.7             5,703.8    1.543     258.9     214.8
seq 32k, batch 1                   3,235.9             4,560.1    1.409     189.0     159.6
gain (geometric mean over 11 of 11 points): 1.560 (+56.0%, 11 points outside noise)
```

Every check (finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean) is ok at every point; the
full lines are in `result.json`, the kit's own output.

## The two runs side by side

| point | run 1 | run 2 | run 2 base tok/s vs run 1 |
|---|---|---|---|
| 1k×1 | 1.156 | 1.000 (noise) | −28% |
| 1k×32 | 2.338 | 2.340 | −1% |
| 2k×1 | 1.157 | 1.186 | −17% |
| 2k×16 | 1.972 | 1.961 | −1% |
| 4k×1 | 1.403 | 1.143 | −31% |
| 4k×12 | 1.824 | 1.817 | −1% |
| 8k×1 | 1.551 | 1.499 | −2% |
| 8k×6 | 1.666 | 1.664 | 0% |
| 16k×1 | 1.499 | 1.495 | 0% |
| 16k×3 | 1.543 | 1.541 | 0% |
| 32k×1 | 1.409 | 1.406 | 0% |

- Every full-batch point, and batch 1 at 16k and 32k, agree within 0.6%. These are bound by the GPU. 8k×1 differs
  by 3.4%.
- The gap is at the short batch-1 points, which are bound by the host's CPU. The second machine ran the base 17–31%
  slower there. 1k×1 and 4k×1 alone account for about 3.2 of the 3.5% gap between the geometric means; 8k×1 for 0.3%.
- So the head's gain on the GPU repeats; what moves is how much CPU-bound launch overhead the host adds at batch 1,
  which the head cuts by a different share on each host. The organizers' machine decides that part.
