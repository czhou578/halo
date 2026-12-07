# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @czhou578
- Branch of the public fork that holds the final code: gemma

## What changed and why

Two changes to Halo's dataset maps, in `halo/data/pipeline/` and `halo/data/preprocessed/tokenization.py`.

After the tokenize map, Halo ran a second map over every row to drop the rejection rows that a row processor
returns: an empty `input_ids` or an all-zero `attention_mask`. On this row that map drops no row. A new check,
`is_free_of_rejected_rows`, reads the two columns once as Arrow buffers, vectorized. The filter now runs only when
that read finds a rejection row or cannot decide.

A multi-worker map pickled its callable once, and every worker unpickled it. Gemma 4's row processor carries its
tokenizer, so the pickle took seconds in the main process before any worker started, and each worker took seconds to
rebuild it. When the map's pool forks, the callable now stays in the parent's memory under the map's cache key, and
each worker takes it from the memory it inherited. Other start methods keep the one pickle.

Both changes leave the rows unchanged: the batch digests match the base on every repeat.

## Result

2,211.4 input rows/s on the base and 3,731.9 with the change, over the whole pinned text sample: a gain of 1.688
(+68.76%). CPU only, 16 map workers pinned to CPUs 0-15 in a Modal container with 24 CPUs and no GPU, one cold run of
the whole sample per launch, 3 interleaved repeats per side after one discarded warm-up launch, kit unmodified, every
check ok on every repeat. The median launch took 76.0 s on the base and 58.7 s with the change.

| Point | Rows/s, base | Rows/s, with the change |
|---|---|---|
| whole sample | 2211.4 | 3731.9 |

The run measured commit 9def910d. The submitted code, a1d38b2e, changes only how the map's registry releases an
entry, and adds a test and a doc sentence. An earlier full run of the filter skip alone (fc92e201) gave 1.191,
2,529.6 to 3,013.8 rows/s. The base rate depends on the host: 2,211.4 and 2,529.6 rows/s in two containers of the
same size.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

CPU only: the row pins 16 CPUs and needs no GPU. The time from an empty scratch root and HF cache was not measured
yet.

## What it builds on

Nothing from outside Halo.

## Limits

- Measured on one row only, `gemma4-26b-a4b-data-processing-cpu16`, in Modal CPU containers: no other model's row,
  no tokenization row and no other host.
- The filter skip helps only where a map leaves no rejection row and the columns let the check decide. With a
  rejection row, a null mask row, nested ids, a non-integer list column or another filter field (GRPO's `prompt`),
  the filter runs as before.
- The inherited callable needs a pool that forks, the Linux default. Under spawn or forkserver the callable is pickled
  once per map, as before. A pool pinned to spawn while the default context forks raises at its first task.
- A forked worker keeps one copy of the map callable for every shard it maps. So a map callable must hold no state
  that one row writes and a later row reads. We read every map callable in Halo, and none does.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raylin01, 2026-12-01
- Rules read and accepted by: @czhou578, 2026-12-01
