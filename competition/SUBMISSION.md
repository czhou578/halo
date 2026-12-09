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

Three changes to Halo's dataset maps, in `halo/data/pipeline/` and `halo/data/preprocessed/tokenization.py`.

After the tokenize map, Halo ran a second map over every row to drop the rejection rows that a row processor
returns: an empty `input_ids` or an all-zero `attention_mask`. On this row that map drops no row. A new check,
`is_free_of_rejected_rows`, reads the two columns once as Arrow buffers, vectorized. The filter now runs only when
that read finds a rejection row or cannot decide.

A multi-worker map pickled its callable once, and every worker unpickled it. Gemma 4's row processor carries its
tokenizer, so the pickle took seconds in the main process before any worker started, and each worker took seconds to
rebuild it. When the map's pool forks, the callable now stays in the parent's memory under the map's cache key, and
each worker takes it from the memory it inherited. Other start methods keep the one pickle.

The raw-text bake called the tokenizer once per document. That call also computes the character offsets of every
token, which the bake never reads. The text tokenize map now runs in batches and encodes each batch with the
tokenizer's Rust backend (`encode_batch_fast`, which skips the offsets). It takes that call only where the tokenizer's
class keeps the base encode path, the backend has no truncation or padding set, and the batch call gives the
tokenizer's own ids on a probe set. Anywhere else it calls the tokenizer per document, as before.

All three changes leave the rows unchanged: the batch digests match the base on every repeat.

## Result

2,432.6 input rows/s on the base and 4,668.1 with the change, over the whole pinned text sample: a gain of 1.919
(+91.90%). CPU only, 16 map workers pinned to CPUs 0-15 in a Modal container with 24 CPUs and no GPU, one cold run of
the whole sample per launch, 3 interleaved repeats per side after one discarded warm-up launch, kit unmodified, every
check ok on every repeat. The median launch took 71.6 s on the base and 48.9 s with the change.

| Point | Rows/s, base | Rows/s, with the change |
|---|---|---|
| whole sample | 2432.6 | 4668.1 |

The run measured the submitted code, 93e2e2a0. Earlier full runs of the same row: 1.914 at c76bcdaf (the batched
encode before a review fix to its cache key), 1.577 at 27841d79 and 1.688 at 9def910d (the first two changes), and
1.191 for the filter skip alone at fc92e201. The base rate depends on the host: 2,119.6 to 2,529.6 rows/s across these
runs. Over the whole sample, 16 workers encoded it in 14.1 s with `encode_batch_fast` against 20.2 s per document, with
the same ids.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

CPU only: the row pins 16 CPUs and needs no GPU. From an empty scratch root and HF cache, with no token, it took 119 s
with the change and 142 s on the base, and a second launch 52 s and 78 s. Both commits gave the same batch digests in
all four launches.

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
- The batched encode covers raw-text bakes only; chat bakes still encode per row. It falls back to the per-document
  call, with no gain, for a slow tokenizer, a tokenizer class that overrides the encode path (12 transformers
  tokenizers do, CodeLlama among them), a backend with truncation or padding set, the gigatoken backend, or any probe
  where the batch call's ids differ.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raylin01, 2026-12-01
- Rules read and accepted by: @czhou578, 2026-12-01
