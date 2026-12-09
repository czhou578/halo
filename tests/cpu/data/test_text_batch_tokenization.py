#!/usr/bin/env python
"""The raw-text bake encodes each batch in one call on a fast tokenizer's Rust backend, with the ids, EOS, cap and
rejection rows the per-text tokenizer call gives, and falls back to that call wherever the backend could differ."""

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_batch_processor, resolve_text_encoder
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Ünïcodé text with em—dashes, “quotes” and 🚀 emoji.",
    "def f(x):\n\treturn x * 2  # a comment",
    "Packed documents keep their boundaries with a trailing end-of-text token.",
] * 20
_TEXTS = [
    "hello world",
    "",
    None,
    "Ünïcodé 🚀 text",
    "<eos> appears inside the text",
    "a much longer document " * 12,
    "   leading and trailing spaces   ",
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _byte_level_tokenizer(cls=PreTrainedTokenizerFast, vocab_size: int = 320) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=["<pad>", "<eos>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(_CORPUS, trainer=trainer)
    return cls(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>")


def _per_text_rows(tokenizer, texts, max_length, append_eos, truncate) -> dict[str, list]:
    """The rows of the per-text processor the batched one replaces, written out as it was."""
    rows = {"input_ids": [], "attention_mask": []}
    for text in texts:
        if not isinstance(text, str) or not text:
            rows["input_ids"].append([0])
            rows["attention_mask"].append([0])
            continue
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and tokenizer.eos_token_id is not None
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            ids = ids[:cap]
        if add_eos:
            ids = ids + [tokenizer.eos_token_id]
        rows["input_ids"].append(ids)
        rows["attention_mask"].append([1] * len(ids))
    return rows


def _count_tokenizer_calls(monkeypatch) -> list:
    """Counts the tokenizer's own calls from here on, patched on the base class so no subclass trips the fast path's
    override check."""
    calls = []
    original = PreTrainedTokenizerFast.__call__

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PreTrainedTokenizerFast, "__call__", counted)
    return calls


class _ShiftedTokenizer(PreTrainedTokenizerFast):
    """A tokenizer whose own call gives ids its Rust backend does not, as a subclass that post-processes might."""

    def __call__(self, *args, **kwargs):
        encoded = super().__call__(*args, **kwargs)
        encoded["input_ids"] = [token + 1 for token in encoded["input_ids"]]
        return encoded


class _SpoofedProxy:
    """Reports the wrapped tokenizer's class, as the gigatoken proxy does, and counts its own calls."""

    def __init__(self, wrapped):
        self._wrapped = wrapped
        self.calls = 0

    @property
    def __class__(self):
        return type(self._wrapped)

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def __call__(self, text, **kwargs):
        self.calls += 1
        return self._wrapped(text, **kwargs)


@pytest.mark.parametrize("truncate", [True, False], ids=["capped", "uncapped"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["eos", "no-eos"])
def test_the_batched_text_map_gives_the_per_text_rows(truncate, append_eos):
    tokenizer = _byte_level_tokenizer()
    processor = build_text_batch_processor(tokenizer, max_length=8, append_eos=append_eos, truncate=truncate)
    rows = processor({"text": list(_TEXTS), "id": list(range(len(_TEXTS)))})
    assert rows == _per_text_rows(tokenizer, _TEXTS, 8, append_eos, truncate)


def test_a_batch_without_the_text_field_is_all_rejection_rows():
    processor = build_text_batch_processor(_byte_level_tokenizer(), max_length=8, text_field="body")
    assert processor({"text": ["hello", "world"]}) == {"input_ids": [[0], [0]], "attention_mask": [[0], [0]]}


def test_a_fast_tokenizer_encodes_through_the_backend_batch(monkeypatch):
    tokenizer = _byte_level_tokenizer()
    encode = resolve_text_encoder(tokenizer)
    texts = [text for text in _TEXTS if isinstance(text, str) and text]
    expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]
    calls = _count_tokenizer_calls(monkeypatch)
    ids = encode(texts)
    assert calls == [], "the fast path called the tokenizer per text"
    assert ids == expected


def test_a_backend_that_disagrees_with_the_tokenizer_call_is_not_used():
    tokenizer = _byte_level_tokenizer(_ShiftedTokenizer)
    texts = ["hello world", "Ünïcodé 🚀 text"]
    expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]
    assert expected != [e.ids for e in tokenizer.backend_tokenizer.encode_batch(texts, add_special_tokens=False)]
    assert resolve_text_encoder(tokenizer)(texts) == expected


def test_a_base_encode_path_that_disagrees_with_the_backend_is_caught_by_the_probes(monkeypatch):
    """No subclass override: the base class's own call post-processes, so only the probe check can see it."""
    original = PreTrainedTokenizerFast._encode_plus

    def shifted(self, *args, **kwargs):
        encoded = original(self, *args, **kwargs)
        encoded["input_ids"] = [token + 1 for token in encoded["input_ids"]]
        return encoded

    tokenizer = _byte_level_tokenizer()
    monkeypatch.setattr(PreTrainedTokenizerFast, "_encode_plus", shifted)
    texts = ["hello world", "Ünïcodé 🚀 text"]
    expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]
    assert expected != [e.ids for e in tokenizer.backend_tokenizer.encode_batch(texts, add_special_tokens=False)]
    assert resolve_text_encoder(tokenizer)(texts) == expected


def test_a_backend_with_truncation_set_is_not_used(monkeypatch):
    tokenizer = _byte_level_tokenizer()
    tokenizer.backend_tokenizer.enable_truncation(2)
    encode = resolve_text_encoder(tokenizer)
    calls = _count_tokenizer_calls(monkeypatch)
    ids = encode(["a much longer document " * 4])
    assert len(calls) == 1 and len(ids[0]) > 2


def test_a_proxy_that_reports_a_fast_class_keeps_its_own_call():
    proxy = _SpoofedProxy(_byte_level_tokenizer())
    assert isinstance(proxy, PreTrainedTokenizerFast)
    texts = ["hello world", "Ünïcodé 🚀 text", "<eos> appears inside the text"]
    ids = resolve_text_encoder(proxy)(texts)
    assert proxy.calls == len(texts)
    assert ids == [proxy._wrapped(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


def test_two_tokenizers_over_one_dataset_do_not_share_a_cache():
    """The batch map captures its encoder, not the tokenizer: the tokenizer must still key the map's cache, or a
    second tokenizer with the same EOS id reads the first one's rows."""
    texts = [text for text in _TEXTS if text]
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    first, second = _byte_level_tokenizer(), _byte_level_tokenizer(vocab_size=280)
    assert first.eos_token_id == second.eos_token_id
    for tokenizer in (first, second):
        baked = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)
        assert baked["input_ids"] == _per_text_rows(tokenizer, texts, 16, True, True)["input_ids"]


@pytest.mark.parametrize("num_proc", [1, 2])
def test_tokenize_dataset_bakes_the_per_text_rows(num_proc):
    tokenizer = _byte_level_tokenizer()
    texts = [text for text in _TEXTS if text is not None] * 6
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=num_proc)
    baked = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)
    expected = _per_text_rows(tokenizer, [text for text in texts if text], 16, True, True)
    assert baked["input_ids"] == expected["input_ids"]
    assert baked["attention_mask"] == expected["attention_mask"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
