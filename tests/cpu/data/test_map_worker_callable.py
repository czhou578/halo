#!/usr/bin/env python
"""A multi-worker map's callable reaches its workers without a pickle per task: a forked worker inherits it by cache
key, and under another start method each worker unpickles the one payload."""

import gc
import pickle

import pytest
from datasets import Dataset

import halo.data.pipeline.coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import coordinated_map

_FORKS = coordinated_map_module._forks_map_workers()


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _Unpicklable:
    """Captured state that refuses every pickle, standing in for a tokenizer too costly to pickle."""

    def __init__(self, offset: int):
        self.offset = offset

    def __reduce__(self):
        raise pickle.PicklingError("this state reaches a forked worker without a pickle")


class _Offset:
    def __init__(self, offset: int):
        self.offset = offset


def _rows() -> Dataset:
    return Dataset.from_dict({"value": list(range(40))})


@pytest.mark.skipif(not _FORKS, reason="the map's pool does not fork here")
def test_a_forked_worker_inherits_the_callable_unpickled():
    state = _Unpicklable(10)

    def add_offset(row):
        return {"value": row["value"] + state.offset}

    result = coordinated_map(_rows(), add_offset, num_proc=2, desc="inherited")
    assert result["value"] == [value + 10 for value in range(40)]


def test_without_fork_each_worker_unpickles_the_one_payload(monkeypatch):
    monkeypatch.setattr(coordinated_map_module, "_forks_map_workers", lambda: False)
    state = _Offset(7)

    def add_offset(row):
        return {"value": row["value"] + state.offset}

    result = coordinated_map(_rows(), add_offset, num_proc=2, desc="pickled")
    assert result["value"] == [value + 7 for value in range(40)]

    wrapper = coordinated_map_module._MapWorkerCallable(add_offset, None, "key-pickled")
    loader, (payload, key) = wrapper.__reduce__()
    assert payload is not None and loader(payload, key)({"value": 1}) == {"value": 8}
    assert "key-pickled" not in coordinated_map_module._forked_map_callables


@pytest.mark.skipif(not _FORKS, reason="the map's pool does not fork here")
def test_the_registration_lives_as_long_as_its_wrapper():
    """Released when the wrapper dies, never by an older wrapper of the same key; a worker that finds no callable
    raises instead of mapping with another."""
    registry = coordinated_map_module._forked_map_callables

    def first(row):
        return row

    def second(row):
        return row

    wrapper = coordinated_map_module._MapWorkerCallable(first, None, "key-live")
    loader, (payload, key) = wrapper.__reduce__()
    assert payload is None and loader(payload, key) is first
    del wrapper
    gc.collect()
    assert "key-live" not in registry
    with pytest.raises(RuntimeError, match="forked before the map registered it"):
        coordinated_map_module._load_map_callable(None, "key-live")

    old = coordinated_map_module._MapWorkerCallable(first, None, "key-reused")
    new = coordinated_map_module._MapWorkerCallable(second, None, "key-reused")
    del old
    gc.collect()
    assert coordinated_map_module._load_map_callable(None, "key-reused") is second
    del new
    gc.collect()
    assert "key-reused" not in registry


@pytest.mark.skipif(not _FORKS, reason="the map's pool does not fork here")
def test_an_older_wrapper_of_the_same_function_keeps_the_newer_registration():
    """A retry wraps the identical module-level function under the same key, while the failed map's wrapper still
    waits for collection: collecting it leaves the retry's registration in place."""
    old = coordinated_map_module._MapWorkerCallable(_rows, None, "key-retried")
    new = coordinated_map_module._MapWorkerCallable(_rows, None, "key-retried")
    del old
    gc.collect()
    assert coordinated_map_module._load_map_callable(None, "key-retried") is _rows
    del new
    gc.collect()
    assert "key-retried" not in coordinated_map_module._forked_map_callables


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
