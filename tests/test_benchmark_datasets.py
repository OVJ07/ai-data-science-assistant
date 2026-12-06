"""tests/test_benchmark_datasets.py — Tests for public benchmark dataset loaders."""

from src.data.benchmark_datasets import (
    load_all_benchmark_datasets,
    load_builtin_benchmark_datasets,
)


def test_builtin_datasets_load_offline():
    datasets = load_builtin_benchmark_datasets()
    assert len(datasets) >= 5
    names = {d.name for d in datasets}
    assert {"Breast Cancer", "Wine", "Iris", "Digits", "Diabetes"} <= names
    for ds in datasets:
        assert not ds.df.empty
        assert ds.target_column in ds.df.columns


def test_load_all_offline_only():
    datasets = load_all_benchmark_datasets(include_local=False, include_remote=False)
    assert len(datasets) == 5
