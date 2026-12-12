import numpy as np

from tsihm.data import TimeSeriesDataset, check_dataset, drop_rare_classes


def _dataset(counts):
    y = np.repeat(np.arange(len(counts)), counts)
    X = np.arange(len(y), dtype=float)[:, None] * np.ones((1, 4))
    return TimeSeriesDataset("toy", X, y, np.array(list("abcdefgh"))[: len(counts)])


def test_rare_classes_are_dropped_and_labels_reencoded():
    dataset = _dataset([6, 2, 7, 4])
    kept = drop_rare_classes(dataset, min_per_class=5)
    assert kept.classes.tolist() == ["a", "c"]
    assert np.bincount(kept.y).tolist() == [6, 7]
    assert kept.X.shape == (13, 4)
    check_dataset(kept)


def test_nothing_is_dropped_when_every_class_is_large_enough():
    dataset = _dataset([5, 6])
    assert drop_rare_classes(dataset, min_per_class=5) is dataset
