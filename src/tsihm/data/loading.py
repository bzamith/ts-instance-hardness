"""UCR/UEA univariate datasets, loaded through aeon and ready for the protocol.

Hardness is a property of an instance within a dataset, and the pool's out-of-fold
predictions need every labelled instance, so by default the archive's train and test
splits are merged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from aeon.datasets import load_classification

logger = logging.getLogger(__name__)

#: The datasets of the study, fixed: the 85 of the benchmark of Bagnall et al. (2017), the standard
#: set of the field (``aeon.datasets.tsc_datasets.univariate2015``), plus Chinatown. They are all
#: univariate and of equal length. Which of them run is decided by the protocol (see
#: :func:`~tsihm.data.check_dataset`) and by ``--max-instances``, never by any result.
DATASETS: tuple[str, ...] = (
    "Adiac",
    "ArrowHead",
    "Beef",
    "BeetleFly",
    "BirdChicken",
    "Car",
    "CBF",
    "Chinatown",
    "ChlorineConcentration",
    "CinCECGTorso",
    "Coffee",
    "Computers",
    "CricketX",
    "CricketY",
    "CricketZ",
    "DiatomSizeReduction",
    "DistalPhalanxOutlineAgeGroup",
    "DistalPhalanxOutlineCorrect",
    "DistalPhalanxTW",
    "Earthquakes",
    "ECG200",
    "ECG5000",
    "ECGFiveDays",
    "ElectricDevices",
    "FaceAll",
    "FaceFour",
    "FacesUCR",
    "FiftyWords",
    "Fish",
    "FordA",
    "FordB",
    "GunPoint",
    "Ham",
    "HandOutlines",
    "Haptics",
    "Herring",
    "InlineSkate",
    "InsectWingbeatSound",
    "ItalyPowerDemand",
    "LargeKitchenAppliances",
    "Lightning2",
    "Lightning7",
    "Mallat",
    "Meat",
    "MedicalImages",
    "MiddlePhalanxOutlineAgeGroup",
    "MiddlePhalanxOutlineCorrect",
    "MiddlePhalanxTW",
    "MoteStrain",
    "NonInvasiveFetalECGThorax1",
    "NonInvasiveFetalECGThorax2",
    "OliveOil",
    "OSULeaf",
    "PhalangesOutlinesCorrect",
    "Phoneme",
    "Plane",
    "ProximalPhalanxOutlineAgeGroup",
    "ProximalPhalanxOutlineCorrect",
    "ProximalPhalanxTW",
    "RefrigerationDevices",
    "ScreenType",
    "ShapeletSim",
    "ShapesAll",
    "SmallKitchenAppliances",
    "SonyAIBORobotSurface1",
    "SonyAIBORobotSurface2",
    "StarLightCurves",
    "Strawberry",
    "SwedishLeaf",
    "Symbols",
    "SyntheticControl",
    "ToeSegmentation1",
    "ToeSegmentation2",
    "Trace",
    "TwoLeadECG",
    "TwoPatterns",
    "UWaveGestureLibraryAll",
    "UWaveGestureLibraryX",
    "UWaveGestureLibraryY",
    "UWaveGestureLibraryZ",
    "Wafer",
    "Wine",
    "WordSynonyms",
    "Worms",
    "WormsTwoClass",
    "Yoga",
)

Split = Literal["train", "test", "all"]


@dataclass(frozen=True)
class TimeSeriesDataset:
    """A univariate, equal-length classification dataset.

    Attributes
    ----------
    X : (n, T) array of float
    y : (n,) array of int
        Labels re-encoded as ``0..C-1``; ``classes`` maps them back.
    """

    name: str
    X: np.ndarray
    y: np.ndarray
    classes: np.ndarray

    @property
    def n_instances(self) -> int:
        return len(self.y)

    @property
    def length(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.classes)


def distance_cost(n, length):
    """``n^2 * length``: how the cost of the distance matrices, which dominate the measures, grows.

    Works on numbers and on columns of a table. It is the quantity of the study's inclusion criterion.
    """
    return n**2 * length


def drop_rare_classes(dataset: TimeSeriesDataset, min_per_class: int = 5) -> TimeSeriesDataset:
    """Remove the classes with fewer than ``min_per_class`` series, and re-encode the labels.

    ``min_per_class`` is the number of cross-validation folds (see :func:`check_dataset`). The
    series of the dropped classes leave the dataset altogether, so every measure and the pool see
    the same, smaller problem. The dataset is returned unchanged when no class is rare.
    """
    counts = np.bincount(dataset.y, minlength=dataset.n_classes)
    keep = counts >= min_per_class
    if keep.all():
        return dataset
    logger.warning(
        "%s: dropping classes %s (fewer than %d series)",
        dataset.name,
        dataset.classes[~keep].tolist(),
        min_per_class,
    )
    mask = keep[dataset.y]
    return TimeSeriesDataset(
        dataset.name,
        dataset.X[mask],
        np.cumsum(keep)[dataset.y[mask]] - 1,
        dataset.classes[keep],
    )


def load_ucr(
    name: str, split: Split = "all", cache_dir: str | Path | None = None
) -> TimeSeriesDataset:
    """Load a UCR dataset, downloading it on first use.

    With ``split="all"`` (train and test merged, what the study uses) the classes with fewer series
    than cross-validation folds are dropped (:func:`drop_rare_classes`); a single split is returned
    as published.
    """
    extract_path = None if cache_dir is None else str(cache_dir)
    if split == "all":
        parts = [
            load_classification(name, split=part, extract_path=extract_path)
            for part in ("train", "test")
        ]
        X = np.concatenate([part[0] for part in parts])
        labels = np.concatenate([part[1] for part in parts])
    else:
        X, labels = load_classification(name, split=split, extract_path=extract_path)

    if X.ndim == 3:
        if X.shape[1] != 1:
            raise ValueError(
                f"{name} is multivariate ({X.shape[1]} channels); only univariate is supported"
            )
        X = X[:, 0, :]
    classes, y = np.unique(labels, return_inverse=True)
    dataset = TimeSeriesDataset(name, np.asarray(X, dtype=float), y.astype(int), classes)
    return drop_rare_classes(dataset) if split == "all" else dataset


def check_dataset(dataset: TimeSeriesDataset, min_per_class: int = 5) -> None:
    """Raise if the dataset cannot support the protocol.

    ``min_per_class`` is the number of cross-validation folds: every class has to reach every
    fold, or the pool's out-of-fold predictions are undefined for it. There is no floor on the
    total size; the smallest datasets (40 to 60 series) are kept, and their hardness estimates
    are correspondingly noisy.
    """
    if not np.isfinite(dataset.X).all():
        raise ValueError(f"{dataset.name}: contains missing values")
    if dataset.n_classes < 2:
        raise ValueError(f"{dataset.name}: needs at least two classes")
    smallest = int(np.bincount(dataset.y).min())
    if smallest < min_per_class:
        raise ValueError(
            f"{dataset.name}: smallest class has {smallest} instances, need {min_per_class}"
        )
