"""Controlled time series classification data, with known sources of difficulty.

Two generators:

:func:`make_controlled_tsc`
    Classes that differ only inside one window, over a background they all share. One factor at a
    time is moved away from the base condition (:data:`FACTOR_LEVELS`): noise, class overlap,
    phase shift, time warping, series length and number of classes. Which measure keeps tracking the
    pool's errors as each factor grows is the question, as in the controlled extension of the
    multi-target protocol.

:func:`make_local_conflict`
    Series whose class evidence is split between two regions. *Hybrid* series carry their own
    class in the first region and another class in the second, so the conflict sits in a region that
    is known and can be recovered by a localising measure.

Every series is z-normalised, as in the UCR archive.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from tsihm.measures.temporal.model.perturbation import time_warp

N_MOTIF_COMPONENTS = 3


@dataclass(frozen=True)
class SyntheticSetting:
    """One condition of the controlled study.

    Attributes
    ----------
    overlap : float
        0 gives every class its own pattern; 1 gives all classes the same pattern, so labels carry
        no signal.
    phase_shift : float
        Largest shift of a series, as a fraction of its length.
    warping : float
        Strength of the smooth time warp applied to each series (fraction of the length).
    window : tuple
        Start and end of the discriminative window, as fractions of the length.
    """

    name: str = "base"
    n_per_class: int = 50
    length: int = 100
    n_classes: int = 2
    noise: float = 0.5
    overlap: float = 0.5
    phase_shift: float = 0.0
    warping: float = 0.0
    window: tuple[float, float] = (0.35, 0.65)


BASE_SETTING = SyntheticSetting()

#: Levels of each factor, moved one at a time from :data:`BASE_SETTING`.
FACTOR_LEVELS: dict[str, tuple] = {
    "noise": (0.1, 0.3, 0.5, 1.0, 1.5),
    "overlap": (0.0, 0.25, 0.5, 0.75, 0.9),
    "phase_shift": (0.0, 0.02, 0.05, 0.1, 0.2),
    "warping": (0.0, 0.02, 0.05, 0.1, 0.15),
    "length": (50, 100, 200, 400),
    "n_classes": (2, 3, 5, 8),
}


def synthetic_settings() -> list[SyntheticSetting]:
    """The base condition followed by every factor level that differs from it."""
    settings = [BASE_SETTING]
    for factor, levels in FACTOR_LEVELS.items():
        for level in levels:
            if level != getattr(BASE_SETTING, factor):
                settings.append(replace(BASE_SETTING, name=f"{factor}={level}", **{factor: level}))
    return settings


def _znormalize(X: np.ndarray) -> np.ndarray:
    std = X.std(axis=1, keepdims=True)
    return (X - X.mean(axis=1, keepdims=True)) / np.where(std > 1e-8, std, 1.0)


def _motif(rng: np.random.Generator, size: int) -> np.ndarray:
    """A smooth random pattern: a few sinusoids of random frequency and phase."""
    u = np.linspace(0, 1, size)
    freqs = rng.uniform(1.5, 5.0, N_MOTIF_COMPONENTS)
    phases = rng.uniform(0, 2 * np.pi, N_MOTIF_COMPONENTS)
    amps = rng.uniform(0.6, 1.2, N_MOTIF_COMPONENTS)
    return sum(
        a * np.sin(2 * np.pi * f * u + p) for a, f, p in zip(amps, freqs, phases, strict=True)
    )


def _taper(size: int) -> np.ndarray:
    """Hann taper, so a pattern joins the background without a step."""
    return np.hanning(size + 2)[1:-1]


def _shift(x: np.ndarray, amount: float) -> np.ndarray:
    """``x`` moved right by ``amount`` points (edges held), by linear interpolation."""
    positions = np.arange(len(x))
    return np.interp(positions - amount, positions, x)


def make_controlled_tsc(
    setting: SyntheticSetting, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Series, labels and the boolean mask of the discriminative window, shape ``(T,)``."""
    rng = np.random.default_rng(seed)
    length = setting.length
    start, end = (round(f * length) for f in setting.window)
    size = end - start
    t = np.linspace(0, 1, length)
    background = 0.8 * np.sin(2 * np.pi * 1.5 * t) + 0.4 * np.sin(2 * np.pi * 3.5 * t + 1.0)

    motifs = np.stack([_motif(rng, size) for _ in range(setting.n_classes)])
    patterns = (1 - setting.overlap) * motifs + setting.overlap * motifs.mean(axis=0)
    patterns = 1.5 * patterns * _taper(size)

    y = np.repeat(np.arange(setting.n_classes), setting.n_per_class)
    X = np.tile(background, (len(y), 1)) * (1 + 0.1 * rng.normal(size=(len(y), 1)))
    X[:, start:end] += patterns[y]
    X += rng.normal(0, setting.noise, X.shape)

    for i in range(len(y)):
        if setting.warping > 0:
            X[i] = time_warp(X[i], rng, setting.warping)
        if setting.phase_shift > 0:
            X[i] = _shift(X[i], rng.uniform(-1, 1) * setting.phase_shift * length)
    mask = np.zeros(length, dtype=bool)
    mask[start:end] = True
    return _znormalize(X), y, mask


@dataclass(frozen=True)
class ConflictData:
    """Series with a planted local conflict.

    Attributes
    ----------
    hybrid : (n,) bool
        Series that carry another class's pattern in the conflict region.
    conflict : (n, T) bool
        True, for hybrid series only, on the conflict region.
    """

    X: np.ndarray
    y: np.ndarray
    hybrid: np.ndarray
    conflict: np.ndarray


def make_local_conflict(
    n_per_class: int = 40,
    length: int = 120,
    n_classes: int = 2,
    noise: float = 0.3,
    conflict_width: float = 0.2,
    hybrid_fraction: float = 0.10,
    seed: int = 0,
) -> ConflictData:
    """Two class-bearing regions; hybrids swap the second one for another class's pattern.

    The first region (10% to 30% of the length) always carries the series' own class. The second
    starts at 60% and is ``conflict_width`` of the length wide. A hybrid of class ``c`` shows, there,
    the pattern of the next class, so the only place where it disagrees with its class is a known one.

    Conflicts are meant to be rare. With enough hybrids per class (more than ``k``) they resemble one
    another and form a cluster of their own, whose neighbourhoods are pure whatever the window: the
    series is then no longer in conflict with its neighbours, only with its label.
    """
    if not 0.0 < conflict_width <= 0.35:
        raise ValueError(f"conflict_width must be in (0, 0.35], got {conflict_width}")
    rng = np.random.default_rng(seed)
    first = (round(0.10 * length), round(0.30 * length))
    second = (round(0.60 * length), round(0.60 * length) + max(4, round(conflict_width * length)))

    def patterns(region: tuple[int, int]) -> np.ndarray:
        size = region[1] - region[0]
        return 2.0 * np.stack([_motif(rng, size) for _ in range(n_classes)]) * _taper(size)

    first_patterns, second_patterns = patterns(first), patterns(second)
    y = np.repeat(np.arange(n_classes), n_per_class)
    hybrid = rng.random(len(y)) < hybrid_fraction
    shown_second = np.where(hybrid, (y + 1) % n_classes, y)

    X = rng.normal(0, noise, (len(y), length))
    X[:, first[0] : first[1]] += first_patterns[y]
    X[:, second[0] : second[1]] += second_patterns[shown_second]
    conflict = np.zeros(X.shape, dtype=bool)
    conflict[np.ix_(hybrid, np.arange(second[0], second[1]))] = True
    return ConflictData(_znormalize(X), y, hybrid, conflict)
