r"""Symbolic vocabulary hardness (:math:`IH_{SAX\_VSM}`).

Dictionary classifiers (SAX-VSM, BOSS, WEASEL) read a series as a bag of symbolic words. Each series
is turned into word counts (sliding windows, z-normalised, reduced by PAA and discretised by SAX
with Gaussian breakpoints; consecutive repeats are dropped, the usual numerosity reduction) and
compared, by cosine, with the summed word profile of its own class and with that of all the others:

.. math::
    IH_{SAX\_VSM}(x) = \frac{\cos(\mathbf{w}_x, \bar{\mathbf{w}}_{opp})}
                            {\cos(\mathbf{w}_x, \bar{\mathbf{w}}_{same}) + \epsilon}

The own class excludes the series itself. Counts are damped by ``log(1 + count)`` and the ratio
is not capped: above 1, the series uses the vocabulary of other classes more than its own.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm

from ....distances import DistanceCache
from ...base import BaseTSMeasure

FLAT_STD = 1e-8


def sax_words(X: np.ndarray, window: int, word_length: int, alphabet: int) -> np.ndarray:
    """Word id of every window of every series, shape ``(n, n_windows)``."""
    windows = sliding_window_view(X, window, axis=1)
    std = windows.std(axis=-1, keepdims=True)
    z = (windows - windows.mean(axis=-1, keepdims=True)) / np.where(std > FLAT_STD, std, 1.0)

    paa = np.zeros((window, word_length))
    for segment, positions in enumerate(np.array_split(np.arange(window), word_length)):
        paa[positions, segment] = 1.0 / len(positions)
    symbols = np.searchsorted(norm.ppf(np.arange(1, alphabet) / alphabet), z @ paa)
    return symbols @ (alphabet ** np.arange(word_length))


def word_counts(X: np.ndarray, window: int, word_length: int, alphabet: int) -> np.ndarray:
    """Damped bag-of-patterns of each series, shape ``(n, alphabet ** word_length)``."""
    words = sax_words(X, window, word_length, alphabet)
    vocabulary = alphabet**word_length
    counts = np.zeros((len(X), vocabulary))
    for i, sequence in enumerate(words):
        kept = sequence[np.concatenate([[True], sequence[1:] != sequence[:-1]])]
        counts[i] = np.bincount(kept, minlength=vocabulary)
    return np.log1p(counts)


def _cosine(w: np.ndarray, profile: np.ndarray) -> np.ndarray:
    norm_product = np.linalg.norm(w, axis=1) * np.linalg.norm(profile, axis=1)
    return np.divide(
        (w * profile).sum(axis=1), norm_product, out=np.zeros(len(w)), where=norm_product > 0
    )


class SaxVocabularyHardness(BaseTSMeasure):
    """Dataset-level :math:`IH_{SAX\\_VSM}`, leave-one-out."""

    name = "SAX_VSM"
    axis = "transformed"

    def __init__(
        self,
        window_fraction: float = 0.25,
        word_length: int = 6,
        alphabet: int = 4,
        epsilon: float = 1e-8,
    ):
        self.window_fraction = window_fraction
        self.word_length = word_length
        self.alphabet = alphabet
        self.epsilon = epsilon

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        window = max(self.word_length, round(self.window_fraction * X.shape[1]))
        W = word_counts(X, window, self.word_length, self.alphabet)
        class_sum = np.stack([W[y == c].sum(axis=0) for c in range(int(y.max()) + 1)])
        same = class_sum[y] - W  # leave the series out of its own profile
        opposite = class_sum.sum(axis=0) - class_sum[y]
        return _cosine(W, opposite) / (_cosine(W, same) + self.epsilon)
