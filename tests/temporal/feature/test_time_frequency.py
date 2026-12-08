import numpy as np
import pytest

from helpers import flipped_vs_rest
from tsihm.measures.temporal import (
    TimeFrequencyOverlap,
    time_frequency_overlap,
)


def test_tfo_is_zero_against_itself_and_grows_with_a_different_spectrum():
    t = np.linspace(0, 1, 64)
    slow, fast = np.sin(2 * np.pi * 2 * t), np.sin(2 * np.pi * 12 * t)
    assert time_frequency_overlap(slow, slow[None]) == pytest.approx(0.0, abs=1e-9)
    assert time_frequency_overlap(slow, fast[None]) > 0.3


def test_tfo_own_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(TimeFrequencyOverlap().score(X, y), y, flipped)
    assert hard > easy


def test_tfo_other_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(TimeFrequencyOverlap(against="other").score(X, y), y, flipped)
    assert hard > easy
