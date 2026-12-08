import numpy as np

from helpers import flipped_vs_rest
from tsihm.measures.temporal import SaxVocabularyHardness
from tsihm.measures.temporal.feature.sax_vsm import sax_words


def test_sax_words_are_invariant_to_amplitude_and_offset():
    x = np.sin(np.linspace(0, 12, 80))[None]
    np.testing.assert_array_equal(sax_words(x, 20, 4, 4), sax_words(5 * x + 3, 20, 4, 4))
    assert sax_words(x, 20, 4, 4).max() < 4**4


def test_sax_vsm_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(SaxVocabularyHardness().score(X, y), y, flipped)
    assert hard > easy and hard > 1.0
