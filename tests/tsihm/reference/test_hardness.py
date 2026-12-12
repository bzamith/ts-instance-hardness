import numpy as np

from tsihm.reference import reference_hardness


def test_references_flag_the_flipped_labels(predictions, noisy_labels):
    _, y, flipped = noisy_labels
    for reference in reference_hardness(y, predictions).values():
        assert ((reference >= 0) & (reference <= 1)).all()
        assert reference[flipped].mean() > np.delete(reference, flipped).mean()


def test_reference_matches_the_definition(predictions, noisy_labels):
    _, y, _ = noisy_labels
    expected = 1 - predictions.values[:, np.arange(len(y)), y].mean(axis=0)
    np.testing.assert_allclose(reference_hardness(y, predictions)["probability"], expected)
