import pytest

from tsihm.evaluation import spearman_against_reference
from tsihm.measures import HardnessEvaluator, default_measures
from tsihm.measures.base import BaseTSMeasure
from tsihm.measures.temporal import DistanceDisagreement
from tsihm.reference import reference_hardness


def test_full_pipeline_recovers_the_reference_ranking(noisy_labels, predictions):
    X, y, _ = noisy_labels
    evaluator = HardnessEvaluator(default_measures(0))
    measures = evaluator.compute(X, y)
    assert measures.shape == (len(y), len(default_measures(0)))
    assert set(evaluator.timings) == set(measures.columns)
    rho = spearman_against_reference(measures, reference_hardness(y, predictions)["probability"])
    assert rho["kDN_dtw"] > 0.3 and rho["TKDN"] > 0.3


def test_evaluator_rejects_duplicate_names():
    with pytest.raises(ValueError, match="unique"):
        HardnessEvaluator([DistanceDisagreement(), DistanceDisagreement()])


def test_evaluator_can_degrade_a_failing_measure_to_nan(clean):
    class Broken(BaseTSMeasure):
        name, axis = "broken", "raw"

        def score(self, X, y, cache=None):
            raise RuntimeError("boom")

    X, y = clean
    with pytest.raises(Exception, match="boom"):
        HardnessEvaluator([Broken()]).compute(X, y)
    assert HardnessEvaluator([Broken()], on_error="nan").compute(X, y)["broken"].isna().all()
