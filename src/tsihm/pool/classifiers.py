"""The pool of time series classifiers that defines empirical hardness.

Hardness is read off how badly a pool fails on an instance, so the members must differ in what
they look at. The pool spans the main families of time series classification (Bagnall et al.,
2017) and the taxonomy of Middlehurst et al. (2024): distance, dictionary, shapelet, feature,
interval, convolution, deep learning and hybrid.
"""

from __future__ import annotations

from aeon.classification.convolution_based import RocketClassifier
from aeon.classification.dictionary_based import BOSSEnsemble
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from aeon.classification.feature_based import Catch22Classifier
from aeon.classification.hybrid import HIVECOTEV2
from aeon.classification.interval_based import TimeSeriesForestClassifier
from aeon.classification.shapelet_based import RDSTClassifier
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from .deep import FCNClassifier

PoolMember = tuple[str, BaseEstimator]

#: Sakoe-Chiba radius of the kNN-DTW member, as a fraction of the series length. The best window on
#: the UCR archive is almost always below 15%, so 20% costs little accuracy and about 2.5x less time.
DTW_WINDOW = 0.2


def _probabilistic_head() -> LogisticRegression:
    """Final estimator with real class probabilities.

    The default head of ROCKET and RDST is a ridge classifier, which has no ``predict_proba``;
    aeon then returns a one-hot vector, and the hardness reference built from it would be the
    error rate in disguise.
    """
    return LogisticRegression(max_iter=1000)


def calibrated(estimator: BaseEstimator) -> CalibratedClassifierCV:
    """Platt scaling fitted on 3-fold predictions of the training data.

    Members of different families report probabilities on different scales: forests are
    under-confident, logistic heads on thousands of convolutional features over-confident. Averaging
    them as they are lets the most extreme member decide. The calibrator is fitted inside each outer
    training fold, so the held-out instance never touches it. Sigmoid, not isotonic: the smallest
    datasets have a few dozen series, too few for a step function. ``ensemble=False`` refits the
    member once on the whole training fold instead of keeping three.
    """
    return CalibratedClassifierCV(estimator, method="sigmoid", cv=3, ensemble=False)


def _members(raw: list[PoolMember], calibrate: bool) -> list[PoolMember]:
    return [(name, calibrated(model) if calibrate else model) for name, model in raw]


def _hive_cote(random_state: int, n_jobs: int) -> HIVECOTEV2:
    return HIVECOTEV2(
        stc_params={"n_shapelet_samples": 1000, "max_shapelets": 20, "batch_size": 200},
        drcif_params={"n_estimators": 30},
        arsenal_params={"n_kernels": 100, "n_estimators": 5},
        tde_params={
            "n_parameter_samples": 30,
            "max_ensemble_size": 10,
            "randomly_selected_params": 10,
        },
        random_state=random_state,
        n_jobs=n_jobs,
    )


def default_pool(
    random_state: int = 0, n_jobs: int = 1, calibrate: bool = True
) -> list[PoolMember]:
    """Eight classifiers, one per family, with calibrated class probabilities (``calibrate=False`` for raw).

    The reference ``probability`` is only worth more than ``error`` if the members say how sure they
    are. kNN is distance-weighted, ROCKET and RDST end in a logistic regression, TSF and Catch22 are
    forests, BOSS (at most 100 members, windows up to half the series) reports the vote of its ensemble (graded, but coarse), the FCN is a softmax network
    and HIVE-COTE 2 combines its modules' probabilities. HIVE-COTE 2 runs with far fewer shapelets,
    trees, kernels and parameter samples than its defaults: it trains ``cv * 4`` times per dataset.

    Hyperparameters are otherwise the library defaults. Tuning each member by inner
    cross-validation is more rigorous; the pool is a parameter of
    :func:`~tsihm.pool.cross_val_pool_probabilities`, so a tuned one needs no change elsewhere.
    """
    return _members(
        [
            (
                "knn_dtw",
                KNeighborsTimeSeriesClassifier(
                    distance="dtw",
                    distance_params={"window": DTW_WINDOW},
                    n_neighbors=5,
                    weights="distance",
                    n_jobs=n_jobs,
                ),
            ),
            (
                "rocket",
                RocketClassifier(
                    n_kernels=2000,
                    estimator=_probabilistic_head(),
                    random_state=random_state,
                    n_jobs=n_jobs,
                ),
            ),
            ("tsf", TimeSeriesForestClassifier(random_state=random_state, n_jobs=n_jobs)),
            ("catch22", Catch22Classifier(random_state=random_state, n_jobs=n_jobs)),
            (
                "rdst",
                RDSTClassifier(
                    estimator=_probabilistic_head(), random_state=random_state, n_jobs=n_jobs
                ),
            ),
            (
                "boss",
                BOSSEnsemble(
                    max_ensemble_size=100,
                    max_win_len_prop=0.5,
                    random_state=random_state,
                    n_jobs=n_jobs,
                ),
            ),
            ("fcn", FCNClassifier(random_state=random_state)),
            ("hc2", _hive_cote(random_state, n_jobs)),
        ],
        calibrate,
    )


def fast_pool(random_state: int = 0, calibrate: bool = True) -> list[PoolMember]:
    """Three cheap members, for tests and smoke runs."""
    return _members(
        [
            (
                "knn_dtw",
                KNeighborsTimeSeriesClassifier(distance="dtw", n_neighbors=3, weights="distance"),
            ),
            (
                "rocket",
                RocketClassifier(
                    n_kernels=200, estimator=_probabilistic_head(), random_state=random_state
                ),
            ),
            ("catch22", Catch22Classifier(random_state=random_state)),
        ],
        calibrate,
    )
