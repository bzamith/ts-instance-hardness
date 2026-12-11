r"""Multi-scale temporal local set cardinality (mTLSC).

LSC (Lorena et al., 2019) counts the instances of the class that are closer to a series than its
nearest enemy, a margin that varies continuously; kDN only counts neighbours of another class, in
steps of ``1/k``. On the benchmark the margin measures (LSC, N2) lead the classical ones, and the
windowed profile of kDN (TKDN, mTKDN) leads the temporal ones. mTLSC joins the two: at each
position the windows are compared by DTW, the LSC of the windows gives :math:`h_x(t, w)`, and the
scales are blended as in :class:`~tsihm.measures.temporal.MultiScaleTemporalKDN`:

.. math::
    mTLSC(x) = \frac{1}{|W|} \sum_{w \in W}
        \Big[ \alpha \max_t h_x(t, w) + (1 - \alpha) \bar{h}_x(w) \Big],
    \qquad
    h_x(t, w) = LSC\big(W_{t,w}(x)\big)

With a single window as long as the series, the profile is the plain DTW LSC. ``local_measure="n2"``
swaps the window score for N2, the other margin measure.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from ....distances import Metric
from ...classic import neighbors
from .multiscale_tkdn import MultiScaleProfile
from .temporal_kdn import windowed_profile

LocalMeasure = Literal["lsc", "n2"]
LOCAL_MEASURES = {"lsc": neighbors.lsc, "n2": neighbors.n2}


class MultiScaleTemporalLSC(MultiScaleProfile):
    """Dataset-level mTLSC, leave-one-out."""

    axis = "raw"

    def __init__(
        self,
        fractions: Sequence[float] = (0.05, 0.10, 0.20, 0.40),
        alpha: float = 0.5,
        local_measure: LocalMeasure = "lsc",
        distance: Metric = "dtw",
    ):
        super().__init__(fractions, alpha)
        if local_measure not in LOCAL_MEASURES:
            raise ValueError(
                f"local_measure must be one of {tuple(LOCAL_MEASURES)}, got {local_measure!r}"
            )
        self.local_measure = local_measure
        self.distance = distance
        stem = "mTLSC" if local_measure == "lsc" else "mTN2"
        self.name = stem if distance == "dtw" else f"{stem}_{distance}"

    def profile_at(self, X: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
        return windowed_profile(
            X, y, window, max(1, window // 2), LOCAL_MEASURES[self.local_measure], self.distance
        )
