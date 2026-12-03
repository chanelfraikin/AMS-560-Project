"""Pure model interface: replace predict(features) with trained-model inference.

Return a nonnegative finite N x N array of expected OD request counts over
features.resolution_seconds. Rows/columns follow features.zone_ids. The adapter
applies op_forecast_scale and integrates these counts over query intervals.
Only observed history is supplied; no future demand database is exposed.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ForecastFeatures:
    zone_ids: tuple
    as_of: float
    lookback_seconds: float
    resolution_seconds: float
    observed_od_counts: np.ndarray


class DummyPersistenceModel:
    """Repeat observed OD rates, falling back to a supplied prior or zeros.

    prior_od_counts must use the same resolution and demand scale as the desired
    raw model output. This model is not trained and does not predict trip times.
    """
    def __init__(self, prior_od_counts=None):
        self.prior_od_counts = prior_od_counts

    def predict(self, features):
        if features.observed_od_counts.sum() > 0:
            return (features.observed_od_counts * features.resolution_seconds /
                    features.lookback_seconds)
        if self.prior_od_counts is not None:
            return self.prior_od_counts.copy()
        return np.zeros_like(features.observed_od_counts, dtype=float)
