"""
Demand predictor (component 4): historical baseline + event-driven adjustment.

  demand(t) = baseline[weekday, slot-of-day] + P(exists) * event_effect(location, end_time, magnitude, t)

The event effect is an explicit function of the three attributes so that the
controller can ask "what would demand be if the location were zone B instead?".
Deterministic given its inputs; uncertainty is handled by the controller.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
from contracts import ATTRS, PROC, SLOT_MIN, Event, Zones


class DemandPredictor:
    def __init__(self, zones: Zones, month: str = "2026-03", taxi_share: float = 0.15,
                 temporal_kernel: Sequence[float] = (0.45, 0.35, 0.20),
                 spatial_spread: float = 0.3, n_neighbors: int = 3):
        """
        taxi_share:      fraction of attendees who leave by taxi (fit with fit_taxi_share)
        temporal_kernel: share of those pickups in the 1st, 2nd, 3rd 15-min step after end_time
        spatial_spread:  share of the venue's pickups that spill into the n nearest zones
        """
        self.zones = zones
        self.taxi_share = float(taxi_share)
        self.kernel = np.asarray(temporal_kernel, dtype=float)
        self.spread = float(spatial_spread)
        self.n_neighbors = int(n_neighbors)
        d = np.load(PROC / f"demand_{month}.npz")
        self.counts = d["counts"].astype(float)              # [slot, zone]
        self.slots = pd.to_datetime(d["slots"])
        self.slot_index = {ts: i for i, ts in enumerate(self.slots)}
        self.table = self._build_baseline()                   # [7, 96, Z]

    def _build_baseline(self) -> np.ndarray:
        wd = self.slots.weekday.to_numpy(); sod = (self.slots.hour * 4 + self.slots.minute // SLOT_MIN).to_numpy()
        table = np.zeros((7, 24 * 60 // SLOT_MIN, self.zones.Z))
        for w in range(7):
            for s in range(table.shape[1]):
                m = (wd == w) & (sod == s)
                if m.any():
                    table[w, s] = np.median(self.counts[m], axis=0)   # median: robust to event spikes
        return table

    # ------------------------------------------------------------ pieces
    def baseline(self, t: pd.Timestamp) -> np.ndarray:
        return self.table[t.weekday(), t.hour * 4 + t.minute // SLOT_MIN].copy()

    def event_effect(self, values: Dict[str, Any], t: pd.Timestamp) -> np.ndarray:
        """Extra pickups per zone in step t caused by an event with these attribute values."""
        vec = np.zeros(self.zones.Z)
        loc, end, mag = values.get("location"), values.get("end_time"), values.get("magnitude")
        if loc is None or end is None or mag is None:
            return vec
        k = int(np.floor((t - end) / pd.Timedelta(minutes=SLOT_MIN)))
        if k < 0 or k >= len(self.kernel):
            return vec
        total = float(mag) * self.taxi_share * self.kernel[k]
        vec[self.zones.idx(loc)] += (1.0 - self.spread) * total
        nbs = self.zones.neighbors(loc, self.n_neighbors)
        for nb in nbs:
            vec[self.zones.idx(nb)] += self.spread * total / len(nbs)
        return vec

    # ------------------------------------------------------------ API
    def predict(self, values: Dict[str, Any], t: pd.Timestamp, exists: float = 1.0) -> np.ndarray:
        return self.baseline(t) + float(exists) * self.event_effect(values, t)

    def predict_batch(self, values_list: List[Dict[str, Any]], t: pd.Timestamp, exists: float = 1.0) -> List[np.ndarray]:
        base = self.baseline(t)
        return [base + float(exists) * self.event_effect(v, t) for v in values_list]

    def historical(self, t: pd.Timestamp) -> Optional[np.ndarray]:
        """Actual pickups recorded in that slot (for fitting / replay), or None if outside the month."""
        i = self.slot_index.get(pd.Timestamp(t))
        return None if i is None else self.counts[i].copy()

    def fit_taxi_share(self, event: Event) -> float:
        """Excess pickups over baseline at the venue + neighbours in the steps after a KNOWN event,
        divided by attendance. Use on a real March/April event to calibrate taxi_share."""
        zs = [event.location] + self.zones.neighbors(event.location, self.n_neighbors)
        idx = [self.zones.idx(z) for z in zs]
        excess = 0.0
        for k in range(len(self.kernel)):
            t = event.end_time + pd.Timedelta(minutes=SLOT_MIN * k)
            h = self.historical(t)
            if h is None:
                continue
            excess += max(0.0, (h[idx] - self.baseline(t)[idx]).sum())
        return excess / float(event.magnitude)


if __name__ == "__main__":
    zones = Zones()
    dp = DemandPredictor(zones)
    t = pd.Timestamp("2026-03-10 19:30")
    ev = Event("demo", "concert", location=186, end_time=t, magnitude=1500)
    base = dp.baseline(t)
    eff = dp.event_effect(ev.values(), t)
    print(f"baseline {t}: total {base.sum():.0f} pickups; at MSG zone {base[zones.idx(186)]:.0f}")
    print(f"event effect step 0: total {eff.sum():.0f}, at MSG {eff[zones.idx(186)]:.0f}, "
          f"neighbours {[zones.names[z] for z in zones.neighbors(186, 3)]}")
    alt = dp.event_effect(ev.with_values(location=100).values(), t)
    print(f"counterfactual location=Garment District: MSG {alt[zones.idx(186)]:.0f}, Garment {alt[zones.idx(100)]:.0f}")
    hist = dp.historical(t)
    print(f"historical that slot: total {hist.sum():.0f}, at MSG {hist[zones.idx(186)]:.0f}")
