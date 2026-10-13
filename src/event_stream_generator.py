"""
Event stream generator (component 1, experiment side).

Turns a TRUE event into a time-stamped stream of short text reports (tweets, news
snippets, venue-feed lines) with controlled errors, so every experiment has ground
truth and can inject one specific kind of mistake.

Error grid used by the experiments (3 attributes x 3 sizes x 4 stream conditions):
  attribute  location | end_time | magnitude
  size       small | medium | large         (ERROR_SIZES below)
  condition  single        one wrong report early in the stream
             duplicated    one wrong report re-posted by `duplication_factor` dependent sources
             stale         the first `stale_share` of reports carry an old (now wrong) value
             contradictory every other report that mentions the attribute is wrong
Background noise: p_misinfo (random corruption per report), p_malicious (coordinated
wrong reports from fresh, non-duplicate sources - the adversarial extension).

Text comes from templates by default (parseable by the mock extractor). Set
GeneratorConfig(text_backend="claude") to have Claude write the reports instead
(see llm_backend.py).
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from contracts import ATTRS, SLOT_MIN, Event, Report, Zones, fmt_time, mag_bin

ERROR_SIZES = {
    "location":  {"small": 0.5, "medium": 1.0, "large": 2.0},    # miles from the true zone
    "end_time":  {"small": 30,  "medium": 60,  "large": 120},    # minutes, sign random
    "magnitude": {"small": 0.5, "medium": 2.0, "large": 4.0},    # multiplier on attendance
}
CONDITIONS = ("single", "duplicated", "stale", "contradictory")
ALL = frozenset(ATTRS)

# (template, attributes the template mentions)
TEMPLATES: Dict[str, List[Tuple[str, frozenset]]] = {
    "twitter": [
        ("just got to {venue} for the {type}, this place is packed", frozenset({"location"})),
        ("{type} at {venue} wraps up around {time}, expect a mob at the exits", frozenset({"location", "end_time"})),
        ("heard like {mag} people are at {venue} tonight", frozenset({"location", "magnitude"})),
        ("{venue} {type} lets out at {time}. good luck getting a cab", frozenset({"location", "end_time"})),
        ("crowd of {mag} at {venue}, {type} ends {time}", ALL),
        ("anyone else at the {type} at {venue}? ends {time} right?", frozenset({"location", "end_time"})),
        ("{mag} people leaving {venue} at {time} is going to be chaos", ALL),
    ],
    "news": [
        ("{mag} are expected at {venue} tonight for a {type}. The event is scheduled to end at {time}, organizers said.", ALL),
        ("A {type} at {venue} drew a crowd of roughly {mag}; the venue is expected to empty shortly after {time}.", ALL),
        ("Transit advisory: {type} at {venue} ending {time}; attendance estimated at {mag}.", ALL),
    ],
    "feed": [
        ("EVENT UPDATE | {type} | {venue} | est. attendance {mag} | end {time}", ALL),
        ("[venue feed] {venue}: {type} in progress, capacity {mag}, ends {time}", ALL),
    ],
    "trusted": [
        ("OFFICIAL: {type} at {venue}; confirmed end time {time}; ticketed attendance {mag}.", ALL),
    ],
}
SOURCE_POOL = {"twitter": 500, "news": 12, "feed": 5, "trusted": 1}


def load_bank(path) -> Dict[str, List[str]]:
    """Paraphrase bank: {template: [variant, ...]}; variants must keep the template's placeholders."""
    import json
    from llm_backend import valid_variant
    if not path:
        raise ValueError("text_backend='bank' needs bank_path")
    raw = json.loads(open(path).read())
    return {t: [v for v in vs if valid_variant(t, v)] for t, vs in raw.items()}


@dataclass
class ErrorSpec:
    attr: str
    size: str = "medium"
    condition: str = "single"

    def __str__(self) -> str:
        return f"{self.attr}/{self.size}/{self.condition}"


@dataclass
class GeneratorConfig:
    reports_per_step: int = 6                 # reports per 15-min step inside the scenario window
    pre_window_hours: float = 2.0             # reports also arrive this long before the window
    pre_window_share: float = 0.3             # share of reports that arrive before the window
    source_mix: Dict[str, float] = field(default_factory=lambda: {"twitter": 0.6, "news": 0.25, "feed": 0.15})
    p_misinfo: float = 0.0                    # background: random corruption per report
    p_malicious: float = 0.0                  # coordinated wrong reports (share of N), adversarial extension
    duplication_factor: int = 4               # copies in the "duplicated" condition
    stale_share: float = 0.4                  # share of early reports that are stale
    error_position: float = 0.25              # single/duplicated errors land in the first X of the stream
    n_trusted_per_verify: int = 2             # trusted reports returned per verification request
    text_backend: str = "template"            # "template" | "bank" | "ollama" | "vllm" | "claude"
    bank_path: str = ""                       # paraphrase bank JSON for text_backend="bank" (llm_pipeline.py paraphrase)


class EventStreamGenerator:
    def __init__(self, zones: Zones, config: Optional[GeneratorConfig] = None, seed: int = 0, backend=None):
        self.zones = zones
        self.cfg = config or GeneratorConfig()
        self.rng = np.random.default_rng(seed)
        self.backend = backend
        self.bank: Dict[str, List[str]] = {}
        if self.cfg.text_backend == "bank":
            self.bank = load_bank(self.cfg.bank_path)
        elif self.cfg.text_backend != "template" and backend is None:
            from llm_backend import make_backend
            self.backend = make_backend(self.cfg.text_backend)

    # ------------------------------------------------------------ helpers
    def corrupt(self, event: Event, attr: str, size: str) -> Event:
        """Return a copy of the event with ONE attribute wrong by the requested amount."""
        amount = ERROR_SIZES[attr][size]
        if attr == "location":
            new = self.zones.zone_at_distance(event.location, amount)
        elif attr == "end_time":
            sign = int(self.rng.choice([-1, 1]))
            new = event.end_time + pd.Timedelta(minutes=sign * amount)
        else:
            new = mag_bin(event.magnitude * amount)
        return event.with_values(**{attr: new})

    def _venue_text(self, zone_id: int) -> str:
        v = self.zones.zone_venue.get(int(zone_id))
        return v if v else f"the {self.zones.names[int(zone_id)]} area"

    def render(self, event: Event, source_type: str, require: Optional[Set[str]] = None) -> Tuple[str, frozenset]:
        """Text for one report plus the set of attributes it mentions."""
        options = [(t, m) for t, m in TEMPLATES[source_type] if not require or require <= m]
        tpl, mention = options[int(self.rng.integers(len(options)))]
        fields = dict(venue=self._venue_text(event.location), type=event.event_type,
                      time=fmt_time(event.end_time), mag=f"{event.magnitude:,}")
        if self.backend is not None:
            text = self.backend.write_report(event.describe(self.zones), source_type, set(mention), fields)
        else:
            variants = self.bank.get(tpl)
            if variants:                                   # paraphrase bank: same placeholders, varied wording
                tpl = variants[int(self.rng.integers(len(variants)))]
            text = tpl.format(**fields)
        return text, mention

    def _source(self, source_type: str) -> str:
        return f"{source_type}_{int(self.rng.integers(1, SOURCE_POOL[source_type] + 1))}"

    def _make(self, event: Event, source_type: str, ts: pd.Timestamp, require=None, corrupt_attr: str = "",
              ctype: str = "", source_id: Optional[str] = None) -> Report:
        text, mention = self.render(event, source_type, require)
        truth = {a: event.values()[a] for a in mention}
        return Report(-1, text, source_type, source_id or self._source(source_type), ts,
                      is_corrupt=bool(corrupt_attr), corruption_type=ctype, corrupted_attr=corrupt_attr, truth=truth)

    # ------------------------------------------------------------ API
    def generate(self, true_event: Event, start: pd.Timestamp, end: pd.Timestamp,
                 error_spec: Optional[ErrorSpec] = None) -> List[Report]:
        cfg, rng = self.cfg, self.rng
        n_steps = int((end - start) / pd.Timedelta(minutes=SLOT_MIN))
        N = n_steps * cfg.reports_per_step
        n_pre = int(round(N * cfg.pre_window_share))
        pre = start - pd.Timedelta(hours=cfg.pre_window_hours)
        ts = np.concatenate([
            pre.value + rng.random(n_pre) * (start - pre).value,
            start.value + rng.random(N - n_pre) * (end - start).value,
        ])
        ts = np.sort(ts).astype("datetime64[ns]")
        times = [pd.Timestamp(t).floor("min") for t in ts]
        types = list(cfg.source_mix); probs = np.array([cfg.source_mix[t] for t in types]); probs /= probs.sum()
        reports = [self._make(true_event, types[int(rng.choice(len(types), p=probs))], t) for t in times]

        if error_spec is not None:
            wrong = self.corrupt(true_event, error_spec.attr, error_spec.size)
            a, cond = error_spec.attr, error_spec.condition
            early = max(1, int(N * cfg.error_position))
            if cond == "single":
                i = int(rng.integers(early))
                reports[i] = self._make(wrong, reports[i].source_type, reports[i].timestamp, {a}, a, "single")
            elif cond == "duplicated":
                i = int(rng.integers(early))
                base = self._make(wrong, "twitter", reports[i].timestamp, {a}, a, "duplicated")
                reports[i] = base
                for k in range(cfg.duplication_factor - 1):
                    t = base.timestamp + pd.Timedelta(minutes=int(rng.integers(1, 12)))
                    reports.append(Report(-1, f"RT @{base.source_id}: {base.text}", "twitter", self._source("twitter"),
                                          t, True, "duplicated", a, dict(base.truth)))
            elif cond == "stale":
                n_stale = int(round(N * cfg.stale_share))
                for i in range(n_stale):
                    reports[i] = self._make(wrong, reports[i].source_type, reports[i].timestamp, {a}, a, "stale")
            elif cond == "contradictory":
                flip = True
                for i, r in enumerate(reports):
                    if a in r.truth:
                        if flip:
                            reports[i] = self._make(wrong, r.source_type, r.timestamp, {a}, a, "contradictory")
                        flip = not flip
            else:
                raise ValueError(f"unknown condition {cond}")

        # background misinformation: random attribute, random size
        if cfg.p_misinfo > 0:
            for i, r in enumerate(reports):
                if not r.is_corrupt and rng.random() < cfg.p_misinfo:
                    a = ATTRS[int(rng.integers(3))]; size = ("small", "medium", "large")[int(rng.integers(3))]
                    reports[i] = self._make(self.corrupt(true_event, a, size), r.source_type, r.timestamp, {a}, a, "misinfo")
        # coordinated malicious reports: same wrong value, fresh sources, no duplicate text
        if cfg.p_malicious > 0:
            a = error_spec.attr if error_spec else ATTRS[int(rng.integers(3))]
            wrong = self.corrupt(true_event, a, "large")
            for k in range(int(round(N * cfg.p_malicious))):
                t = pd.Timestamp(start.value + rng.random() * (end - start).value).floor("min")
                reports.append(self._make(wrong, "twitter", t, {a}, a, "malicious", source_id=f"twitter_bot{k}"))

        reports.sort(key=lambda r: r.timestamp)
        for i, r in enumerate(reports):
            r.report_id = i
        return reports

    def trusted_reports(self, true_event: Event, attr: str, now: pd.Timestamp, n: Optional[int] = None) -> List[Report]:
        """The verification channel: n reports from a trusted source that state the TRUE value of attr."""
        n = n or self.cfg.n_trusted_per_verify
        return [self._make(true_event, "trusted", now, {attr}, source_id="trusted_official") for _ in range(n)]


if __name__ == "__main__":
    zones = Zones()
    ev = Event("demo", "concert", 186, pd.Timestamp("2026-03-10 19:30"), 1500)
    gen = EventStreamGenerator(zones, seed=1)
    for spec in (None, ErrorSpec("location", "medium", "duplicated"), ErrorSpec("end_time", "large", "contradictory")):
        reps = gen.generate(ev, pd.Timestamp("2026-03-10 18:00"), pd.Timestamp("2026-03-10 21:00"), spec)
        nc = sum(r.is_corrupt for r in reps)
        print(f"\n== error {spec}: {len(reps)} reports, {nc} corrupt")
        for r in reps[:4] + [r for r in reps if r.is_corrupt][:3]:
            print(f"  {r.timestamp:%H:%M} {r.source_type:8s} {'WRONG' if r.is_corrupt else 'ok   '} {r.text}")
    print("\ntrusted:", gen.trusted_reports(ev, "location", pd.Timestamp("2026-03-10 18:30"))[0].text)
