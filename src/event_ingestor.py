"""
Event ingestor + event state predictor (component 3).

ingest()      report text -> structured Claim per report (mock regex extractor by default,
              Claude extractor optional) with an independence weight (duplicates and
              repeat sources count less)
get_belief()  per-attribute probability distributions from the accumulated claims:
                weight(claim) = source_reliability x independence x recency_decay
                P(v) = (alpha + sum weights for v) / (alpha * |candidates| + sum all weights)
              candidates = observed values (+ nearby alternatives with prior mass only,
              so the controller always has something to test)
              P(exists) = 1 - exp(-total weight / exists_scale)
verify()      answers a controller request for ONE attribute by pulling reports from the
              trusted channel and updating the belief
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from contracts import ATTRS, SLOT_MIN, Belief, Claim, Report, Zones, mag_bin, round_slot


@dataclass
class IngestorConfig:
    source_reliability: Dict[str, float] = field(default_factory=lambda: {
        "twitter": 0.55, "news": 0.85, "feed": 0.90, "trusted": 0.98})
    recency_half_life_min: float = 90.0     # a claim's weight halves every 90 minutes
    dup_similarity: float = 0.7             # Jaccard token overlap above this = dependent report
    dup_discount: float = 0.2               # weight multiplier for dependent reports
    same_source_discount: float = 0.5       # weight multiplier for a source we already heard from
    prior_alpha: float = 0.5                # Dirichlet-style prior mass per candidate value
    exists_scale: float = 2.0
    expand_candidates: bool = True          # add neighbouring values with prior mass only
    extractor: str = "mock"                 # "mock" | "ollama" | "vllm" | "claude" (live model) ; or pass an extractor object


class MockExtractor:
    """Regex + gazetteer extraction. Works on the template text; swap for ClaudeExtractor on real text."""
    TIME = re.compile(r"\b(\d{1,2}):(\d{2})\s*(AM|PM)\b", re.I)
    NUM = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d{3,6})(k)?\b", re.I)

    def __init__(self, zones: Zones):
        names = [(v, z) for v, z in zones.venue_zone.items()] + [(n, z) for z, n in zones.names.items()]
        self.gazetteer = sorted(names, key=lambda kv: -len(kv[0]))     # longest match first
        self.zones = zones

    def __call__(self, r: Report) -> Claim:
        low = r.text.lower()
        loc = next((z for name, z in self.gazetteer if name.lower() in low), None)
        end = None
        m = self.TIME.search(r.text)
        if m:
            h, mi = int(m.group(1)) % 12, int(m.group(2))
            if m.group(3).upper() == "PM":
                h += 12
            end = round_slot(r.timestamp.normalize() + pd.Timedelta(hours=h, minutes=mi))
        mag = None
        for n, k in self.NUM.findall(self.TIME.sub(" ", r.text)):
            v = int(n.replace(",", "")) * (1000 if k else 1)
            if v >= 100:
                mag = mag_bin(v); break
        return Claim(r.report_id, "evt", loc, end, mag, r.source_type, r.source_id, r.timestamp, r.text)


class ClaimCache:
    """JSON file of raw model outputs keyed by a hash of the message text, so each unique message is
    extracted once (on a GPU node, through an API, ...) and every grid run reads the result for free."""

    def __init__(self, path):
        self.path = Path(path)
        self.data: Dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.hits = self.misses = 0

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()

    def get(self, text: str) -> Optional[dict]:
        out = self.data.get(self.key(text))
        self.hits += out is not None; self.misses += out is None
        return out

    def put(self, text: str, out: dict) -> None:
        self.data[self.key(text)] = out

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=0, sort_keys=True))
        tmp.replace(self.path)

    def __len__(self) -> int:
        return len(self.data)


TIME_RE = re.compile(r"(\d{1,2}):(\d{2})\s*(AM|PM)?", re.I)


def parse_clock(value) -> Optional[Tuple[int, int]]:
    """'19:30' / '7:30 PM' / '07:30' -> (hour, minute) or None."""
    if not value:
        return None
    m = TIME_RE.search(str(value))
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if m.group(3):
        h = h % 12 + (12 if m.group(3).upper() == "PM" else 0)
    return (h, mi) if 0 <= h < 24 and 0 <= mi < 60 else None


class LLMExtractor:
    """Turns a backend's JSON output ({location_name, end_time, magnitude, event_type}) into a Claim.
    Order of preference per report: cache -> live backend -> regex fallback (counted in n_fallback)."""

    def __init__(self, zones: Zones, backend=None, cache: Optional[ClaimCache] = None, fallback: bool = True):
        self.zones, self.backend, self.cache = zones, backend, cache
        self.fallback = MockExtractor(zones) if fallback else None
        self.name_to_zone = {**{v.lower(): z for v, z in zones.venue_zone.items()}, **{n.lower(): z for z, n in zones.names.items()}}
        self.known_names = list(zones.venue_zone) + list(zones.names.values())
        self.n_fallback = self.n_live = 0

    def map_location(self, name) -> Optional[int]:
        if not name:
            return None
        low = str(name).lower().strip()
        if low in self.name_to_zone:
            return self.name_to_zone[low]
        hits = [z for n, z in self.name_to_zone.items() if n in low or low in n]
        return hits[0] if len(hits) == 1 else None

    def to_claim(self, r: Report, out: dict) -> Claim:
        hm = parse_clock(out.get("end_time"))
        end = round_slot(r.timestamp.normalize() + pd.Timedelta(hours=hm[0], minutes=hm[1])) if hm else None
        mag = out.get("magnitude")
        mag = mag_bin(mag) if isinstance(mag, (int, float)) and mag >= 100 else None
        return Claim(r.report_id, "evt", self.map_location(out.get("location_name")), end, mag,
                     r.source_type, r.source_id, r.timestamp, r.text)

    def __call__(self, r: Report) -> Claim:
        out = self.cache.get(r.text) if self.cache is not None else None
        if out is None and self.backend is not None:
            out = self.backend.extract(r.text, self.known_names); self.n_live += 1
            if self.cache is not None:
                self.cache.put(r.text, out)
        if out is None:
            if self.fallback is None:
                raise RuntimeError("message not in cache and no backend / fallback configured")
            self.n_fallback += 1
            return self.fallback(r)
        return self.to_claim(r, out)


class ClaudeExtractor(LLMExtractor):
    """LLM extraction through the Anthropic API (see llm_backend.py)."""

    def __init__(self, zones: Zones, backend=None, cache=None):
        if backend is None:
            from llm_backend import ClaudeBackend
            backend = ClaudeBackend()
        super().__init__(zones, backend, cache)


class EventIngestor:
    def __init__(self, zones: Zones, config: Optional[IngestorConfig] = None,
                 trusted_channel: Optional[Callable[[str, pd.Timestamp], List[Report]]] = None, extractor=None):
        self.zones = zones
        self.cfg = config or IngestorConfig()
        self.trusted_channel = trusted_channel
        if extractor is not None:
            self.extract = extractor
        elif self.cfg.extractor == "mock":
            self.extract = MockExtractor(zones)
        else:
            from llm_backend import make_backend
            self.extract = LLMExtractor(zones, make_backend(self.cfg.extractor))
        self.claims: List[Claim] = []
        self._tokens: List[Set[str]] = []
        self._sources: Set[str] = set()
        self.n_verifications = 0
        self.verify_log: List[dict] = []

    # ------------------------------------------------------------ ingest
    def _independence(self, text: str, source_id: str) -> float:
        toks = set(re.findall(r"[a-z0-9]+", text.lower()))
        best = 0.0
        for prev in self._tokens:
            inter = len(toks & prev)
            if inter:
                best = max(best, inter / len(toks | prev))
        w = self.cfg.dup_discount if best >= self.cfg.dup_similarity else 1.0
        if source_id in self._sources:
            w *= self.cfg.same_source_discount
        self._tokens.append(toks); self._sources.add(source_id)
        return w

    def ingest(self, reports: List[Report]) -> List[Claim]:
        new = []
        for r in reports:
            c = self.extract(r)
            if c.location is None and c.end_time is None and c.magnitude is None:
                continue
            c.independence = self._independence(r.text, r.source_id)
            self.claims.append(c); new.append(c)
        return new

    # ------------------------------------------------------------ belief
    def _weight(self, c: Claim, now: pd.Timestamp) -> float:
        age_min = max(0.0, (now - c.timestamp).total_seconds() / 60.0)
        decay = 0.5 ** (age_min / self.cfg.recency_half_life_min)
        return self.cfg.source_reliability.get(c.source_type, 0.5) * c.independence * decay

    def _expand(self, attr: str, v: Any) -> List[Any]:
        if attr == "location":
            return self.zones.neighbors(v, 3)
        if attr == "end_time":
            return [v + pd.Timedelta(minutes=d) for d in (-2 * SLOT_MIN, -SLOT_MIN, SLOT_MIN, 2 * SLOT_MIN)]
        return [mag_bin(v * 0.5), mag_bin(v * 2.0)]

    def get_belief(self, now: pd.Timestamp) -> Belief:
        b = Belief("evt")
        total = 0.0
        weights = {a: defaultdict(float) for a in ATTRS}
        for c in self.claims:
            w = self._weight(c, now); total += w
            for a in ATTRS:
                v = c.get(a)
                if v is not None:
                    weights[a][v] += w
        for a in ATTRS:
            wa = weights[a]
            if not wa:
                continue
            cands = dict(wa)
            if self.cfg.expand_candidates:
                top = max(wa.items(), key=lambda kv: kv[1])[0]
                for alt in self._expand(a, top):
                    cands.setdefault(alt, 0.0)
            denom = self.cfg.prior_alpha * len(cands) + sum(cands.values())
            setattr(b, a, {v: (self.cfg.prior_alpha + w) / denom for v, w in cands.items()})
        b.exists = 1.0 - math.exp(-total / self.cfg.exists_scale)
        return b

    # ------------------------------------------------------------ verification
    def verify(self, attr: str, now: pd.Timestamp) -> Belief:
        """Controller asked for more evidence on `attr`: pull from the trusted channel and update."""
        if self.trusted_channel is None:
            raise RuntimeError("no trusted channel wired to the ingestor")
        reports = self.trusted_channel(attr, now)
        self.ingest(reports)
        self.n_verifications += 1
        self.verify_log.append(dict(time=now, attr=attr, n_reports=len(reports)))
        return self.get_belief(now)


if __name__ == "__main__":
    from event_stream_generator import ErrorSpec, EventStreamGenerator
    from contracts import Event, fmt_time
    zones = Zones()
    ev = Event("demo", "concert", 186, pd.Timestamp("2026-03-10 19:30"), 1500)
    gen = EventStreamGenerator(zones, seed=1)
    start, end = pd.Timestamp("2026-03-10 18:00"), pd.Timestamp("2026-03-10 21:00")
    for spec in (None, ErrorSpec("location", "medium", "duplicated"), ErrorSpec("location", "medium", "contradictory")):
        reps = gen.generate(ev, start, end, spec)
        ing = EventIngestor(zones, trusted_channel=lambda attr, now: gen.trusted_reports(ev, attr, now))
        claims = ing.ingest(reps)
        ok = sum(all(c.get(a) == r.truth.get(a) for a in r.truth) for c, r in zip(claims, [x for x in reps if True][:0] or [next(x for x in reps if x.report_id == c.report_id) for c in claims]))
        b = ing.get_belief(start)
        mv = b.map_values()
        print(f"\n== {spec}: {len(claims)} claims from {len(reps)} reports; extraction exact on {ok}/{len(claims)}")
        print(f"  belief at {start:%H:%M}: exists {b.exists:.2f} | location {zones.label(mv['location'])} "
              f"P={b.location[mv['location']]:.2f} (H={b.entropy('location'):.2f}) | end {fmt_time(mv['end_time'])} "
              f"P={b.end_time[mv['end_time']]:.2f} | mag {mv['magnitude']} P={b.magnitude[mv['magnitude']]:.2f}")
        b2 = ing.verify("location", start)
        mv2 = b2.map_values()
        print(f"  after verify(location): {zones.label(mv2['location'])} P={b2.location[mv2['location']]:.2f}")
