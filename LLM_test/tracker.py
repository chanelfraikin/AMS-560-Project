"""Event tracker: matches each extracted report to a tracked event and keeps a belief per attribute.

Plain Python, no model calls, so the same reports always give the same beliefs.

Belief for one attribute of one event at time `now`:
    weight of a report = source reliability x model confidence x decay(age) x copy discount
    P(value)   = weight on that value / (prior + total weight)
    P(unknown) = prior / (prior + total weight)
    confidence = P(most likely value)
A report only adds evidence to the attributes it states, so "MSG is packed" raises the location
belief and leaves end time and attendance exactly as they were.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import config
from extractor import ATTRS, Extraction, Report

STOPWORDS = {"the", "a", "an", "at", "of", "and", "vs", "v", "in", "on", "for", "tonight", "live", "show"}


def _tokens(text: str) -> frozenset:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", re.sub(r"https?://\S+|@\w+|^rt\b", " ", text.lower()))
                     if w not in STOPWORDS)


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def same_value(attr: str, a: Any, b: Any) -> bool:
    if attr == "location":
        return a == b
    if attr == "end_time":
        return abs((a - b).total_seconds()) <= config.TIME_TOLERANCE_MIN * 60
    return abs(math.log(a / b)) <= math.log1p(config.MAG_TOLERANCE)


@dataclass
class Evidence:
    report_id: str
    source_type: str
    source_id: str
    timestamp: datetime
    attr: str
    value: Any
    base_weight: float          # reliability x model confidence (x ambiguity penalty)
    tokens: frozenset


@dataclass
class AttrBelief:
    value: Any                  # most likely value (None if nothing reported)
    confidence: float           # probability of that value
    p_unknown: float
    distribution: List[Tuple[Any, float]]
    weight: float               # total effective evidence weight
    n_reports: int

    def show(self, attr: str) -> str:
        if self.value is None:
            return "unknown"
        v = self.value.strftime("%H:%M") if attr == "end_time" else (f"{self.value:,}" if attr == "magnitude" else self.value)
        return f"{v} ({self.confidence:.0%})"


@dataclass
class TrackedEvent:
    event_id: str
    created: datetime
    last_seen: datetime
    evidence: List[Evidence] = field(default_factory=list)
    report_ids: List[str] = field(default_factory=list)
    types: Counter = field(default_factory=Counter)
    names: Counter = field(default_factory=Counter)

    @property
    def event_type(self) -> Optional[str]:
        return self.types.most_common(1)[0][0] if self.types else None

    @property
    def event_name(self) -> Optional[str]:
        return self.names.most_common(1)[0][0] if self.names else None

    # ------------------------------------------------------------ beliefs
    def _weights(self, attr: str, now: datetime) -> List[Tuple[Evidence, float]]:
        ev = [e for e in self.evidence if e.attr == attr and e.timestamp <= now]
        # Copies: same account, or near-identical wording. Each group of k counts as 1 + 0.2 (k - 1) reports.
        parent = list(range(len(ev)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for i in range(len(ev)):
            for j in range(i + 1, len(ev)):
                if (ev[i].source_id and ev[i].source_id == ev[j].source_id) or \
                        _jaccard(ev[i].tokens, ev[j].tokens) >= config.COPY_SIMILARITY:
                    parent[find(i)] = find(j)
        size = Counter(find(i) for i in range(len(ev)))
        out = []
        for i, e in enumerate(ev):
            k = size[find(i)]
            copy = (1 + config.COPY_EXTRA_WEIGHT * (k - 1)) / k
            age_min = max(0.0, (now - e.timestamp).total_seconds() / 60)
            decay = 0.5 ** (age_min / config.HALF_LIFE_MIN)
            out.append((e, e.base_weight * copy * decay))
        return out

    def belief(self, attr: str, now: datetime) -> AttrBelief:
        weighted = self._weights(attr, now)
        # Group claims that agree (same place, end times within 15 min, attendance within 15%).
        clusters: List[List[Tuple[Evidence, float]]] = []
        for item in sorted(weighted, key=lambda x: x[0].value):
            if clusters and same_value(attr, clusters[-1][0][0].value, item[0].value):
                clusters[-1].append(item)
            else:
                clusters.append([item])
        total = sum(w for _, w in weighted)
        denom = config.PRIOR_UNKNOWN_WEIGHT + total
        dist = []
        for c in clusters:
            w = sum(x for _, x in c)
            dist.append((self._representative(attr, c), w / denom))
        dist.sort(key=lambda t: -t[1])
        top = dist[0] if dist else (None, 0.0)
        return AttrBelief(value=top[0], confidence=round(top[1], 4), p_unknown=round(config.PRIOR_UNKNOWN_WEIGHT / denom, 4),
                          distribution=[(v, round(p, 4)) for v, p in dist], weight=round(total, 4),
                          n_reports=len({e.report_id for e, _ in weighted}))

    @staticmethod
    def _representative(attr: str, cluster: List[Tuple[Evidence, float]]) -> Any:
        if attr == "location":
            return cluster[0][0].value
        ws = sum(w for _, w in cluster) or 1.0
        if attr == "end_time":
            base = cluster[0][0].value
            mean = sum((e.value - base).total_seconds() * w for e, w in cluster) / ws
            t = base + timedelta(seconds=mean)
            midnight = t.replace(hour=0, minute=0, second=0, microsecond=0)
            slots = round((t - midnight).total_seconds() / 60 / config.SLOT_MIN)
            return midnight + timedelta(minutes=slots * config.SLOT_MIN)   # on the simulator's 15-min grid
        geo = math.exp(sum(math.log(e.value) * w for e, w in cluster) / ws)
        return max(config.MAG_BIN, int(round(geo / config.MAG_BIN)) * config.MAG_BIN)

    def is_active(self, now: datetime) -> bool:
        if now - self.last_seen > timedelta(minutes=config.ACTIVE_WINDOW_MIN):
            return False
        end = self.belief("end_time", now)
        return not (end.value is not None and end.confidence >= 0.5
                    and now > end.value + timedelta(minutes=config.ENDED_GRACE_MIN))

    def snapshot(self, now: datetime, place_zone: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {"event_id": self.event_id, "event_type": self.event_type, "event_name": self.event_name,
                               "n_reports": len(self.report_ids), "last_seen": self.last_seen.strftime("%Y-%m-%d %H:%M")}
        for attr in ATTRS:
            b = self.belief(attr, now)
            fmt = (lambda v: v.strftime("%Y-%m-%d %H:%M")) if attr == "end_time" else (lambda v: v)
            out[attr] = {"value": fmt(b.value) if b.value is not None else None, "confidence": b.confidence,
                         "p_unknown": b.p_unknown, "evidence_weight": b.weight, "n_reports": b.n_reports,
                         "distribution": [[fmt(v), p] for v, p in b.distribution]}
            if attr == "location" and place_zone and b.value is not None:
                out[attr]["zone_id"] = place_zone.get(b.value)
        return out


# ---------------------------------------------------------------- the tracker
class EventTracker:
    def __init__(self, place_zone: Optional[Dict[str, int]] = None):
        self.events: List[TrackedEvent] = []
        self.place_zone = place_zone or {}
        self.unassigned: List[str] = []
        self._next = 1

    def active(self, now: datetime) -> List[TrackedEvent]:
        return [e for e in self.events if e.is_active(now)]

    def _new_event(self, ts: datetime) -> TrackedEvent:
        ev = TrackedEvent(event_id=f"E{self._next}", created=ts, last_seen=ts)
        self._next += 1
        self.events.append(ev)
        return ev

    @staticmethod
    def _type_compatible(a: Optional[str], b: Optional[str]) -> bool:
        return a is None or b is None or a == b or a in b or b in a

    def _conflicts(self, ev: TrackedEvent, x: Extraction, now: datetime) -> int:
        n = 0
        for attr, c in x.claims.items():
            b = ev.belief(attr, now)
            if b.value is not None and b.confidence >= config.CONFLICT_CONFIDENCE and not same_value(attr, b.value, c.value):
                n += 1
        return n

    def match(self, x: Extraction, now: datetime) -> Tuple[Optional[TrackedEvent], str]:
        """Pick the tracked event a report belongs to. Returns (event or None, rule used)."""
        active = self.active(now)
        loc = x.claims.get("location")

        # 1. Same named event (performer, teams, title).
        if x.event_name:
            nt = _tokens(x.event_name)
            named = [(max(_jaccard(nt, _tokens(n)) for n in e.names), e) for e in active if e.names]
            named = [t for t in named if t[0] >= 0.5]
            if named:
                return max(named, key=lambda t: t[0])[1], "same name"

        # 2. Same place, unless both events are named and the names differ.
        if loc is not None:
            at_place = []
            for e in active:
                p = dict(e.belief("location", now).distribution).get(loc.value, 0.0)
                if p >= 0.15 and not (x.event_name and e.names):
                    at_place.append((p, e))
            if at_place:
                return max(at_place, key=lambda t: t[0])[1], "same place"

        # 3. Only one active event of this type: a different place is a conflicting claim about it,
        #    unless the report also disagrees on another attribute (then it is probably another event).
        if x.event_type:
            same_type = [e for e in active if e.event_type and self._type_compatible(x.event_type, e.event_type)]
            if len(same_type) == 1 and self._conflicts(same_type[0], x, now) < 2:
                return same_type[0], "only event of this type"
            if len(same_type) > 1 and loc is None:
                return None, "ambiguous: several events of this type"

        # 4. Nothing identifies it, but only one event is active: attach with reduced weight.
        if loc is None and x.event_name is None:
            if len(active) == 1:
                return active[0], "only active event (reduced weight)"
            return None, "ambiguous: no place, name or unique type"

        return None, "new event"

    def add(self, x: Extraction, r: Report, now: datetime) -> Dict[str, Any]:
        """Match one report and add its claims as evidence. Returns a log line for the step output."""
        log = {"report_id": r.report_id, "event_id": None, "rule": None, "added": {}}
        if not x.ok:
            log["rule"] = f"skipped: {x.note}"; return log
        if not x.about_event:
            log["rule"] = "skipped: not about an event"; return log
        if not x.claims and not x.event_name:
            log["rule"] = "skipped: states nothing usable"; return log

        ev, rule = self.match(x, now)
        if ev is None and rule == "new event":
            if "location" not in x.claims and not x.event_name:
                log["rule"] = "skipped: cannot start an event without a place or name"; return log
            ev = self._new_event(r.timestamp)
        if ev is None:
            self.unassigned.append(r.report_id)
            log["rule"] = rule; return log

        penalty = config.AMBIGUOUS_WEIGHT if rule.startswith("only active event") else 1.0
        rel = config.SOURCE_RELIABILITY.get(r.source_type, config.DEFAULT_RELIABILITY)
        toks = _tokens(r.text)
        for attr, c in x.claims.items():
            w = rel * c.confidence * penalty
            ev.evidence.append(Evidence(r.report_id, r.source_type, r.source_id, r.timestamp, attr, c.value, w, toks))
            log["added"][attr] = round(w, 3)
        if x.event_type:
            ev.types[x.event_type] += 1
        if x.event_name:
            ev.names[x.event_name] += 1
        ev.report_ids.append(r.report_id)
        ev.last_seen = max(ev.last_seen, r.timestamp)
        log.update(event_id=ev.event_id, rule=rule)
        return log

    def process_step(self, extractions: List[Extraction], reports: List[Report], now: datetime) -> List[Dict[str, Any]]:
        by_id = {x.report_id: x for x in extractions}
        return [self.add(by_id[r.report_id], r, now) for r in sorted(reports, key=lambda r: r.timestamp)]

    def snapshot(self, now: datetime) -> List[Dict[str, Any]]:
        return [e.snapshot(now, self.place_zone) for e in self.active(now)]
