"""Extraction with Gemini Decision 1: fixed questions per tweet, answers as probabilities.

Same output as extractor.BatchExtractor (one Extraction per report), so the tracker, cache and demo
work unchanged. Differences from the Groq path:
- one request per tweet (sent several at a time), so tweets can never influence each other;
- the model picks from option lists instead of writing values: places, 15-minute end times
  around the posting time, and attendance ranges ~30% wide, each with a "not stated" option;
- confidence = the probability of the chosen option, lowered if the writer sounds unsure;
- no evidence quotes (the model returns no text), but it cannot invent a value outside the lists;
- no event names (free text), so the tracker matches on place and type only.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import config
from cache import ExtractionCache, make_key
from extractor import Claim, Extraction, Report, resolve_end_time
from gemini_decision_client import DecisionError, GeminiDecisionClient

DECISION_VERSION = "decision-v2"   # v2: relative labels on end times, near-tie claims
NOT_STATED = "not stated"
ALIAS_HINTS = {"Madison Square Garden": "Also called MSG or the Garden.", "Radio City Music Hall": "Also called Radio City.",
               "Beacon Theatre": "Also called the Beacon.", "Apollo Theater": "Also called the Apollo.",
               "Javits Center": "Also called Javits."}


def magnitude_bins() -> List[Tuple[str, int, int, int]]:
    """(option key, low, high, representative) for attendance ranges ~30% wide."""
    bins, lo = [], float(config.MAG_MIN)
    while lo < config.MAG_MAX:
        hi = lo * config.MAG_BIN_RATIO
        a, b = int(round(lo, -1 if lo < 1000 else -2)), int(round(hi, -1 if hi < 1000 else -2))
        geo = math.sqrt(lo * hi)
        step = config.MAG_BIN if geo >= 5000 else 50          # the 250 grid is too coarse for small crowds
        rep = max(50, int(round(geo / step)) * step)
        bins.append((f"{a:,} to {b:,} people", a, b, rep))
        lo = hi
    return bins


MAG_BINS = magnitude_bins()
MAG_REP = {k: rep for k, _, _, rep in MAG_BINS}


def end_time_options(posted: datetime) -> Dict[str, str]:
    start = posted - timedelta(minutes=config.END_SLOTS_BEFORE_MIN)
    start = start.replace(minute=start.minute - start.minute % config.SLOT_MIN, second=0, microsecond=0)
    opts, t = {}, start
    while t <= posted + timedelta(minutes=config.END_SLOTS_AFTER_MIN):
        mins = round((t - posted).total_seconds() / 60)
        h, m = divmod(abs(mins), 60)
        span = (f"{h} h " if h else "") + (f"{m} min" if m or not h else "")
        opts[t.strftime("%H:%M")] = "at posting time" if mins == 0 else f"{span.strip()} {'after' if mins > 0 else 'before'} posting"
        t += timedelta(minutes=config.SLOT_MIN)
    opts[NOT_STATED] = "The report gives no end time (a start, doors or posting time is not an end time)."
    return opts


def build_questions(r: Report, places: List[str]) -> Dict[str, Dict[str, Any]]:
    place_opts = {p: ALIAS_HINTS.get(p, "") for p in places}
    place_opts[NOT_STATED] = "The report names no place, or a place that is not in this list."
    mag_opts = {k: "" for k, *_ in MAG_BINS}
    mag_opts[NOT_STATED] = "No number of people is given. Words like packed, huge crowd or sold out are not numbers."
    type_opts = {t: "" for t in config.EVENT_TYPES}
    type_opts[NOT_STATED] = "The report does not say or clearly imply what kind of event it is."
    return {
        "about_event": {"type": "noul", "instructions":
                        "Is this report about a specific in-person event or crowd at a place, rather than an ad, "
                        "spam or unrelated chatter?"},
        "location": {"type": "choice", "criteria": place_opts, "instructions":
                     "Where does the report say the event is? Pick the place it names; nicknames count. "
                     "Pick 'not stated' if it names no place from the list."},
        "end_time": {"type": "choice", "criteria": end_time_options(r.timestamp), "instructions":
                     "What time does the report say the event ENDS? Options are 24-hour times. Use the posting "
                     "time to resolve phrases like 'in an hour', and pick the closest option. Pick 'not stated' "
                     "if the report gives no end time."},
        "magnitude": {"type": "choice", "criteria": mag_opts, "instructions":
                      "How many people does the report say are attending? Only a stated number counts "
                      "('15,000', '15k', 'twenty thousand'); pick the range that contains it. Otherwise pick "
                      "'not stated'."},
        "event_type": {"type": "choice", "criteria": type_opts, "instructions":
                       "What kind of event is it?"},
        "hedged": {"type": "noul", "instructions":
                   "Is the writer unsure of the facts they state, for example hearsay ('I heard'), 'maybe', "
                   "or a question such as 'ends at 11 right?'"},
    }


def input_text(r: Report) -> str:
    return f"Posted {r.timestamp:%Y-%m-%d %H:%M} by a {r.source_type} source.\nReport: {r.text}"


def to_extraction(answers: Dict[str, Any], r: Report, places: List[str]) -> Extraction:
    """Turn the API's answers into the same Extraction the Groq path produces."""
    def noul(key: str, default: float) -> float:
        a = answers.get(key) or {}
        try:
            return float(a.get("noul", default))
        except (TypeError, ValueError):
            return default

    def choice(key: str) -> Tuple[Optional[str], float, Dict[str, float]]:
        """Best real option (not 'not stated') if it is reasonably likely, else the top answer."""
        a = answers.get(key) or {}
        probs = {k: float(v) for k, v in (a.get("probabilities") or {}).items()}
        c = a.get("choice")
        real = [(p, k) for k, p in probs.items() if k != NOT_STATED]
        if real:
            p, k = max(real)
            if p >= config.DECISION_MIN_PROB:
                return k, p, probs
        return c, probs.get(c, float(a.get("confidence") or 0)), probs

    hedge = noul("hedged", 0.0)
    factor = 1.0 - 0.5 * hedge            # a clearly unsure writer halves the confidence
    claims: Dict[str, Claim] = {}
    dists: Dict[str, Dict[str, float]] = {}
    notes = []
    for attr in ("location", "end_time", "magnitude"):
        c, p, probs = choice(attr)
        dists[attr] = probs
        if c is None or c == NOT_STATED:
            continue
        if attr == "location":
            v: Any = c if c in places else None
        elif attr == "end_time":
            v = resolve_end_time(c, r.timestamp)
        else:
            v = MAG_REP.get(c)
        if v is None:
            notes.append(f"{attr} option '{c}' not recognised"); continue
        claims[attr] = Claim(v, round(p * factor, 3), None, False)
    etype, _, _ = choice("event_type")
    return Extraction(report_id=r.report_id, ok=True, about_event=noul("about_event", 1.0) >= 0.5,
                      event_type=None if etype in (None, NOT_STATED, "other event") else etype,
                      event_name=None, claims=claims, crowd_signal="none",
                      note="; ".join(notes + ([f"writer unsure (p={hedge:.2f})"] if hedge >= 0.5 else [])),
                      distributions=dists)


class DecisionExtractor:
    def __init__(self, client: GeminiDecisionClient, cache: ExtractionCache, places: Optional[List[str]] = None,
                 place_zone: Optional[Dict[str, int]] = None, workers: int = config.GEMINI_WORKERS):
        if places is None:
            places, place_zone = config.known_places()
        self.client, self.cache, self.places, self.workers = client, cache, places, workers
        self.place_zone = place_zone or {p: -1 for p in places}
        self.places_hash = make_key(places=places, types=config.EVENT_TYPES, mags=[b[0] for b in MAG_BINS])[:16]
        self.stats = {"calls": 0, "batched_reports": 0, "single_retries": 0, "failed": 0}

    def key(self, r: Report) -> str:
        return make_key(model=self.client.model, prompt=DECISION_VERSION, places=self.places_hash,
                        text=r.text, source=r.source_type, posted=r.timestamp.strftime("%Y-%m-%d %H:%M"))

    def _ask(self, r: Report) -> Tuple[str, Optional[Dict[str, Any]], str]:
        try:
            res = self.client.decide(input_text(r), build_questions(r, self.places), tag=f"decide {r.report_id}")
            return r.report_id, res.answers, ""
        except DecisionError as e:
            return r.report_id, None, f"Gemini refused ({e.code or e.status})"

    def extract(self, reports: List[Report]) -> List[Extraction]:
        """One request per uncached tweet, several in flight at once; answers cached per tweet."""
        raw: Dict[str, Dict[str, Any]] = {}
        todo = []
        for r in reports:
            hit = self.cache.get(self.key(r))
            if hit is not None:
                raw[r.report_id] = hit
            else:
                todo.append(r)
        errors: Dict[str, str] = {}
        if todo:
            by_id = {r.report_id: r for r in todo}
            with ThreadPoolExecutor(max_workers=max(1, min(self.workers, len(todo)))) as pool:
                for rid, answers, err in pool.map(self._ask, todo):
                    self.stats["calls"] += 1
                    if answers:
                        raw[rid] = answers
                        self.cache.put(self.key(by_id[rid]), answers, model=self.client.model,
                                       prompt_version=DECISION_VERSION, report_id=rid)
                    else:
                        errors[rid] = err or "empty answer"
        out = []
        for r in reports:
            if r.report_id in raw:
                out.append(to_extraction(raw[r.report_id], r, self.places))
            else:
                self.stats["failed"] += 1
                out.append(Extraction(report_id=r.report_id, ok=False, note=errors.get(r.report_id, "no answer")))
        return out
