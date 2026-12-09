"""Batched extraction: one Groq call per 15-minute batch of reports, one structured answer per report.

The model reads each report on its own and says what that report states (value, how clearly it
states it, and the quote it came from). It does NOT merge reports or keep a picture of events:
that is the tracker's job (tracker.py), so the model cannot quietly resolve the disagreements
the experiment plants, and each answer can be cached per report.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import config
from cache import ExtractionCache, make_key
from groq_client import GroqClient, GroqError, estimate_tokens

PROMPT_VERSION = "batch-v1"
ATTRS = ("location", "end_time", "magnitude")
CROWD_SIGNALS = ("none", "low", "medium", "high")


# ---------------------------------------------------------------- data shapes
@dataclass
class Report:
    report_id: str
    text: str
    source_type: str
    timestamp: datetime
    source_id: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Report":
        return cls(report_id=str(d["report_id"]), text=str(d["text"]), source_type=str(d.get("source_type", "twitter")),
                   timestamp=datetime.fromisoformat(str(d["timestamp"])), source_id=str(d.get("source_id", "")))


@dataclass
class Claim:
    value: Any                 # place name | datetime | int
    confidence: float          # how clearly the report states it (0-1), after checks
    evidence: Optional[str]
    evidence_found: bool       # was the quoted evidence really in the report?


@dataclass
class Extraction:
    report_id: str
    ok: bool
    about_event: bool = False
    event_type: Optional[str] = None
    event_name: Optional[str] = None
    claims: Dict[str, Claim] = field(default_factory=dict)   # only attributes the report states
    crowd_signal: str = "none"
    note: str = ""
    distributions: Dict[str, Dict[str, float]] = field(default_factory=dict)   # Gemini Decision: P(each option)

    def to_json(self) -> Dict[str, Any]:
        d = asdict(self)
        for c in d["claims"].values():
            if isinstance(c["value"], datetime):
                c["value"] = c["value"].strftime("%Y-%m-%d %H:%M")
        return d


# ---------------------------------------------------------------- prompt
SYSTEM_TEMPLATE = """You read short reports (tweets, news snippets, venue feeds) about crowd events in Manhattan and extract facts for a taxi fleet.

Handle each report ON ITS OWN. Never copy a value from one report into another and never settle disagreements between reports: only say what each report itself states.

For each report return:
- report_id: copied from the input.
- about_event: true if it is about a specific in-person event or crowd at a place; false for ads, spam or unrelated chatter.
- event_type: short lowercase generic type as written or clearly implied ("concert", "basketball game", "comedy show"), else null.
- event_name: the specific identity if named (performer, teams, show title), else null.
- location, end_time, magnitude: each {{"value", "confidence", "evidence"}}.
  * location.value: exactly one name from KNOWN PLACES, spelled exactly; nicknames count ("MSG" or "the Garden" -> "Madison Square Garden"). null if no place is stated or it is not in the list.
  * end_time.value: when the event ENDS, 24-hour "HH:MM". Use the report's posted time to resolve relative phrases ("in an hour"). Start times, door times and the posting time are not end times.
  * magnitude.value: attendance as a whole number, ONLY when the report states a number ("15,000", "15k", "twenty thousand"). Words like "packed", "huge crowd", "sold out" are not numbers: leave magnitude null and use crowd_signal.
  * confidence: how clearly THIS report states the value, not whether you believe it. 0.9-1.0 stated plainly and specifically; 0.6-0.8 approximate ("around 10", "like 15k"); 0.3-0.5 hedged, hearsay or a question ("I heard", "maybe", "ends at 10 right?").
  * evidence: the shortest exact quote from the report that states the value.
  * Not stated: {{"value": null, "confidence": 0, "evidence": null}}. Never fill in typical values (venue capacity, usual end times).
- crowd_signal: "none", "low", "medium" or "high", from qualitative crowd words only.

KNOWN PLACES: {places}

Answer with JSON {{"reports": [...]}}: exactly one entry per input report, same order."""


def _attr_schema(vtype: str) -> Dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": ["value", "confidence", "evidence"],
            "properties": {"value": {"type": [vtype, "null"]}, "confidence": {"type": "number"},
                           "evidence": {"type": ["string", "null"]}}}


ITEM_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["report_id", "about_event", "event_type", "event_name", "location", "end_time", "magnitude", "crowd_signal"],
    "properties": {
        "report_id": {"type": "string"},
        "about_event": {"type": "boolean"},
        "event_type": {"type": ["string", "null"]},
        "event_name": {"type": ["string", "null"]},
        "location": _attr_schema("string"),
        "end_time": _attr_schema("string"),
        "magnitude": _attr_schema("integer"),
        "crowd_signal": {"type": "string", "enum": list(CROWD_SIGNALS)},
    },
}
RESPONSE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reports"],
                   "properties": {"reports": {"type": "array", "items": ITEM_SCHEMA}}}


def user_message(reports: List[Report]) -> str:
    lines = [json.dumps({"report_id": r.report_id, "posted": r.timestamp.strftime("%Y-%m-%d %H:%M"),
                         "source": r.source_type, "text": r.text}, ensure_ascii=False) for r in reports]
    return f"{len(reports)} reports, one JSON object per line:\n" + "\n".join(lines)


# ---------------------------------------------------------------- checking the model's answer
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w:]+", " ", s.lower())).strip()


def _parse_clock(s: str) -> Optional[Tuple[int, int, bool]]:
    """(hour, minute, am/pm given?) from '22:30', '10:30 PM', '10', '7pm'."""
    m = re.fullmatch(r"\s*(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)?\s*", s.lower())
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap:
        h = h % 12 + (12 if ap.startswith("p") else 0)
    return (h, mi, bool(ap)) if 0 <= h < 24 and 0 <= mi < 60 else None


def resolve_end_time(value: str, posted: datetime) -> Optional[datetime]:
    """Put an 'HH:MM' on the right day (6 h before to 18 h after posting). A bare 1-11 o'clock with no
    am/pm may mean either half of the day; prefer the reading 2 h before to 8 h after posting."""
    hm = _parse_clock(value)
    if hm is None:
        return None
    h, mi, explicit = hm
    hours = [h] if explicit or not 1 <= h <= 11 else [h, h + 12]
    cands = []
    for hh in hours:
        for day in (-1, 0, 1):
            cand = (posted + timedelta(days=day)).replace(hour=hh, minute=mi, second=0, microsecond=0)
            delta = (cand - posted).total_seconds() / 3600
            if -6 <= delta <= 18:
                cands.append((0 if -2 <= delta <= 8 else 1, abs(delta), cand))
    return min(cands)[2] if cands else None


def well_formed(item: Any) -> bool:
    return (isinstance(item, dict) and "report_id" in item
            and all(isinstance(item.get(a), dict) and "value" in item[a] for a in ATTRS))


def validate(item: Dict[str, Any], report: Report, places: Dict[str, int]) -> Extraction:
    """Turn one raw answer into checked claims. Bad values are dropped; unsupported quotes halve confidence."""
    lower_places = {p.lower(): p for p in places}
    text_n = _norm(report.text)
    claims: Dict[str, Claim] = {}
    notes = []
    for attr in ATTRS:
        raw = item.get(attr) or {}
        v = raw.get("value")
        if v is None or v == "":
            continue
        if attr == "location":
            key = str(v).strip().lower()
            v = lower_places.get(key) or config.ALIASES.get(key)
            if v is None:
                notes.append(f"location '{raw.get('value')}' not a known place")
                continue
        elif attr == "end_time":
            v = resolve_end_time(str(v), report.timestamp)
            if v is None:
                notes.append(f"end_time '{raw.get('value')}' unreadable")
                continue
        else:
            try:
                v = int(round(float(v)))
            except (TypeError, ValueError):
                notes.append(f"magnitude '{v}' not a number"); continue
            if not 0 < v < 1_000_000:
                notes.append(f"magnitude {v} out of range"); continue
        try:
            conf = min(1.0, max(0.0, float(raw.get("confidence") or 0)))
        except (TypeError, ValueError):
            conf = 0.5
        ev = raw.get("evidence")
        found = bool(ev) and _norm(str(ev)) in text_n
        if not found:
            conf *= 0.5
            notes.append(f"{attr} quote not found in report")
        if conf <= 0:
            continue
        claims[attr] = Claim(v, round(conf, 3), ev, found)

    et = item.get("event_type")
    en = item.get("event_name")
    cs = item.get("crowd_signal")
    return Extraction(report_id=report.report_id, ok=True, about_event=bool(item.get("about_event", True)),
                      event_type=str(et).strip().lower() or None if et else None,
                      event_name=str(en).strip() or None if en else None,
                      claims=claims, crowd_signal=cs if cs in CROWD_SIGNALS else "none", note="; ".join(notes))


# ---------------------------------------------------------------- the extractor
class BatchExtractor:
    def __init__(self, client: GroqClient, cache: ExtractionCache, places: Optional[List[str]] = None,
                 place_zone: Optional[Dict[str, int]] = None):
        if places is None:
            places, place_zone = config.known_places()
        self.client, self.cache = client, cache
        self.places = places
        self.place_zone = place_zone or {p: -1 for p in places}
        self.system = SYSTEM_TEMPLATE.format(places=json.dumps(places))
        self.places_hash = make_key(places=places)[:16]
        self.mode = "json_schema"          # falls back to json_object if the model rejects strict schemas
        prov = getattr(client, "provider", config.PROVIDERS["groq"])
        self.max_reports, self.max_est_tokens = prov["max_reports"], prov["max_est_tokens"]
        self.output_per_report, self.reasoning_allowance = prov["output_per_report"], prov["reasoning_allowance"]
        self.stats = {"calls": 0, "batched_reports": 0, "single_retries": 0, "failed": 0}

    def key(self, r: Report) -> str:
        return make_key(model=self.client.model, prompt=PROMPT_VERSION, places=self.places_hash,
                        text=r.text, source=r.source_type, posted=r.timestamp.strftime("%Y-%m-%d %H:%M"))

    def _response_format(self) -> Dict[str, Any]:
        if self.mode == "json_schema":
            return {"type": "json_schema", "json_schema": {"name": "event_extractions", "strict": True, "schema": RESPONSE_SCHEMA}}
        return {"type": "json_object"}

    def _extra(self) -> Dict[str, Any]:
        m = self.client.model
        if m.startswith("openai/gpt-oss"):
            return {"reasoning_effort": "low"}
        if m.startswith("qwen/"):
            return {"reasoning_effort": "none"}      # plain extraction does not need thinking tokens
        if m.startswith("gemini-"):
            return {"reasoning_effort": "minimal"}   # Gemini 3.x cannot turn thinking off; minimal is lowest
        return {}

    def chunks(self, reports: List[Report]) -> List[List[Report]]:
        """Split a step's reports so each call stays under the report and token caps."""
        base = estimate_tokens(self.system) + self.reasoning_allowance
        out, cur, cur_tok = [], [], base
        for r in reports:
            t = estimate_tokens(r.text) + 30 + self.output_per_report
            if cur and (len(cur) >= self.max_reports or cur_tok + t > self.max_est_tokens):
                out.append(cur); cur, cur_tok = [], base
            cur.append(r); cur_tok += t
        if cur:
            out.append(cur)
        return out

    def _call(self, batch: List[Report]) -> Dict[str, Dict[str, Any]]:
        """One API call. Returns {report_id: raw answer} for the answers that came back well formed."""
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user_message(batch)}]
        max_tokens = min(65_536, self.reasoning_allowance + self.output_per_report * len(batch) + 200)
        try:
            res = self.client.chat(messages, response_format=self._response_format(), max_tokens=max_tokens,
                                   extra=self._extra(), tag=f"extract x{len(batch)}")
        except GroqError as e:
            if e.status == 400 and self.mode == "json_schema" and ("schema" in e.body or "response_format" in e.body):
                self.mode = "json_object"
                return self._call(batch)
            if e.status == 400 and "json_validate_failed" in e.body:
                return {}
            raise
        self.stats["calls"] += 1
        try:
            items = json.loads(res.content).get("reports", [])
        except (json.JSONDecodeError, AttributeError):
            return {}
        wanted = {r.report_id for r in batch}
        got: Dict[str, Dict[str, Any]] = {}
        for it in items if isinstance(items, list) else []:
            if well_formed(it) and str(it["report_id"]) in wanted and str(it["report_id"]) not in got:
                got[str(it["report_id"])] = it
        return got

    def extract(self, reports: List[Report]) -> List[Extraction]:
        """Extract every report of one step. Cached reports cost nothing; the rest go out in batches."""
        raw: Dict[str, Dict[str, Any]] = {}
        todo = []
        for r in reports:
            hit = self.cache.get(self.key(r))
            if hit is not None:
                raw[r.report_id] = hit
            else:
                todo.append(r)

        for batch in self.chunks(todo):
            got = self._call(batch)
            self.stats["batched_reports"] += len(batch)
            missing = [r for r in batch if r.report_id not in got]
            if len(batch) > 1:                          # anything the batch dropped or mangled: ask again alone
                for r in missing:
                    self.stats["single_retries"] += 1
                    got.update(self._call([r]))
            for r in batch:
                if r.report_id in got:
                    raw[r.report_id] = got[r.report_id]
                    self.cache.put(self.key(r), got[r.report_id], model=self.client.model,
                                   prompt_version=PROMPT_VERSION, report_id=r.report_id)

        out = []
        for r in reports:
            if r.report_id in raw:
                out.append(validate(raw[r.report_id], r, self.place_zone))
            else:
                self.stats["failed"] += 1
                out.append(Extraction(report_id=r.report_id, ok=False, note="no usable answer from the model"))
        return out
