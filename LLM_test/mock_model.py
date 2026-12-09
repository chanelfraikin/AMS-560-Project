"""A rule-based stand-in for Groq, for tests and for trying the pipeline without an API key.

It answers the same request format with the same JSON shape, using regexes instead of a model.
It is deliberately simple: use it to check the plumbing, not to judge extraction quality.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import config

TYPES = ["basketball game", "hockey game", "playoff game", "boxing match", "comedy show", "arena tour",
         "concert", "conference", "expo", "parade", "festival", "game", "show"]
HEDGES = ("heard", "maybe", "i think", "right?", "rumor", "apparently", "not sure")
APPROX = ("around", "about", "like ", "roughly", "~", "ish", "approximately", "nearly")
END_RE = re.compile(r"\b(?:ends?|end time|wraps? up|wrap at|lets out|until|through|conclude|finish(?:es)?|heading out at|out at)"
                    r"\D{0,12}?(\d{1,2}(?::\d{2})?\s*(?:[ap]\.?m\.?)?)", re.I)
MAG_RE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?\s*k\b|\d{4,6})\s*(?:\+\s*)?(?:people|fans|attendees|guests|"
                    r"ticket holders|of us|in attendance)?", re.I)


def _attr(value: Any = None, conf: float = 0.0, ev: Optional[str] = None) -> Dict[str, Any]:
    return {"value": value, "confidence": conf if value is not None else 0, "evidence": ev if value is not None else None}


def _conf(text: str) -> float:
    t = text.lower()
    if any(h in t for h in HEDGES):
        return 0.4
    if any(a in t for a in APPROX):
        return 0.7
    return 0.95


def _clock(s: str) -> Optional[str]:
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*([ap])?\.?m?\.?", s.strip().lower())
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2) or 0)
    if m.group(3):
        h = h % 12 + (12 if m.group(3) == "p" else 0)
    elif h < 12:
        h += 12                                   # evening events: a bare "10:30" means 22:30
    return f"{h:02d}:{mi:02d}" if h < 24 else None


def extract_one(rep: Dict[str, Any], places: List[str]) -> Dict[str, Any]:
    text = rep["text"]
    low = text.lower()
    conf = _conf(text)

    loc = None
    for name in sorted(places, key=len, reverse=True):
        i = low.find(name.lower())
        if i >= 0:
            loc = _attr(name, conf, text[i:i + len(name)]); break
    if loc is None:
        for alias, name in config.ALIASES.items():
            m = re.search(rf"\b{re.escape(alias)}\b", low)
            if m:
                loc = _attr(name, conf, text[m.start():m.end()]); break

    end = None
    m = END_RE.search(text)
    if m and _clock(m.group(1)):
        end = _attr(_clock(m.group(1)), conf, m.group(0))

    mag = None
    for m in MAG_RE.finditer(text):
        raw = m.group(1).lower().replace(",", "").strip()
        n = float(raw[:-1].strip()) * 1000 if raw.endswith("k") else float(raw)
        if n >= 300 and not re.fullmatch(r"\d{1,2}:?\d{2}", m.group(1)):
            mag = _attr(int(n), conf, m.group(0).strip()); break

    etype = next((t for t in TYPES if t in low), None)
    crowd = "high" if any(w in low for w in ("packed", "mob", "chaos", "huge", "flood")) else "none"
    about = bool(loc or end or mag or etype)
    return {"report_id": rep["report_id"], "about_event": about, "event_type": etype, "event_name": None,
            "location": loc or _attr(), "end_time": end or _attr(), "magnitude": mag or _attr(), "crowd_signal": crowd}


class MockGroq:
    """Callable transport: plug into GroqClient(transport=MockGroq()). Counts calls and can drop answers."""

    def __init__(self, drop_ids: Tuple[str, ...] = ()):
        self.calls: List[int] = []           # number of reports in each call
        self.drop_ids = set(drop_ids)        # report ids to leave out of batched answers (to test the retry)

    def __call__(self, url: str, headers: Dict[str, str], body: bytes, timeout: float):
        req = json.loads(body)
        system, user = req["messages"][0]["content"], req["messages"][1]["content"]
        places = json.loads(re.search(r"KNOWN PLACES: (\[.*\])", system).group(1))
        reps = [json.loads(line) for line in user.splitlines()[1:] if line.strip()]
        self.calls.append(len(reps))
        items = [extract_one(r, places) for r in reps if not (len(reps) > 1 and r["report_id"] in self.drop_ids)]
        content = json.dumps({"reports": items})
        prompt_tokens = len(body) // 4
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": len(content) // 4,
                 "total_tokens": prompt_tokens + len(content) // 4}
        resp = {"choices": [{"message": {"content": content}}], "usage": usage}
        return 200, {"x-ratelimit-remaining-requests": "999"}, json.dumps(resp).encode()


# ---------------------------------------------------------------- Gemini Decision 1 stand-in
def _choice(options: List[str], pick: Optional[str], sure: float = 0.9) -> Dict[str, Any]:
    pick = pick if pick in options else "not stated"
    rest = (1 - sure) / max(1, len(options) - 1)
    probs = {o: (sure if o == pick else rest) for o in options}
    return {"type": "choice", "choice": pick, "probabilities": probs, "confidence": sure}


def _closest_time(options: List[str], hhmm: Optional[str]) -> Optional[str]:
    if not hhmm:
        return None
    h, m = map(int, hhmm.split(":"))
    target = h * 60 + m
    times = [o for o in options if re.fullmatch(r"\d\d:\d\d", o)]
    dist = lambda o: min(abs(int(o[:2]) * 60 + int(o[3:]) - target), 1440 - abs(int(o[:2]) * 60 + int(o[3:]) - target))  # noqa: E731
    best = min(times, key=dist, default=None)
    return best if best is not None and dist(best) <= 15 else None


class MockDecisions:
    """Callable transport for GeminiDecisionClient. Report text containing 'BLOCKME' gets a safety refusal."""

    def __init__(self):
        self.calls = 0

    def __call__(self, url: str, headers: Dict[str, str], body: bytes, timeout: float):
        req = json.loads(body)
        self.calls += 1
        text = req["input"].split("Report: ", 1)[1]
        if "BLOCKME" in text:
            return 400, {}, json.dumps({"error": {"code": "safety", "message": "blocked"}}).encode()
        q = req["questions"]
        places = [p for p in q["location"]["criteria"] if p != "not stated"]
        x = extract_one({"report_id": "x", "text": text}, places)
        low = text.lower()
        answers = {
            "about_event": {"type": "noul", "noul": 0.95 if x["about_event"] else 0.05, "confidence": 0.95},
            "hedged": {"type": "noul", "noul": 0.9 if any(h in low for h in HEDGES) else 0.05, "confidence": 0.9},
            "location": _choice(list(q["location"]["criteria"]), x["location"]["value"]),
            "end_time": _choice(list(q["end_time"]["criteria"]),
                                _closest_time(list(q["end_time"]["criteria"]), x["end_time"]["value"])),
        }
        mag_opts = list(q["magnitude"]["criteria"])
        pick = None
        if x["magnitude"]["value"]:
            for o in mag_opts:
                m = re.fullmatch(r"([\d,]+) to ([\d,]+) people", o)
                if m and int(m.group(1).replace(",", "")) <= x["magnitude"]["value"] < int(m.group(2).replace(",", "")):
                    pick = o
        answers["magnitude"] = _choice(mag_opts, pick)
        type_opts = list(q["event_type"]["criteria"])
        answers["event_type"] = _choice(type_opts, next((t for t in type_opts if t in low), None))
        tokens = len(body) // 4
        resp = {"answers": answers, "usage": {"total_input_tokens": tokens, "total_output_tokens": 0, "total_tokens": tokens}}
        return 200, {}, json.dumps(resp).encode()
