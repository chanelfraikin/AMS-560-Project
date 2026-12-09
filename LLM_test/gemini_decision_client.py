"""Client for Google's Gemini Decisions API (model gemini-decision-1). Standard library only.

Not a chat model: each request sends one input plus a set of questions (yes/no, choice, score) and
gets back typed answers with probabilities. The API key is read from GEMINI_API_KEY.
Thread-safe, so several tweets can be in flight at once.
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional, Tuple

import config
from groq_client import DailyLimitReached, Transport, _parse_duration, estimate_tokens, urllib_transport


class DecisionError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"Gemini Decisions returned HTTP {status}: {body[:400]}")
        self.status, self.body = status, body
        try:
            self.code = json.loads(body).get("error", {}).get("code")
        except (json.JSONDecodeError, AttributeError):
            self.code = None


@dataclass
class DecisionResult:
    answers: Dict[str, Dict[str, Any]]
    usage: Dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0


class GeminiDecisionClient:
    def __init__(self, model: str = config.GEMINI_MODEL, api_key: Optional[str] = None,
                 limits: Dict[str, int] = config.GEMINI_LIMITS, usage_log: Optional[Path] = config.USAGE_LOG,
                 timeout: float = 30.0, max_retries: int = 6, transport: Optional[Transport] = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.api_key = api_key or os.environ.get(config.GEMINI_KEY_ENV) or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key and transport is None:
            raise RuntimeError(f"Set the {config.GEMINI_KEY_ENV} environment variable to your Gemini API key "
                               "(create one at aistudio.google.com/apikey).")
        self.model, self.limits, self.timeout, self.max_retries = model, limits, timeout, max_retries
        self.transport = transport or urllib_transport
        self.sleep, self.clock = sleep, clock
        self.usage_log = usage_log
        self._lock = threading.Lock()
        self._window: Deque[Tuple[float, int]] = deque()
        self.today, self.requests_today = self._load_today()
        self.session_tokens = 0
        self.session_requests = 0

    # ------------------------------------------------------------ budget
    @staticmethod
    def _utc_day() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load_today(self) -> Tuple[str, int]:
        day, n = self._utc_day(), 0
        if self.usage_log and self.usage_log.exists():
            with open(self.usage_log) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("day") == day and rec.get("model") == self.model and rec.get("status") == 200:
                        n += 1
        return day, n

    def _reserve(self, est: int) -> float:
        """Wait for room under the per-minute caps, then claim it. Returns the slot's timestamp."""
        while True:
            with self._lock:
                if self._utc_day() != self.today:
                    self.today, self.requests_today = self._utc_day(), 0
                if self.requests_today + 1 > self.limits["rpd"] * config.SAFETY:
                    raise DailyLimitReached(f"{self.requests_today} requests used today on {self.model} "
                                            f"(cap {self.limits['rpd']}). Cached results still work.")
                now = self.clock()
                while self._window and now - self._window[0][0] >= 60.0:
                    self._window.popleft()
                used = sum(t for _, t in self._window)
                if len(self._window) < self.limits["rpm"] and (used + est <= self.limits["tpm"] or not self._window):
                    self._window.append((now, est))
                    return now
                wait = max(0.2, 60.0 - (now - self._window[0][0]) + 0.05)
            self.sleep(wait)

    def _settle(self, slot: float, est: int, actual: int) -> None:
        with self._lock:
            for i, (t, e) in enumerate(self._window):
                if t == slot and e == est:
                    self._window[i] = (t, actual)
                    break

    def _log(self, rec: Dict[str, Any]) -> None:
        if not self.usage_log:
            return
        with self._lock:
            self.usage_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.usage_log, "a") as f:
                f.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------ the call
    def decide(self, input_text: str, questions: Dict[str, Dict[str, Any]], tag: str = "") -> DecisionResult:
        body = json.dumps({"model": self.model, "input": input_text, "questions": questions}).encode()
        est = estimate_tokens(body.decode())
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key or "",
                   "User-Agent": "event-extraction-test/1.0"}
        for attempt in range(self.max_retries + 1):
            slot = self._reserve(est)
            t0 = time.perf_counter()
            try:
                status, rh, raw = self.transport(config.GEMINI_DECISIONS_URL, headers, body, self.timeout)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.max_retries:
                    raise RuntimeError(f"cannot reach the Gemini Decisions API: {e}") from e
                self.sleep(min(30.0, 2 ** attempt) + random.random())
                continue
            latency = time.perf_counter() - t0
            text = raw.decode("utf-8", errors="replace")
            rec = {"day": self._utc_day(), "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "model": self.model, "status": status, "tag": tag, "latency_s": round(latency, 3)}
            if status == 200:
                data = json.loads(text)
                usage = data.get("usage") or {}
                total = int(usage.get("total_tokens") or usage.get("total_input_tokens") or est)
                self._settle(slot, est, total)
                with self._lock:
                    self.requests_today += 1
                    self.session_requests += 1
                    self.session_tokens += total
                rec.update(total_tokens=total, n_questions=len(questions))
                self._log(rec)
                return DecisionResult(data.get("answers") or {}, usage, latency)

            self._log(rec)
            if status in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                if status == 429 and "per day" in text.lower():
                    raise DailyLimitReached(f"Gemini says the daily cap for {self.model} is used up: {text[:200]}")
                wait = _parse_duration(rh.get("retry-after")) or min(60.0, 2 ** attempt)
                self.sleep(wait + random.random())
                continue
            raise DecisionError(status, text)
        raise DecisionError(429, "still rate limited after retries")
