"""Minimal Groq chat client (OpenAI-compatible) with client-side pacing and 429 handling.

Standard library only. The API key is read from the GROQ_API_KEY environment variable.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import config

# transport(url, headers, body_bytes, timeout) -> (status, headers, body_bytes)
Transport = Callable[[str, Dict[str, str], bytes, float], Tuple[int, Dict[str, str], bytes]]


class GroqError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"API returned HTTP {status}: {body[:400]}")
        self.status, self.body = status, body


class DailyLimitReached(RuntimeError):
    """The daily request or token budget is used up. Waiting a minute will not help."""


@dataclass
class ChatResult:
    content: str
    usage: Dict[str, int] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    latency_s: float = 0.0        # send -> full response received, for the successful attempt
    waited_s: float = 0.0         # time spent pacing or waiting out 429s before it


def urllib_transport(url: str, headers: Dict[str, str], body: bytes, timeout: float):
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, e.read()


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


def _parse_duration(s: Optional[str]) -> Optional[float]:
    """Groq reset headers look like '2m59.56s' or '7.66s' or '120ms'."""
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    total, num = 0.0, ""
    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isdigit() or ch == ".":
            num += ch
        elif s.startswith("ms", i):
            total += float(num or 0) / 1000; num = ""; i += 1
        elif ch in "hms":
            total += float(num or 0) * {"h": 3600, "m": 60, "s": 1}[ch]; num = ""
        i += 1
    return total


class GroqClient:
    """Chat client for any OpenAI-compatible provider in config.PROVIDERS (Groq by default)."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 limits: Optional[Dict[str, int]] = None, usage_log: Optional[Path] = config.USAGE_LOG,
                 timeout: float = 180.0, max_retries: int = 6, transport: Optional[Transport] = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 provider: str = "groq"):
        self.provider = config.PROVIDERS[provider]
        self.provider_key = provider
        self.base_url = self.provider["base_url"]
        self.api_key = api_key or os.environ.get(self.provider["key_env"])
        if not self.api_key and transport is None:
            raise RuntimeError(f"Set the {self.provider['key_env']} environment variable to your {self.provider['name']} "
                               f"API key (create one at {self.provider['key_help']}).")
        model = model or self.provider["model"]
        limits = limits or self.provider["limits"]
        self.model, self.limits, self.timeout, self.max_retries = model, limits, timeout, max_retries
        self.transport = transport or urllib_transport
        self.sleep, self.clock = sleep, clock
        self.usage_log = usage_log
        self._window: Deque[Tuple[float, int]] = deque()      # (time, tokens) of calls in the last 60 s
        self.today, self.requests_today, self.tokens_today = self._load_today()
        self.last_headers: Dict[str, str] = {}
        self.last_result: Optional[ChatResult] = None

    # ------------------------------------------------------------ daily budget
    @staticmethod
    def _utc_day() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load_today(self) -> Tuple[str, int, int]:
        day, n, tok = self._utc_day(), 0, 0
        if self.usage_log and self.usage_log.exists():
            with open(self.usage_log) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("day") == day and rec.get("model") == self.model and rec.get("status") == 200:
                        n += 1
                        tok += int(rec.get("total_tokens", 0))
        return day, n, tok

    def _check_daily(self, est: int) -> None:
        if self._utc_day() != self.today:
            self.today, self.requests_today, self.tokens_today = self._utc_day(), 0, 0
        if self.requests_today + 1 > self.limits["rpd"] * config.SAFETY:
            raise DailyLimitReached(f"{self.requests_today} requests used today on {self.model} "
                                    f"(cap {self.limits['rpd']}). Cached results still work.")
        if self.tokens_today + est > self.limits["tpd"] * config.SAFETY:
            raise DailyLimitReached(f"{self.tokens_today:,} tokens used today on {self.model} "
                                    f"(cap {self.limits['tpd']:,}). Cached results still work.")

    # ------------------------------------------------------------ per-minute pacing
    def _pace(self, est: int) -> None:
        while True:
            now = self.clock()
            while self._window and now - self._window[0][0] >= 60.0:
                self._window.popleft()
            used = sum(t for _, t in self._window)
            if len(self._window) < self.limits["rpm"] and (used + est <= self.limits["tpm"] or not self._window):
                return
            self.sleep(max(0.5, 60.0 - (now - self._window[0][0]) + 0.1))

    def _log(self, rec: Dict[str, Any]) -> None:
        if not self.usage_log:
            return
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.usage_log, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------ the call
    def chat(self, messages: List[Dict[str, str]], *, response_format: Optional[dict] = None,
             max_tokens: int = 1024, extra: Optional[dict] = None, tag: str = "") -> ChatResult:
        payload: Dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0,
                                   "max_completion_tokens": max_tokens}
        if response_format:
            payload["response_format"] = response_format
        if extra:
            payload.update(extra)
        body = json.dumps(payload).encode()
        est = estimate_tokens(body.decode()) + max_tokens // 2
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                   "User-Agent": "event-extraction-test/1.0"}

        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            self._check_daily(est)
            self._pace(est)
            sent_at = self.clock()
            t_send = time.perf_counter()
            try:
                status, rh, raw = self.transport(f"{self.base_url}/chat/completions", headers, body, self.timeout)
                latency = time.perf_counter() - t_send
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.max_retries:
                    raise RuntimeError(f"cannot reach Groq: {e}") from e
                self.sleep(min(30.0, 2 ** attempt) + random.random())
                continue
            self.last_headers = rh
            text = raw.decode("utf-8", errors="replace")
            rec = {"day": self._utc_day(), "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "model": self.model, "status": status, "tag": tag,
                   "remaining_requests_today": rh.get("x-ratelimit-remaining-requests"),
                   "remaining_tokens_minute": rh.get("x-ratelimit-remaining-tokens"),
                   "latency_s": round(latency, 3)}

            if status == 200:
                data = json.loads(text)
                usage = data.get("usage") or {}
                total = int(usage.get("total_tokens", est))
                self._window.append((sent_at, total))
                self.requests_today += 1
                self.tokens_today += total
                rec.update({k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens",
                                                      "queue_time", "prompt_time", "completion_time", "total_time")})
                self._log(rec)
                self.last_result = ChatResult(data["choices"][0]["message"].get("content") or "", usage, rh,
                                              latency_s=latency, waited_s=time.perf_counter() - started - latency)
                return self.last_result

            self._window.append((sent_at, est))
            self._log(rec)
            if status == 429:
                if rh.get("x-ratelimit-remaining-requests") == "0" or "perday" in text.lower().replace(" ", ""):
                    raise DailyLimitReached(f"{self.provider['name']} says the daily cap for {self.model} is used up: {text[:300]}")
                m = re.search(r'"retryDelay":\s*"([\d.]+)s"', text)          # Google puts the wait in the body
                wait = (_parse_duration(rh.get("retry-after")) or (float(m.group(1)) if m else None)
                        or _parse_duration(rh.get("x-ratelimit-reset-tokens")) or 2 ** attempt)
                if wait > 300:
                    raise DailyLimitReached(f"{self.provider['name']} asks to wait {wait:.0f}s; the daily cap is probably used up.")
                self.sleep(wait + 0.25)
                continue
            if status >= 500 and attempt < self.max_retries:
                self.sleep(min(30.0, 2 ** attempt) + random.random())
                continue
            raise GroqError(status, text)
        raise GroqError(429, "still rate limited after retries")
