"""OpenAI-compatible & Ollama HTTP client for a live Colab tunnel endpoint."""
from __future__ import annotations

import ast
import json
import os
import re
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Set
import urllib.error
import urllib.request


def _strip_endpoint_suffix(url: str) -> str:
    clean = url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        clean = clean[: -len("/chat/completions")]
    if clean.endswith("/v1"):
        clean = clean[: -len("/v1")]
    return clean.rstrip("/")


def _normalize_v1_url(url: str) -> str:
    root = _strip_endpoint_suffix(url)
    return f"{root}/v1"


def _parse_json_lenient(raw: str) -> Dict[str, Any]:
    """Decode a JSON object even if wrapped in markdown fences or trailing commas."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Empty response from LLM backend")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        parsed = ast.literal_eval(cleaned)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not decode JSON object from LLM output: {text[:200]!r}")


def discover_remote_model(base_url: str, fallback: str = "qwen2.5:7b", timeout: float = 15.0) -> str:
    """Query OpenAI-compatible /v1/models or Ollama /api/tags to pick the active model."""
    root = _strip_endpoint_suffix(base_url)
    headers = {"Accept": "application/json", "ngrok-skip-browser-warning": "true", "User-Agent": "EventPipeline/1.0"}

    try:
        req = urllib.request.Request(f"{root}/v1/models", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("data") or []
        if items and isinstance(items, list) and isinstance(items[0], dict):
            mid = items[0].get("id") or items[0].get("name")
            if mid:
                return str(mid)
    except Exception:
        pass

    try:
        req = urllib.request.Request(f"{root}/api/tags", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models") or []
        if models and isinstance(models, list) and isinstance(models[0], dict):
            mname = models[0].get("name") or models[0].get("model")
            if mname:
                return str(mname)
    except Exception:
        pass

    return fallback


class RemoteColabLLMBackend:
    """HTTP client implementing the backend methods expected by EventStreamGenerator and EventIngestor."""

    def __init__(
        self,
        base_url: str,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: int = 2,
    ):
        self.root_url = _strip_endpoint_suffix(base_url)
        self.base_url = f"{self.root_url}/v1"
        env_timeout = os.environ.get("REMOTE_LLM_TIMEOUT")
        self.timeout = float(timeout if timeout is not None else (env_timeout or 90.0))
        self.max_retries = max(0, int(max_retries))

        self._count_lock = threading.Lock()
        self.call_count = 0
        self.success_count = 0
        self.error_count = 0
        self.last_error: Optional[str] = None

        self._explicit_model = (
            model.strip() if (model and model.strip().lower() not in ("", "default", "auto")) else None
        )
        self.model: str = self._explicit_model or discover_remote_model(self.root_url, fallback="default")

    def _ensure_model(self, force_refresh: bool = False) -> str:
        if self._explicit_model:
            return self._explicit_model
        if force_refresh or not self.model or self.model == "default":
            discovered = discover_remote_model(self.root_url, fallback="default")
            if discovered and discovered != "default":
                self.model = discovered
        return self.model

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "ngrok-skip-browser-warning": "true",
                "User-Agent": "EventPipeline/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _generate_text(
        self,
        system: str,
        user: str,
        max_tokens: int = 256,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> str:
        with self._count_lock:
            self.call_count += 1
        model_name = self._ensure_model()

        for attempt in range(max(2, self.max_retries + 1)):
            # 1. Try OpenAI-compatible /v1/chat/completions
            try:
                chat_payload: Dict[str, Any] = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "max_tokens": int(max_tokens),
                    "temperature": float(temperature),
                    "stream": False,
                }
                if json_mode:
                    chat_payload["response_format"] = {"type": "json_object"}
                data = self._post_json(f"{self.root_url}/v1/chat/completions", chat_payload)
                with self._count_lock:
                    self.success_count += 1
                return str(data["choices"][0]["message"]["content"]).strip()
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
                self.last_error = f"HTTP {exc.code}: {body[:200]}"
                if exc.code in (400, 404) and attempt == 0 and not self._explicit_model:
                    model_name = self._ensure_model(force_refresh=True)
                    continue
            except (TimeoutError, socket.timeout, urllib.error.URLError, Exception) as exc:
                self.last_error = repr(exc)

            # 2. Fallback to native Ollama /api/generate
            try:
                ollama_payload: Dict[str, Any] = {
                    "model": model_name,
                    "prompt": f"{system}\n\n{user}".strip(),
                    "stream": False,
                    "options": {"num_predict": int(max_tokens), "temperature": float(temperature)},
                }
                if json_mode:
                    ollama_payload["format"] = "json"
                data = self._post_json(f"{self.root_url}/api/generate", ollama_payload)
                with self._count_lock:
                    self.success_count += 1
                return str(data.get("response", "")).strip()
            except Exception as exc:
                self.last_error = repr(exc)
                if attempt == 0 and not self._explicit_model:
                    model_name = self._ensure_model(force_refresh=True)
                    continue
                time.sleep(0.4 * (attempt + 1))

        with self._count_lock:
            self.error_count += 1
            err_n = self.error_count
        if err_n <= 3:
            print(f"[LLM ERROR #{err_n}] {self.last_error}", flush=True)
        raise RuntimeError(self.last_error or "LLM request failed")

    def warmup(self) -> None:
        """Send one short request at startup so Colab loads the model onto GPU before simulation starts."""
        print(f"[LLM] Warming up Colab GPU model '{self.model}' at {self.root_url}...", flush=True)
        reply = self._generate_text("Reply with only the word READY.", "Ping", max_tokens=16, temperature=0.0)
        print(f"[LLM] Colab LLM ready! Model='{self.model}' | Reply='{reply}'", flush=True)

    # ---- Interface for EventIngestor (_llm_json calls backend._call(prompt) or _call(system, user, schema)) ----
    def _call(
        self,
        system_or_prompt: str,
        user: Optional[str] = None,
        schema: Optional[dict] = None,
        max_tokens: int = 512,
    ) -> dict:
        if user is None:
            system = "Return strictly valid JSON only."
            prompt = system_or_prompt
        elif schema is None:
            system = "Return strictly valid JSON only."
            prompt = (
                f"{system_or_prompt}\nReturn strictly valid JSON matching this schema: {json.dumps(user)}"
                if isinstance(user, dict)
                else f"{system_or_prompt}\n\n{user}"
            )
        else:
            system = (
                f"{system_or_prompt}\nReturn strictly valid JSON matching this schema: "
                f"{json.dumps(schema, separators=(',', ':'))}"
            )
            prompt = user

        raw = self._generate_text(
            system=system,
            user=prompt,
            max_tokens=max_tokens,
            json_mode=True,
            temperature=0.0,
        )
        return _parse_json_lenient(raw)

    # ---- Interface for EventStreamGenerator (storyline event invention) ----
    def complete(self, prompt: str) -> str:
        return self._generate_text(
            system="Return strictly valid JSON only.",
            user=prompt,
            max_tokens=300,
            json_mode=True,
            temperature=0.7,
        )

    # ---- Interface for EventStreamGenerator (report text rendering) ----
    def write_report(
        self,
        event_desc: str,
        source_type: str,
        mention: Set[str],
        fields: Dict[str, Any],
        error: str = "",
    ) -> str:
        style = {
            "twitter": "a casual, concise social media post (under 220 chars)",
            "news": "a one-sentence local transit news update",
            "feed": "a structured venue/city ops telemetry alert",
            "trusted": "an official NYC transit/venue bulletin",
        }.get(source_type, "a short transit report")

        ordered_keys = [k for k in ("venue", "type", "time", "mag") if k in fields]
        must_include = [f"{k}={fields[k]}" for k in ordered_keys]
        system = (
            f"Write {style} (1-2 sentences). Include all provided facts verbatim. "
            "Output ONLY the message text with no quotes or preamble."
        )
        user = f"Event: {event_desc}\nRequired facts: {', '.join(must_include)}"
        if error:
            user += f"\nReflect this inaccuracy naturally without mentioning errors: {error}"

        raw = self._generate_text(
            system=system,
            user=user,
            max_tokens=110,
            json_mode=False,
            temperature=0.6,
        )
        cleaned = " ".join(raw.splitlines()).strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            cleaned = cleaned[1:-1].strip()
        return cleaned

    def extract(self, text: str, known_names: Optional[List[str]] = None) -> dict:
        schema = {
            "event_type": "string or null",
            "location_name": "string from known_names or null",
            "start_time": "HH:MM 24h or null",
            "end_time": "HH:MM 24h or null",
            "magnitude": "integer or null",
        }
        system = "Extract NYC event details from the report. Return JSON only."
        user = f"Known locations: {json.dumps((known_names or [])[:100])}\nReport: {text}"
        return self._call(system, user, schema, max_tokens=180)


ColabHTTPBackend = RemoteColabLLMBackend