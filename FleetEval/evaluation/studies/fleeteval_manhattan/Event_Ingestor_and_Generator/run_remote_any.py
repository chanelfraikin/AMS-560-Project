"""
Backup experiment runner for EventStreamGenerator and EventIngestor
(supports running generator only, ingestor only, or both together, with or without LLM).

Usage:
    # Both together (without / with LLM)
    python3 run_remote_any.py
    python3 run_remote_any.py --llm-url https://<your-colab-tunnel>.trycloudflare.com

    # Generator only (without / with LLM)
    python3 run_remote_any.py --mode generator --output-file raw_stream.jsonl
    python3 run_remote_any.py --mode generator --llm-url https://<your-colab-tunnel>.trycloudflare.com --output-file raw_stream.jsonl

    # Ingestor only (without / with LLM)
    python3 run_remote_any.py --mode ingestor --input-file raw_stream.jsonl --output-file output_stream.jsonl
    python3 run_remote_any.py --mode ingestor --llm-url https://<your-colab-tunnel>.trycloudflare.com --input-file raw_stream.jsonl --output-file output_stream.jsonl
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import ast
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from contracts import Zones
from event_ingestor import DEFAULT_INGESTOR_CONFIG_PATH, EventIngestor, IngestorConfig
from event_stream_generator import EventStreamGenerator, GeneratorConfig

DEFAULT_RUN_CONFIG = "config.txt"
DEFAULT_INGESTOR_CONFIG = "file_event_ingestor_config.json"
DEFAULT_RAW_STREAM_FILE = "raw_stream.jsonl"


class ColabHTTPBackend:
    """HTTP client that auto-discovers the active model on any OpenAI-compatible or Ollama endpoint."""

    def __init__(self, base_url: str, model: Optional[str] = None, timeout: float = 30.0):
        raw_url = base_url.strip().rstrip("/")
        if raw_url.endswith("/chat/completions"):
            raw_url = raw_url[: -len("/chat/completions")]
        if raw_url.endswith("/v1"):
            raw_url = raw_url[: -len("/v1")]
        self.base_url = raw_url.rstrip("/")
        self.timeout = timeout
        self._count_lock = threading.Lock()
        self.call_count = 0
        self.success_count = 0
        self.error_count = 0
        self.last_error: Optional[str] = None
        self._explicit_model = model if (model and model.strip().lower() not in ("", "default", "auto")) else None
        self.model: str = self._explicit_model or self._discover_model()

    def _get_json(self, url: str, timeout: float = 15.0) -> Dict[str, Any]:
        req = urllib.request.Request(
            url,
            headers={"ngrok-skip-browser-warning": "true", "User-Agent": "EventPipeline/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "ngrok-skip-browser-warning": "true",
                "User-Agent": "EventPipeline/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _discover_model(self) -> str:
        """Query OpenAI-compatible /v1/models or Ollama /api/tags to pick the active model automatically."""
        try:
            data = self._get_json(f"{self.base_url}/v1/models")
            items = data.get("data") or []
            if items and isinstance(items, list):
                mid = items[0].get("id") or items[0].get("name")
                if mid:
                    return str(mid)
        except Exception:
            pass

        try:
            data = self._get_json(f"{self.base_url}/api/tags")
            models = data.get("models") or []
            if models and isinstance(models, list):
                mname = models[0].get("name") or models[0].get("model")
                if mname:
                    return str(mname)
        except Exception:
            pass

        return "default"

    def _ensure_model(self, force_refresh: bool = False) -> str:
        if self._explicit_model:
            return self._explicit_model
        if force_refresh or not self.model or self.model == "default":
            discovered = self._discover_model()
            if discovered and discovered != "default":
                self.model = discovered
        return self.model

    def _generate_text(self, system: str, user: str, max_tokens: int = 160) -> str:
        with self._count_lock:
            self.call_count += 1
        model_name = self._ensure_model()

        for attempt in range(2):
            # 1. OpenAI-compatible /v1/chat/completions
            try:
                data = self._post_json(
                    f"{self.base_url}/v1/chat/completions",
                    {
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "max_tokens": max_tokens,
                        "temperature": 0.2,
                    },
                )
                self.success_count += 1
                return str(data["choices"][0]["message"]["content"]).strip()
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
                self.last_error = f"HTTP {e.code}: {body[:200]}"
                if e.code in (400, 404) and attempt == 0 and not self._explicit_model:
                    model_name = self._ensure_model(force_refresh=True)
                    continue
            except Exception as e:
                self.last_error = str(e)

            # 2. Fallback to native Ollama /api/generate
            try:
                data = self._post_json(
                    f"{self.base_url}/api/generate",
                    {
                        "model": model_name,
                        "prompt": f"{system}\n\n{user}".strip(),
                        "stream": False,
                        "options": {"num_predict": max_tokens, "temperature": 0.2},
                    },
                )
                self.success_count += 1
                return str(data.get("response", "")).strip()
            except Exception as e:
                self.last_error = str(e)
                if attempt == 0 and not self._explicit_model:
                    model_name = self._ensure_model(force_refresh=True)
                    continue
                self.error_count += 1
                if self.error_count <= 3:
                    print(f"[LLM ERROR #{self.error_count}] {self.last_error}", flush=True)
                raise

        self.error_count += 1
        raise RuntimeError(self.last_error or "LLM request failed")

    def warmup(self) -> None:
        """Send one short request at startup to load the model onto Colab's GPU and verify connectivity."""
        print(f"Warming up Colab GPU model '{self.model}' at {self.base_url}...", flush=True)
        reply = self._generate_text("Reply with only the word READY.", "Ping", max_tokens=16)
        print(f"Colab LLM ready! Model='{self.model}' | Reply='{reply}'", flush=True)

    @staticmethod
    def _parse_json_lenient(raw: str) -> dict:
        text = raw.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1)
        else:
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                text = text[start : end + 1]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            cleaned = re.sub(r",\s*([}\]])", r"\1", text)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                parsed = ast.literal_eval(cleaned)
                if isinstance(parsed, dict):
                    return parsed
                raise

    def _call(self, system: str, user: str, schema: dict, max_tokens: int = 200) -> dict:
        raw = self._generate_text(
            system + f"\nReturn strictly valid JSON matching this schema: {json.dumps(schema)}",
            user,
            max_tokens=max_tokens,
        )
        return self._parse_json_lenient(raw)

    def write_report(self, event_desc: str, source_type: str, mention: set, fields: dict, error: str = "") -> str:
        system = "Write a single short realistic NYC event report post (1-2 sentences). Output only the post text."
        user = f"Source: {source_type}\nEvent: {event_desc}\nFields: {json.dumps(fields)}"
        if error:
            user += f"\nReflect this inaccuracy naturally: {error}"
        return self._generate_text(system, user, max_tokens=100)

    def extract(self, text: str, known_names: List[str]) -> dict:
        schema = {
            "event_type": "string or null",
            "location_name": "string from known_names or null",
            "start_time": "HH:MM 24h or null",
            "end_time": "HH:MM 24h or null",
            "magnitude": "integer or null",
        }
        system = "Extract NYC event details from the report. Return JSON only."
        user = f"Known locations: {json.dumps(known_names[:100])}\nReport: {text}"
        return self._call(system, user, schema, max_tokens=160)


def _load_dict_optional(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = ast.literal_eval(raw)
    return data if isinstance(data, dict) else {}


def _load_ingestor_config() -> IngestorConfig:
    for candidate in (Path(DEFAULT_INGESTOR_CONFIG), Path(DEFAULT_INGESTOR_CONFIG_PATH)):
        if candidate.exists():
            return IngestorConfig.from_file(candidate)
    return IngestorConfig(
        db_path="active_events.db",
        message_db_path="active_messages.db",
        debug=True,
        debug_db_path="debug_metrics.db",
        truth_db_path="event_truth.db",
        drop_duplicates=True,
    )


def _iter_stream(
    gen: EventStreamGenerator,
    gen_state: Dict[str, Any],
    runtime_limit: float,
    output_rate: float,
    realtime: bool,
) -> Iterator[Dict[str, Any]]:
    msgs_per_min = max(0.1, float(output_rate) * 60.0)
    if realtime:
        duration_min = float(runtime_limit) / 60.0 if runtime_limit > 0 else None
        yield from gen.generate_realtime(
            config_state=gen_state,
            duration_minutes=duration_min,
            messages_per_minute=msgs_per_min,
        )
    else:
        total_items = max(1, int(round(float(runtime_limit) * float(output_rate))))
        for _ in range(total_items):
            yield gen.generate_item(gen_state).to_dict()


def _iter_file_stream(input_file: str) -> Iterator[Dict[str, Any]]:
    with open(input_file, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def run(
    llm_url: Optional[str] = None,
    mode: str = "both",
    input_file: Optional[str] = None,
    output_file: Optional[str] = None,
) -> Dict[str, Any]:
    run_cfg = _load_dict_optional(DEFAULT_RUN_CONFIG)
    ing_cfg = _load_ingestor_config()

    run_gen = mode in ("both", "generator")
    run_ing = mode in ("both", "ingestor")

    runtime_limit = float(run_cfg.get("runtime_limit", 3600.0))
    output_rate = float(run_cfg.get("output_rate", 0.5))
    realtime = bool(run_cfg.get("realtime", True))
    seed = int(run_cfg.get("seed", 42))
    truth_db_path = str(run_cfg.get("db_path", "event_truth.db"))
    raw_stream_file = input_file or output_file or run_cfg.get("raw_stream_file", DEFAULT_RAW_STREAM_FILE)
    stream_file = (
        output_file
        if (output_file is not None and run_ing)
        else run_cfg.get("stream_file", "output_stream.jsonl")
    )
    batch_size = max(1, int(run_cfg.get("batch_size", 10)))
    log_interval = float(run_cfg.get("log_interval", 30.0))
    model_name = run_cfg.get("llm_model")

    backend: Optional[ColabHTTPBackend] = None
    if llm_url:
        backend = ColabHTTPBackend(base_url=llm_url, model=model_name)
        _os.environ["LLM_API_URL"] = backend.base_url
        _os.environ["OLLAMA_HOST"] = backend.base_url
        _os.environ["OPENAI_BASE_URL"] = f"{backend.base_url}/v1"
        backend.warmup()

    if "debug" in run_cfg:
        ing_cfg.debug = bool(run_cfg["debug"])
    if not ing_cfg.truth_db_path:
        ing_cfg.truth_db_path = truth_db_path

    # Ensure LLM is actively used by both generator and ingestor when --llm-url is supplied
    if backend is not None:
        if ing_cfg.LLM_usage <= 0.0:
            ing_cfg.LLM_usage = 0.5
            ing_cfg.use_llm = 0.5
        if ing_cfg.llm_usage_scale <= 0.0:
            ing_cfg.llm_usage_scale = 0.5

    cfg_gen_llm_scale = float(run_cfg.get("llm_usage_scale", 0.5))
    if backend is not None and cfg_gen_llm_scale <= 0.0:
        cfg_gen_llm_scale = 0.5
    elif backend is None:
        cfg_gen_llm_scale = 0.0

    zones = Zones()
    gen: Optional[EventStreamGenerator] = None
    gen_state: Dict[str, Any] = {}
    if run_gen:
        gen_cfg = GeneratorConfig(
            db_path=truth_db_path,
            text_backend="ollama" if backend is not None else str(run_cfg.get("text_backend", "template")),
            bank_path=str(run_cfg.get("bank_path", "")),
            target_concurrent_events=int(run_cfg.get("target_concurrent_events", 500)),
            max_concurrent_events=int(run_cfg.get("max_concurrent_events", 2500)),
            realtime=realtime,
            messages_per_minute=max(0.1, output_rate * 60.0),
            generator_workers=int(run_cfg.get("generator_workers", 64)),
            llm_concurrency=int(run_cfg.get("llm_concurrency", 8)),
        )
        gen = EventStreamGenerator(zones=zones, config=gen_cfg, seed=seed, backend=backend, db_path=truth_db_path)
        gen_state = {
            "debug": bool(ing_cfg.debug),
            "realtime": realtime,
            "messages_per_minute": max(0.1, output_rate * 60.0),
            "target_concurrent_events": gen_cfg.target_concurrent_events,
            "llm_usage_scale": cfg_gen_llm_scale,
            "generator_workers": gen_cfg.generator_workers,
        }
        if "source_types" in run_cfg:
            gen_state["source_types"] = run_cfg["source_types"]
        if "error_distribution" in run_cfg:
            gen_state["error_distribution"] = run_cfg["error_distribution"]

    ingestor: Optional[EventIngestor] = None
    if run_ing:
        ingestor = EventIngestor(zones=zones, config=ing_cfg, llm=backend, config_path=None)

    active_out_path = stream_file if run_ing else raw_stream_file
    out_fh = open(active_out_path, "w", encoding="utf-8") if active_out_path else None
    batch: List[Dict[str, Any]] = []
    total_generated = 0
    total_ingested = 0
    generator_llm_used = 0
    ingestor_llm_used = 0
    start_wall = time.monotonic()
    last_log = start_wall

    def _get_llm_counts() -> Dict[str, Any]:
        parsed_llm = (
            int(getattr(ingestor.extract, "n_llm", 0) or getattr(ingestor.extract, "n_live", 0))
            if ingestor is not None
            else 0
        )
        effective_ing_llm = max(ingestor_llm_used, parsed_llm)
        return {
            "model": backend.model if backend is not None else None,
            "generator_llm_used": generator_llm_used,
            "ingestor_llm_used": effective_ing_llm,
            "total_llm_items": generator_llm_used + effective_ing_llm,
            "llm_api_calls": backend.call_count if backend is not None else 0,
            "llm_api_success": backend.success_count if backend is not None else 0,
            "llm_api_errors": backend.error_count if backend is not None else 0,
        }

    def _flush() -> None:
        nonlocal total_ingested, ingestor_llm_used
        if not batch or ingestor is None:
            return
        records = ingestor.ingest_messages(batch)
        total_ingested += len(records)
        for rec in records:
            llm_flag = str((rec.get("payload") or {}).get("llm_generated", "no")).lower()
            if llm_flag in ("yes", "parsed_only", "1", "true"):
                ingestor_llm_used += 1
        if out_fh is not None:
            for rec in records:
                out_fh.write(json.dumps(rec, default=str) + "\n")
            out_fh.flush()
        batch.clear()

    try:
        source_iter = (
            _iter_stream(gen, gen_state, runtime_limit, output_rate, realtime)
            if gen is not None
            else _iter_file_stream(str(raw_stream_file))
        )
        for item in source_iter:
            if gen is not None:
                total_generated += 1
                if (item.get("debug") or {}).get("is_llm_generated") == 1:
                    generator_llm_used += 1

            if ingestor is not None:
                batch.append(item)
                if len(batch) >= batch_size:
                    _flush()
            elif out_fh is not None:
                out_fh.write(json.dumps(item, default=str) + "\n")
                out_fh.flush()

            now_wall = time.monotonic()
            if log_interval > 0 and (now_wall - last_log) >= log_interval:
                elapsed_min = (now_wall - start_wall) / 60.0
                llm_counts = _get_llm_counts()
                parts = [f"[{elapsed_min:5.1f}m]"]
                if gen is not None:
                    parts.append(f"generated={total_generated} | truth_events={gen.db.count_events()}")
                if ingestor is not None:
                    parts.append(f"ingested={total_ingested} | active_events={len(ingestor.store)}")
                parts.append(
                    f"llm_used={llm_counts['total_llm_items']} "
                    f"(gen={llm_counts['generator_llm_used']}, ing={llm_counts['ingestor_llm_used']}, "
                    f"api_ok={llm_counts['llm_api_success']}/{llm_counts['llm_api_calls']})"
                )
                if ingestor is not None:
                    parts.append(f"summary={json.dumps(ingestor.summary(), default=str)}")
                print(" | ".join(parts), flush=True)
                last_log = now_wall

        _flush()
        llm_counts = _get_llm_counts()
        result: Dict[str, Any] = {
            "mode": mode,
            "llm_url": llm_url,
            "elapsed_seconds": round(time.monotonic() - start_wall, 2),
            "llm_usage_counts": llm_counts,
        }
        if gen is not None:
            result["total_generated"] = total_generated
            result["truth_db_events"] = gen.db.count_events()
        if ingestor is not None:
            result["total_ingested"] = total_ingested
            result["active_events_count"] = len(ingestor.store)
            result["ingestor_summary"] = ingestor.summary()
        return result
    finally:
        if out_fh is not None:
            out_fh.close()
        if ingestor is not None:
            ingestor.close()
        if gen is not None:
            gen.db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NYC event stream simulation and/or ingestor.")
    parser.add_argument(
        "--mode",
        choices=["both", "generator", "ingestor"],
        default="both",
        help="Run 'both' together (default), or run 'generator' or 'ingestor' separately.",
    )
    parser.add_argument(
        "--llm-url",
        default=None,
        help="Public URL of the LLM API hosted on Google Colab (omit to run without external LLM).",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help=f"Input JSONL stream file when --mode ingestor is used (default: {DEFAULT_RAW_STREAM_FILE}).",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Output JSONL file path (defaults to raw_stream.jsonl for generator, output_stream.jsonl for ingestor/both).",
    )
    args = parser.parse_args()
    summary = run(
        llm_url=args.llm_url,
        mode=args.mode,
        input_file=args.input_file,
        output_file=args.output_file,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
