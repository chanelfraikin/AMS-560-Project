"""
End-to-end demo of the connected system on ONE scenario.

Two-step workflow:
  1) Run the notebook (ipynb) that starts the model server and prints a public LLM link.
  2) Run the whole system against that link:

    python -I src/run_system.py https://xxxx.trycloudflare.com
    python -I src/run_system.py --llm-url https://xxxx.trycloudflare.com
    python -I src/run_system.py https://xxxx.trycloudflare.com --attr end_time --condition stale --policy confidence
    python -I src/run_system.py                       # no link -> regex (mock) extractor, as before

Prints, for the chosen policy, what the controller saw and did at every 15-minute step,
then compares all four verification policies and the oracle on the same scenario.
Component wiring lives in experiment_harness.System.run; this file only displays it.
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
import argparse
import ast
import json
import re
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from contracts import ATTRS, fmt_time
from event_stream_generator import ErrorSpec
from experiment_harness import Runner, default_scenario
from fleet_controller import POLICIES

try:
    from run_remote import ColabHTTPBackend as _BaseColabHTTPBackend
except ImportError:
    class _BaseColabHTTPBackend:
        """Fallback HTTP client matching run_remote.ColabHTTPBackend."""

        def __init__(self, base_url: str, model: Optional[str] = None, timeout: float = 60.0):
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
                    raise

            self.error_count += 1
            raise RuntimeError(self.last_error or "LLM request failed")

        def warmup(self) -> None:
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


class MemoizedColabBackend(_BaseColabHTTPBackend):
    """Wraps run_remote.ColabHTTPBackend with extraction memoization for multi-policy runs."""

    def __init__(self, base_url: str, model: Optional[str] = None, timeout: float = 90.0):
        super().__init__(base_url=base_url, model=model, timeout=timeout)
        self._memo: Dict[str, dict] = {}
        self.memo_hits = 0
        self._memo_lock = threading.Lock()

    @property
    def endpoint(self) -> str:
        return self.base_url

    def describe(self) -> str:
        return f"colab-http:{self.model}"

    def extract(self, text: str, known_names: List[str]) -> dict:
        key = text.strip()
        with self._memo_lock:
            if key in self._memo:
                self.memo_hits += 1
                return dict(self._memo[key])
        out = super().extract(text, known_names)
        with self._memo_lock:
            self._memo[key] = dict(out)
        return out


# ---------------------------------------------------------------- LLM link plumbing
def normalize_link(link: str) -> str:
    """'https://x.trycloudflare.com/v1' or '.../api/chat' -> 'https://x.trycloudflare.com'."""
    link = link.strip().rstrip("/")
    if not re.match(r"^https?://", link):
        link = "https://" + link
    return re.sub(r"/(api/chat|v1/chat/completions|v1|api)$", "", link)


def install_llm_link(link: str, kind: str, model: str | None) -> MemoizedColabBackend:
    """Route all EventIngestor and EventStreamGenerator LLM backend calls through ColabHTTPBackend."""
    import llm_backend

    endpoint = normalize_link(link)
    backend = MemoizedColabBackend(base_url=endpoint, model=model, timeout=90.0)

    _os.environ["LLM_API_URL"] = backend.base_url
    _os.environ["OLLAMA_HOST"] = backend.base_url
    _os.environ["OPENAI_BASE_URL"] = f"{backend.base_url}/v1"

    original = llm_backend.make_backend

    def patched(k, model=None, endpoint=None, **kw):
        if k in ("ollama", "vllm", "colab", "remote"):
            return backend
        return original(k, model, endpoint, **kw)

    llm_backend.make_backend = patched
    return backend


def check_link(backend: MemoizedColabBackend) -> None:
    """Warm up the remote model (like run_remote.py) and verify extraction before starting."""
    try:
        backend.warmup()
        probe = "concert at Madison Square Garden ends 7:30 PM, crowd of 1,500"
        out = backend.extract(probe, ["Madison Square Garden"])
    except Exception as e:
        raise SystemExit(
            f"LLM link check failed: {e}\n"
            f"Check that the Colab notebook is still running and reachable at {backend.base_url}."
        )
    print(f"LLM link OK ({backend.describe()} @ {backend.endpoint}) -> {out}\n")


def configure_system_for_llm(cfg, kind: str, use_llm_generator: bool = False) -> None:
    """Point IngestorConfig (and optionally GeneratorConfig) inside SystemConfig at the remote backend."""
    from event_ingestor import IngestorConfig
    from event_stream_generator import GeneratorConfig

    ing_target = next((v for v in vars(cfg).values() if isinstance(v, IngestorConfig)), None)
    if ing_target is None:
        raise SystemExit(
            "Could not find an IngestorConfig inside SystemConfig. Open experiment_harness.py, "
            f"find where EventIngestor is built, and set its config's `extractor` to '{kind}'."
        )
    ing_target.extractor = kind

    if use_llm_generator:
        gen_target = next((v for v in vars(cfg).values() if isinstance(v, GeneratorConfig)), None)
        if gen_target is not None:
            gen_target.text_backend = kind


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("llm_link", nargs="?", default=None,
                    help="public URL printed by the notebook (omit to use the regex mock extractor)")
    ap.add_argument("--llm-url", dest="llm_url_flag", default=None,
                    help="alias for llm_link matching run_remote.py")
    ap.add_argument("--kind", default="ollama", choices=["ollama", "vllm"],
                    help="backend tag passed to make_backend (ColabHTTPBackend handles both endpoints automatically)")
    ap.add_argument("--model", default=None, help="model name on the server (auto-discovered if omitted)")
    ap.add_argument("--llm-generator", action="store_true",
                    help="also use the remote LLM to generate synthetic report text in EventStreamGenerator")
    ap.add_argument("--attr", default="location", choices=ATTRS)
    ap.add_argument("--size", default="medium", choices=["small", "medium", "large"])
    ap.add_argument("--condition", default="contradictory", choices=["single", "duplicated", "stale", "contradictory"])
    ap.add_argument("--policy", default="decision_aware", choices=POLICIES)
    ap.add_argument("--magnitude", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="total verifications per scenario (default: 1 per step)")
    args = ap.parse_args(argv)

    from experiment_harness import SystemConfig
    cfg = SystemConfig()
    cfg.ctrl.budget_total = args.budget

    link = args.llm_link or args.llm_url_flag
    backend = None
    if link:
        backend = install_llm_link(link, args.kind, args.model)
        check_link(backend)
        configure_system_for_llm(cfg, args.kind, use_llm_generator=args.llm_generator)
    else:
        print("No LLM link given: using the regex (mock) extractor.\n")

    runner = Runner(cfg)
    zones = runner.sh.zones
    sc = default_scenario(args.magnitude)
    ev = sc.true_event
    spec = ErrorSpec(args.attr, args.size, args.condition)
    print(f"TRUE EVENT : {ev.describe(zones)}")
    print(f"ERROR      : {spec}   POLICY: {args.policy}   window {sc.start:%a %Y-%m-%d %H:%M}-{sc.end:%H:%M}")
    print(f"EXTRACTOR  : {backend.describe() if backend else 'mock regex'}\n")

    res = runner.run(sc, spec, args.policy, args.seed)
    print(f"{'step':>4} {'time':>5} {'P(ex)':>5} {'location (MAP)':22s} {'end':>8} {'mag':>6} "
          f"{'R_loc':>7} {'R_end':>7} {'R_mag':>7} {'verify':9s} {'pred$':>7} {'real$':>7} {'unmet':>5}")
    for l in res.logs:
        bm = l.belief_map
        s = l.sensitivities
        loc = zones.label(bm["location"]) if bm.get("location") is not None else "-"
        end = fmt_time(bm["end_time"]) if bm.get("end_time") is not None else "-"
        mag = f"{bm['magnitude']:,}" if bm.get("magnitude") is not None else "-"
        print(f"{l.step:4d} {l.time:%H:%M} {l.exists:5.2f} {loc[:22]:22s} {end:>8} {mag:>6} "
              f"{s['location']['R']:7,.0f} {s['end_time']['R']:7,.0f} {s['magnitude']['R']:7,.0f} "
              f"{','.join(a[:3] for a in l.verify_requests) or '-':9s} {l.predicted_cost:7,.0f} {l.realized_cost:7,.0f} {l.unmet:5d}")
    print(f"\n{res.n_reports} reports ({res.n_corrupt} corrupt), {res.n_verify} verifications; "
          f"true cost ${res.true_cost:,.0f}, oracle ${res.oracle_cost:,.0f}, regret ${res.regret:,.0f}\n")

    print(f"{'policy':15s} {'true cost':>10} {'regret':>8} {'verify':>6} {'loc ok':>6} {'time err':>8} {'mag err':>7} {'demand MAE':>10}")
    for pol in list(POLICIES) + ["oracle"]:
        r = runner.run(sc, spec, pol, args.seed)
        print(f"{pol:15s} {r.true_cost:10,.0f} {r.regret:8,.0f} {r.n_verify:6d} {r.loc_correct:6.0f} "
              f"{r.time_err_min:8.0f} {r.mag_rel_err:7.2f} {r.demand_mae:10.2f}")

    if backend:
        print(
            f"\nLLM: {len(backend._memo)} unique messages extracted, {backend.memo_hits} repeat reads served from memory "
            f"(total API calls: {backend.call_count}, ok: {backend.success_count}, errors: {backend.error_count})."
        )


if __name__ == "__main__":
    main()