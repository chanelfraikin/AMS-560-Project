"""Run EventStreamGenerator, EventIngestor, and Manhattan FleetPy simulation together or independently.

Usage:
    # Full end-to-end pipeline live as events are generated & ingested (default: event_aware)
    python3 run_everything.py --llm-url https://<your-colab-tunnel>.trycloudflare.com
    python3 run_everything.py --llm-provider gemini --llm-model gemini-3.5-flash-lite

    # Downstream FleetPy simulation only:
    #   1) "After it ingests": replay pre-ingested event snapshots from output_stream.jsonl
    python3 run_everything.py --mode simulation --input-file output_stream.jsonl
    #   2) "As it ingests": feed FleetPy from a live in-memory generator + ingestor stream
    python3 run_everything.py --mode simulation --llm-provider gemini

    # Generator only (without / with LLM — controlled by llm_usage_scale in config.txt)
    python3 run_everything.py --mode generator --output-file raw_stream.jsonl
    python3 run_everything.py --mode generator --output-file raw_stream.jsonl --llm-provider gemini
    python3 run_everything.py --mode generator --llm-url https://<your-colab-tunnel>.trycloudflare.com
    # Run generator-only for 60 simulated minutes (1 hour)
    python3 run_everything.py --mode generator --llm-provider gemini --sim-minutes 60

    # Ingestor only (from raw_stream.jsonl, or live in-memory generator if --input-file is omitted)
    python3 run_everything.py --mode ingestor --input-file raw_stream.jsonl --output-file output_stream.jsonl
    python3 run_everything.py --mode ingestor --output-file output_stream.jsonl --llm-provider gemini
    python3 run_everything.py --mode ingestor --llm-url https://<your-colab-tunnel>.trycloudflare.com

    GEMINI API KEY:
    1) Bash/Zsh:   export GEMINI_API_KEY="your-api-key"
    2) PowerShell: $env:GEMINI_API_KEY="your-api-key"
"""
from __future__ import annotations

import argparse
import csv
import functools
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
EVENT_DIR = STUDY / "Event_Ingestor_and_Generator"
FLEETPY_ROOT = ROOT / "FleetPy"

sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(EVENT_DIR))
sys.path.insert(0, str(FLEETPY_ROOT))

from gemini_llm_client import DEFAULT_GEMINI_MODEL  # noqa: E402
from live_event_bridge import (  # noqa: E402
    LiveEventSimulationBridge,
    install_fleetpy_hooks,
    resolve_config_path,
    resolve_processed_data_dir,
)
from remote_llm_client import discover_remote_model  # noqa: E402

PROCESSED_DATA_DIR = resolve_processed_data_dir(STUDY)
_ACTIVE_BRIDGE_FOR_DIAG: Optional[LiveEventSimulationBridge] = None


def _resolve_user_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if "Microsoft VS Code" in str(Path.cwd()):
        return (STUDY / p).resolve()
    return p.resolve()


def _resolve_processed_dir(data_dir: Path) -> Path:
    """Locate the directory containing processed artifacts (`fare.npy`, `zones.csv`, etc.)."""
    candidates = (
        data_dir,
        PROCESSED_DATA_DIR,
        STUDY.parents[1] / "data" / "processed",
        ROOT / "evaluation" / "data" / "processed",
        ROOT / "data" / "processed",
        EVENT_DIR,
        STUDY,
    )
    for candidate in candidates:
        p = Path(candidate)
        if (p / "fare.npy").is_file() or (p / "zones.csv").is_file():
            return p.resolve()
    return data_dir.resolve()


def _resolve_zones_csv(
    bridge: LiveEventSimulationBridge,
    zones_path: Optional[Path],
    proc_dir: Path,
) -> Optional[Path]:
    """Locate the active `zones.csv` file used by the bridge."""
    bridge_zones = getattr(bridge, "zones", None)
    candidates = (
        zones_path,
        getattr(bridge_zones, "path", None),
        getattr(bridge_zones, "zones_path", None),
        proc_dir / "zones.csv",
        PROCESSED_DATA_DIR / "zones.csv",
        EVENT_DIR / "zones.csv",
        STUDY / "zones.csv",
    )
    for candidate in candidates:
        if candidate is not None:
            p = Path(candidate)
            if p.is_file():
                return p.resolve()
    return None


def _patch_contracts_paths(proc_dir: Path, zones_csv: Optional[Path]) -> None:
    """Point `contracts.PROC` and `contracts.Zones()` to the resolved processed data directory."""
    try:
        import contracts
    except ImportError:
        return

    old_proc = getattr(contracts, "PROC", None)
    if proc_dir.is_dir():
        contracts.PROC = proc_dir
        if old_proc is not None:
            old_proc_path = Path(old_proc)
            for attr_name, attr_val in list(vars(contracts).items()):
                if isinstance(attr_val, (str, Path)):
                    p = Path(attr_val)
                    try:
                        rel = p.relative_to(old_proc_path)
                        candidate = proc_dir / rel
                        if candidate.exists():
                            setattr(contracts, attr_name, candidate if isinstance(attr_val, Path) else str(candidate))
                    except ValueError:
                        pass

    if zones_csv is None or not zones_csv.is_file():
        return

    for z_attr in ("ZONES_CSV", "ZONES_PATH", "DEFAULT_ZONES_PATH"):
        if hasattr(contracts, z_attr):
            cur = getattr(contracts, z_attr)
            setattr(contracts, z_attr, zones_csv if isinstance(cur, Path) else str(zones_csv))

    zones_cls = getattr(contracts, "Zones", None)
    if zones_cls is None:
        return
    orig_init = zones_cls.__init__
    if getattr(orig_init, "_zones_path_patched", False):
        return

    sig = inspect.signature(orig_init)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    first_param = params[0] if params else None

    @functools.wraps(orig_init)
    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if first_param is not None:
            pname = first_param.name
            if not args and pname not in kwargs:
                default_val = first_param.default
                if (
                    default_val is inspect.Parameter.empty
                    or default_val is None
                    or not Path(default_val).exists()
                ):
                    kwargs[pname] = str(zones_csv)
            elif args and (args[0] is None or not Path(args[0]).exists()):
                args = (str(zones_csv), *args[1:])
            elif pname in kwargs and (kwargs[pname] is None or not Path(kwargs[pname]).exists()):
                kwargs[pname] = str(zones_csv)
        orig_init(self, *args, **kwargs)

    _patched_init._zones_path_patched = True  # type: ignore[attr-defined]
    zones_cls.__init__ = _patched_init


def _resolve_optional_io(
    mode: str,
    input_file: Optional[str],
    output_file: Optional[str],
) -> tuple[Optional[Path], Optional[Path]]:
    in_path = _resolve_user_path(input_file) if input_file else None
    out_path = _resolve_user_path(output_file) if output_file else None

    if mode == "generator" and out_path is None:
        out_path = STUDY / "raw_stream.jsonl"

    if mode == "ingestor":
        if in_path is None:
            for candidate in (Path("raw_stream.jsonl"), STUDY / "raw_stream.jsonl", EVENT_DIR / "raw_stream.jsonl"):
                if candidate.exists():
                    in_path = candidate.resolve()
                    break
        if out_path is None:
            out_path = STUDY / "output_stream.jsonl"

    if mode == "simulation" and in_path is None:
        for candidate in (Path("output_stream.jsonl"), STUDY / "output_stream.jsonl", EVENT_DIR / "output_stream.jsonl"):
            if candidate.exists():
                in_path = candidate.resolve()
                break

    return in_path, out_path


def _is_preingested_event_file(path: Optional[Path]) -> bool:
    """Return True if `path` is a JSONL file of already-ingested event snapshots rather than raw reports."""
    if path is None or not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    return False
                if "events" in obj or "active_events" in obj:
                    return True
                if "event_id" in obj and "location" in obj and "text" not in obj:
                    return True
                return False
    except Exception:
        return False
    return False


def _install_preingested_replay(bridge: LiveEventSimulationBridge, snapshot_path: Path, sim_date: str) -> int:
    """Feed pre-ingested event snapshots from `snapshot_path` into `bridge.ingestor.store` as sim time advances."""
    import pandas as pd
    from event_ingestor import EventRecord

    def _parse_ts(val: Any) -> Optional[pd.Timestamp]:
        if val is None or (isinstance(val, str) and not val.strip()):
            return None
        ts = pd.Timestamp(val)
        if pd.isna(ts):
            return None
        return ts.tz_convert(None) if ts.tzinfo is not None else ts

    base_day = pd.Timestamp(sim_date).normalize()
    timeline: List[tuple[pd.Timestamp, List[Dict[str, Any]], bool]] = []

    with snapshot_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            if "events" in obj or "active_events" in obj:
                ev_list = obj.get("events") if "events" in obj else obj.get("active_events")
                ts_raw = (
                    obj.get("sim_timestamp")
                    or obj.get("time")
                    or obj.get("timestamp")
                    or obj.get("sim_time")
                )
                ts = _parse_ts(ts_raw) or base_day
                timeline.append((ts, list(ev_list or []), True))
            elif "event_id" in obj and "location" in obj:
                ts_raw = obj.get("last_updated") or obj.get("time_start") or obj.get("first_seen")
                ts = _parse_ts(ts_raw) or base_day
                timeline.append((ts, [obj], False))

    timeline.sort(key=lambda item: item[0])
    if timeline:
        day_shift = base_day - timeline[0][0].floor("D")
        if day_shift != pd.Timedelta(0):
            shifted_timeline: List[tuple[pd.Timestamp, List[Dict[str, Any]], bool]] = []
            for ts, ev_dicts, is_full_snapshot in timeline:
                shifted_evs: List[Dict[str, Any]] = []
                for ev in ev_dicts:
                    ev_copy = dict(ev)
                    for k in ("time_start", "time_end", "first_seen", "last_updated"):
                        parsed_k = _parse_ts(ev_copy.get(k))
                        if parsed_k is not None:
                            ev_copy[k] = (parsed_k + day_shift).isoformat()
                    shifted_evs.append(ev_copy)
                shifted_timeline.append((ts + day_shift, shifted_evs, is_full_snapshot))
            timeline = shifted_timeline

    cursor = {"idx": 0}

    def _apply_until(sim_seconds: float) -> List[Dict[str, Any]]:
        now_ts = base_day + pd.Timedelta(seconds=float(sim_seconds))
        while cursor["idx"] < len(timeline) and timeline[cursor["idx"]][0] <= now_ts:
            snap_ts, ev_dicts, is_full_snapshot = timeline[cursor["idx"]]
            cursor["idx"] += 1
            seen_ids = set()
            for ev in ev_dicts:
                eid = str(ev.get("event_id") or "")
                if not eid:
                    continue
                seen_ids.add(eid)
                t_start = _parse_ts(ev.get("time_start"))
                t_end = _parse_ts(ev.get("time_end"))
                rec = EventRecord(
                    event_id=eid,
                    event_type=str(ev.get("event_type") or "other"),
                    location=int(ev["location"]) if ev.get("location") is not None else None,
                    start_time=t_start,
                    end_time=t_end,
                    magnitude=int(ev["magnitude"]) if ev.get("magnitude") is not None else None,
                    confidence=float(ev.get("confidence_level", ev.get("confidence", 0.5))),
                    attr_confidence=dict(ev.get("attr_confidence") or {}),
                    status=str(ev.get("status") or "active"),
                    first_seen=t_start or snap_ts,
                    last_updated=snap_ts,
                )
                bridge.ingestor.store.upsert(rec)
            if is_full_snapshot:
                for active_rec in list(bridge.ingestor.store.active()):
                    if active_rec.event_id not in seen_ids:
                        bridge.ingestor.store.drop(active_rec.event_id, "snapshot_ended", snap_ts)
        bridge._last_published_events = bridge.ingestor.store.snapshot()
        return bridge._last_published_events

    for hook_name in ("advance_to", "sync_to_sim_time", "step_to", "on_sim_step"):
        if hasattr(bridge, hook_name):
            setattr(bridge, hook_name, _apply_until)

    _apply_until(0.0)
    return len(timeline)


def _resolve_scenario_files(
    scenarios_dir: Path,
    repositioning: str,
    forecaster: str,
    repeat: bool,
    explicit_stem: Optional[str] = None,
) -> tuple[str, Path, Path]:
    """Select matching `constant_config_<stem>.yaml` and `<stem>.csv` in `scenarios/` like `run_greedy_repositioning.py`."""
    if explicit_stem:
        stem = explicit_stem
    else:
        stem = {
            "myopic": "repo_greedy_tlc_15min",
            "DummyZoneForecast": "repo_greedy_dummy_tlc_15min",
            "GaussianNoiseForecast": "repo_greedy_gaussian_tlc_15min",
            "XGBoostDemandForecast": "repo_greedy_xgboost_tlc_15min",
        }[forecaster]
        if repositioning == "event_aware":
            stem = "repo_event_xgboost_tlc_15min"

    suffix = "_repeat.csv" if repeat else ".csv"
    cfg_path = scenarios_dir / f"constant_config_{stem}.yaml"
    csv_path = scenarios_dir / f"{stem}{suffix}"
    if cfg_path.is_file() and csv_path.is_file():
        return stem, cfg_path, csv_path

    raise FileNotFoundError(f"Scenario files not found: {cfg_path} and {csv_path}")


def _resolve_study_subdir(subpath: str) -> Path:
    """Resolve a study subdirectory (e.g. 'results/manhattan_basic_seed0'), checking FleetPy fallback too."""
    primary = STUDY / subpath
    if primary.exists():
        return primary
    alt = FLEETPY_ROOT / "studies" / "fleeteval_manhattan" / subpath
    if alt.exists():
        return alt
    return primary


def _attach_llm_diagnostics(bridge: LiveEventSimulationBridge, llm_url: Optional[str]) -> Dict[str, Any]:
    """Thread-safely wrap LLM backend methods to record per-component call counts, latencies, and errors."""
    gen_scale = float(bridge.gen_state.get("llm_usage_scale", 0.0))
    ing_usage = float(getattr(bridge.ingestor.cfg, "LLM_usage", 0.0))
    diag_lock = threading.Lock()

    backend_url = (
        getattr(bridge.llm_backend, "root_url", None)
        or getattr(bridge.llm_backend, "base_url", None)
        or llm_url
    )

    diag: Dict[str, Any] = {
        "enabled": bridge.llm_backend is not None,
        "provider": getattr(bridge.llm_backend, "provider", "remote") if bridge.llm_backend is not None else None,
        "url": backend_url,
        "model": getattr(bridge.llm_backend, "model", None),
        "config": {
            "generator_llm_usage_scale": gen_scale,
            "ingestor_llm_usage": ing_usage,
        },
        "totals": {
            "calls_attempted": 0,
            "calls_ok": 0,
            "calls_failed": 0,
            "total_latency_s": 0.0,
        },
        "ingestor": {
            "calls_ok": 0,
            "calls_failed": 0,
            "total_latency_s": 0.0,
        },
        "generator": {
            "calls_ok": 0,
            "calls_failed": 0,
            "storyline_calls_ok": 0,
            "storyline_calls_failed": 0,
            "report_calls_ok": 0,
            "report_calls_failed": 0,
            "total_latency_s": 0.0,
        },
        "last_error": None,
    }
    bridge._llm_diag = diag  # type: ignore[attr-defined]

    backend = bridge.llm_backend
    if backend is None:
        return diag

    def _wrap_method(method_name: str, component: str, sub_key: Optional[str] = None) -> None:
        orig_fn: Optional[Callable[..., Any]] = getattr(backend, method_name, None)
        if orig_fn is None or getattr(orig_fn, "_diag_wrapped", False):
            return

        @functools.wraps(orig_fn)
        def _instrumented(*args: Any, **kwargs: Any) -> Any:
            with diag_lock:
                diag["totals"]["calls_attempted"] += 1
            t0 = time.perf_counter()
            try:
                result = orig_fn(*args, **kwargs)
            except Exception as exc:
                dt = time.perf_counter() - t0
                with diag_lock:
                    diag["totals"]["calls_failed"] += 1
                    diag["totals"]["total_latency_s"] += dt
                    diag[component]["calls_failed"] += 1
                    diag[component]["total_latency_s"] += dt
                    if sub_key:
                        diag[component][f"{sub_key}_calls_failed"] += 1
                    diag["last_error"] = {
                        "component": component,
                        "method": method_name,
                        "error": repr(exc),
                    }
                    fail_n = diag["totals"]["calls_failed"]
                if fail_n <= 3:
                    print(f"[LLM ERROR][{component}.{method_name}] {exc}", flush=True)
                raise

            dt = time.perf_counter() - t0
            with diag_lock:
                diag["totals"]["calls_ok"] += 1
                diag["totals"]["total_latency_s"] += dt
                diag[component]["calls_ok"] += 1
                diag[component]["total_latency_s"] += dt
                if sub_key:
                    diag[component][f"{sub_key}_calls_ok"] += 1
                comp_ok = diag[component]["calls_ok"]

            if comp_ok == 1:
                print(f"[LLM] First {component} call succeeded via {method_name} ({dt:.2f}s)", flush=True)
            return result

        _instrumented._diag_wrapped = True  # type: ignore[attr-defined]
        setattr(backend, method_name, _instrumented)

    _wrap_method("_call", "ingestor")
    _wrap_method("complete", "generator", sub_key="storyline")
    _wrap_method("write_report", "generator", sub_key="report")
    _wrap_method("write_reports_batch", "generator", sub_key="report")
    return diag


def _print_llm_startup_banner(bridge: LiveEventSimulationBridge, mode: str) -> None:
    diag: Optional[Dict[str, Any]] = getattr(bridge, "_llm_diag", None)
    if not diag or not diag.get("enabled"):
        print(
            f"[LLM] Mode={mode} | Status=DISABLED (no --llm-url or --llm-provider gemini provided; "
            "using deterministic/rule-based logic)"
        )
        return

    cfg = diag["config"]
    print(
        f"[LLM] Mode={mode} | Status=ENABLED | Provider={diag.get('provider')} | "
        f"Model={diag['model']} | URL={diag['url']} | "
        f"ConfigScales(gen={cfg['generator_llm_usage_scale']}, ingestor={cfg['ingestor_llm_usage']})"
    )


def _print_llm_diagnostics(bridge: LiveEventSimulationBridge, mode: str) -> None:
    diag: Optional[Dict[str, Any]] = getattr(bridge, "_llm_diag", None)
    print("\n=== LLM Diagnostic Summary ===")
    if not diag or not diag.get("enabled"):
        print("LLM Status          : DISABLED (no --llm-url or --llm-provider gemini provided)")
        print("==============================\n")
        return

    totals = diag["totals"]
    ing = diag["ingestor"]
    gen = diag["generator"]
    cfg = diag["config"]

    attempted = totals["calls_attempted"]
    ok = totals["calls_ok"]
    failed = totals["calls_failed"]
    success_rate = f"{(ok / attempted * 100.0):.1f}%" if attempted > 0 else "N/A (0 calls)"
    avg_total_ms = (totals["total_latency_s"] / attempted * 1000.0) if attempted > 0 else 0.0

    ing_total = ing["calls_ok"] + ing["calls_failed"]
    ing_avg_ms = (ing["total_latency_s"] / ing_total * 1000.0) if ing_total > 0 else 0.0

    gen_total = gen["calls_ok"] + gen["calls_failed"]
    gen_avg_ms = (gen["total_latency_s"] / gen_total * 1000.0) if gen_total > 0 else 0.0

    print(f"Run Mode            : {mode}")
    print(f"Provider / Model    : {diag.get('provider')}  |  model={diag['model']}")
    print(f"Endpoint            : {diag['url']}")
    print(
        f"Config LLM Scales   : generator.llm_usage_scale={cfg['generator_llm_usage_scale']}, "
        f"ingestor.LLM_usage={cfg['ingestor_llm_usage']}"
    )
    print(
        f"Total LLM Calls     : attempted={attempted}, succeeded={ok}, failed={failed}, "
        f"success_rate={success_rate}, avg_latency={avg_total_ms:.1f}ms, total_time={totals['total_latency_s']:.2f}s"
    )
    print(
        f"Ingestor Calls      : succeeded={ing['calls_ok']}, failed={ing['calls_failed']}, "
        f"avg_latency={ing_avg_ms:.1f}ms"
    )
    print(
        f"Generator Calls     : succeeded={gen['calls_ok']} "
        f"(storyline={gen['storyline_calls_ok']}, report={gen['report_calls_ok']}), "
        f"failed={gen['calls_failed']} "
        f"(storyline={gen['storyline_calls_failed']}, report={gen['report_calls_failed']}), "
        f"avg_latency={gen_avg_ms:.1f}ms"
    )

    if hasattr(bridge, "get_llm_usage_counts"):
        print(f"Stream Item Counts  : {json.dumps(bridge.get_llm_usage_counts())}")

    if diag["last_error"] is not None:
        print(f"Last LLM Error      : {diag['last_error']}")

    if attempted == 0:
        print("Diagnosis           : 0 calls triggered (check LLM usage scales or input window).")
    elif failed > 0 and ok == 0:
        print("Diagnosis           : All LLM calls failed; components fell back to deterministic/regex behavior.")
    elif failed > 0:
        print("Diagnosis           : Partial LLM failures occurred; failed calls fell back to regex/templates.")
    else:
        print("Diagnosis           : Healthy — LLM actively served all attempted calls.")
    print("==============================\n")


def main() -> None:
    global _ACTIVE_BRIDGE_FOR_DIAG

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ---- Pipeline mode & stream I/O ----
    parser.add_argument(
        "--mode",
        choices=["both", "generator", "ingestor", "simulation"],
        default="both",
        help=(
            "Run 'both' (live generator + ingestor + FleetPy simulation, default), "
            "'simulation' (everything after ingestor: replay ingested output_stream.jsonl or live stream), "
            "'generator' only, or 'ingestor' only"
        ),
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="Optional JSONL input file (raw stream for ingestor/both, or pre-ingested events for simulation mode)",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional JSONL output file for generated raw stream or ingested event snapshots",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help=f"Path to processed data directory (defaults to {PROCESSED_DATA_DIR})",
    )
    parser.add_argument(
        "--zones-file",
        default=None,
        help="Optional explicit path to zones.csv (defaults to <data-dir>/zones.csv)",
    )
    parser.add_argument(
        "--gen-config",
        default=None,
        help="Path to generator config (defaults to Event_Ingestor_and_Generator/config.txt)",
    )
    parser.add_argument(
        "--ingestor-config",
        default=None,
        help="Path to ingestor config (defaults to Event_Ingestor_and_Generator/file_event_ingestor_config.json)",
    )
    parser.add_argument(
        "--truth-db",
        default=":memory:",
        help="Path to EventTruthDatabase SQLite file (default: :memory:, or auto temp file in --debug mode)",
    )
    parser.add_argument(
        "--ingestor-db",
        default=None,
        help="Optional SQLite path for active EventIngestor outputs & active messages",
    )
    parser.add_argument(
        "--debug-db",
        default=None,
        help="Optional SQLite path for EventIngestor debug accuracy stats & per-event debug records",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug truth tracking and EventIngestor prediction accuracy evaluation",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Pace standalone generator/ingestor modes at 1 real-life minute = 1 simulation minute",
    )
    parser.add_argument(
        "--concurrent-events",
        type=int,
        default=None,
        help="Override target concurrent events in EventStreamGenerator rolling storyline",
    )
    parser.add_argument(
        "--rate-per-min",
        type=float,
        default=None,
        help="Override generated messages per simulated minute (> 0)",
    )
    parser.add_argument(
        "--log-interval",
        type=float,
        default=30.0,
        help="Wall-clock seconds between live stream progress updates (default: 30)",
    )
    parser.add_argument(
        "--sim-date",
        default="2018-11-12",
        help="Simulation base date (default: 2018-11-12)",
    )
    parser.add_argument(
        "--sim-minutes",
        type=int,
        default=1440,
        help="Simulated duration in minutes for standalone generator/ingestor modes (default: 1440 = 24h)",
    )
    parser.add_argument("--stream-seed", type=int, default=0)

    # ---- Scenario, forecaster & repositioning options (matching run_greedy_repositioning.py) ----
    parser.add_argument(
        "--scenario-stem",
        default=None,
        help="Explicit scenario stem in scenarios/ (e.g. repo_event_xgboost_tlc_15min or repo_greedy_tlc_15min)",
    )
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument(
        "--forecaster",
        choices=["myopic", "DummyZoneForecast", "GaussianNoiseForecast", "XGBoostDemandForecast"],
        default=None,
        help="Zone demand forecaster (defaults to XGBoostDemandForecast for event_aware, myopic for greedy)",
    )
    parser.add_argument("--noise-mean", type=float)
    parser.add_argument("--noise-std", type=float)
    parser.add_argument("--noise-mode", choices=["relative", "absolute"])
    parser.add_argument("--forecast-seed", type=int)
    parser.add_argument(
        "--forecast-quantile",
        choices=["lower", "median", "upper"],
        help="XGBoostDemandForecast only",
    )
    parser.add_argument("--forecast-scale", type=float, help="XGBoostDemandForecast only")
    parser.add_argument("--model-path", help="XGBoostDemandForecast only: trained model directory")
    parser.add_argument(
        "--forecast-event-scale",
        type=float,
        help="XGBoostDemandForecast only: scale of the event part (match add_event_riders.py)",
    )
    parser.add_argument("--fleet-size", type=int, help="number of vehicles (default: the scenario config's 80)")
    parser.add_argument(
        "--rq-file",
        help="request file name in the Manhattan demand folder (e.g. one written by evaluation/scripts/add_event_riders.py)",
    )
    parser.add_argument("--events-path", help="XGBoostDemandForecast only: event CSV")
    parser.add_argument(
        "--repositioning",
        choices=["greedy", "event_aware"],
        default="event_aware",
        help="Downstream repositioning strategy (default: event_aware so FleetPy consumes ingested events)",
    )
    parser.add_argument("--event-scenario", help="event_aware only: static event scenario JSON override")
    parser.add_argument(
        "--event-policy",
        choices=["none", "generic", "confidence", "decision_aware"],
        default="confidence",
        help="event_aware only: verification policy (default: confidence)",
    )
    parser.add_argument(
        "--optimizer",
        choices=["single", "lookahead"],
        default="single",
        help="event_aware only: OptimizerRT for 15 minutes (single) or a multi-slot look-ahead plan",
    )
    parser.add_argument("--lookahead-slots", type=int, help="event_aware lookahead only: 15-minute slots (default 8)")
    parser.add_argument(
        "--llm-provider",
        choices=["remote", "gemini"],
        default="remote",
        help="LLM backend provider: 'remote' (--llm-url tunnel) or 'gemini' (uses GEMINI_API_KEY)",
    )
    parser.add_argument(
        "--gemini-api-key",
        default=None,
        help="Google Gemini API key (defaults to GEMINI_API_KEY / GOOGLE_API_KEY env var)",
    )
    parser.add_argument("--llm-url", default=None, help="Public LLM link printed by the Colab notebook")
    parser.add_argument(
        "--llm-model",
        default=None,
        help=f"Model name on Colab server or Gemini (default: auto-detect / {DEFAULT_GEMINI_MODEL})",
    )
    parser.add_argument(
        "--llm-usage",
        type=float,
        default=None,
        help="Share of reports/messages sent to the LLM (0..1]; defaults to config files",
    )
    parser.add_argument(
        "--scenario-name",
        default="live_stream_llm_run",
        help="Save a fresh run under this name; existing results remain protected",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=int,
        default=3600,
        help="Exclude this duration from primary request metrics (default: 3600)",
    )
    args = parser.parse_args()

    if args.warmup_seconds < 0:
        parser.error("--warmup-seconds must be nonnegative")
    if args.scenario_name and not re.fullmatch(r"[A-Za-z0-9_-]+", args.scenario_name):
        parser.error("--scenario-name must contain only letters, digits, underscores or hyphens")

    if args.gemini_api_key and args.llm_provider == "remote" and not args.llm_url:
        args.llm_provider = "gemini"

    effective_forecaster = args.forecaster or (
        "XGBoostDemandForecast" if args.repositioning == "event_aware" else "myopic"
    )

    sim_overrides: Dict[str, Any] = {
        key: value
        for key, value in {
            "op_forecast_noise_mean": args.noise_mean,
            "op_forecast_noise_std": args.noise_std,
            "op_forecast_noise_mode": args.noise_mode,
            "op_forecast_seed": args.forecast_seed,
        }.items()
        if value is not None
    }
    noise_keys = {"op_forecast_noise_mean", "op_forecast_noise_std", "op_forecast_noise_mode"}
    if set(sim_overrides) & noise_keys and effective_forecaster != "GaussianNoiseForecast":
        parser.error("Noise overrides require --forecaster GaussianNoiseForecast")

    xgb_overrides = {
        key: value
        for key, value in {
            "op_forecast_quantile": args.forecast_quantile,
            "op_forecast_scale": args.forecast_scale,
            "op_forecast_event_scale": args.forecast_event_scale,
            "op_forecast_model_path": args.model_path and str(_resolve_user_path(args.model_path)),
            "op_forecast_events_path": args.events_path and str(_resolve_user_path(args.events_path)),
        }.items()
        if value is not None
    }
    if xgb_overrides and effective_forecaster != "XGBoostDemandForecast":
        parser.error(
            "--forecast-quantile/--forecast-scale/--forecast-event-scale/--model-path/--events-path "
            "require --forecaster XGBoostDemandForecast"
        )
    sim_overrides.update(xgb_overrides)

    if args.repositioning == "event_aware" and effective_forecaster != "XGBoostDemandForecast":
        parser.error("--repositioning event_aware requires --forecaster XGBoostDemandForecast")
    if args.lookahead_slots is not None and args.optimizer != "lookahead":
        parser.error("--lookahead-slots requires --optimizer lookahead")
    has_llm_target = bool(args.llm_url) or args.llm_provider == "gemini"
    if (args.llm_model or args.llm_usage is not None) and not has_llm_target:
        parser.error("--llm-model/--llm-usage require --llm-url or --llm-provider gemini")
    if args.llm_url and args.llm_provider == "gemini":
        parser.error("--llm-url cannot be combined with --llm-provider gemini")

    if args.fleet_size is not None:
        if args.fleet_size < 1:
            parser.error("--fleet-size must be at least 1")
        sim_overrides["op_fleet_composition"] = {"default_vehtype": args.fleet_size}

    if args.mode in ("both", "simulation"):
        if args.rq_file and not (
            FLEETPY_ROOT / "data/demand/Manhattan_2018/matched/Manhattan_2019_corrected" / args.rq_file
        ).exists():
            parser.error(f"Request file not found: {args.rq_file}")
        required = [
            FLEETPY_ROOT / "data/networks/Manhattan_2019_corrected",
            FLEETPY_ROOT / "data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/2018-11-12_sample_5_1.csv",
            FLEETPY_ROOT / "data/zones/Manhattan_Taxi_Zones_repositioning",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            parser.error(
                "Missing Manhattan benchmark data; install the verified Zenodo archive into FleetPy/data "
                "and run evaluation/scripts/prepare_manhattan_tlc_repositioning.py. Missing: " + ", ".join(missing)
            )

    raw_data_dir = _resolve_user_path(args.data_dir) if args.data_dir else PROCESSED_DATA_DIR
    proc_dir = _resolve_processed_dir(raw_data_dir)
    zones_path = _resolve_user_path(args.zones_file) if args.zones_file else None
    gen_cfg_path = _resolve_user_path(args.gen_config) if args.gen_config else resolve_config_path("config.txt")
    ing_cfg_path = (
        _resolve_user_path(args.ingestor_config)
        if args.ingestor_config
        else resolve_config_path("file_event_ingestor_config.json")
    )
    truth_db = args.truth_db if args.truth_db == ":memory:" else str(_resolve_user_path(args.truth_db))
    ing_db = str(_resolve_user_path(args.ingestor_db)) if args.ingestor_db else None
    dbg_db = str(_resolve_user_path(args.debug_db)) if args.debug_db else None
    in_path, out_path = _resolve_optional_io(args.mode, args.input_file, args.output_file)

    preingested_mode = args.mode in ("simulation", "both") and _is_preingested_event_file(in_path)
    bridge_input_file = None if preingested_mode else in_path
    effective_llm_provider = None if preingested_mode else args.llm_provider
    effective_llm_url = None if (preingested_mode or effective_llm_provider == "gemini") else args.llm_url

    if effective_llm_provider == "gemini":
        resolved_model = (
            args.llm_model
            or os.environ.get("GEMINI_MODEL")
            or os.environ.get("GEMINI_FLASH_MODEL")
            or DEFAULT_GEMINI_MODEL
        )
    elif effective_llm_url:
        resolved_model = args.llm_model or discover_remote_model(effective_llm_url)
    else:
        resolved_model = None

    bridge = LiveEventSimulationBridge(
        fleetpy_root=FLEETPY_ROOT,
        gen_config_path=gen_cfg_path,
        ingestor_config_path=ing_cfg_path,
        llm_url=effective_llm_url,
        llm_model=resolved_model,
        llm_usage_override=args.llm_usage,
        llm_provider=effective_llm_provider or "remote",
        gemini_api_key=args.gemini_api_key,
        sim_date=args.sim_date,
        seed=args.stream_seed,
        truth_db_path=truth_db,
        ingestor_db_path=ing_db,
        debug_db_path=dbg_db,
        debug=True if args.debug else None,
        target_concurrent_events=args.concurrent_events,
        messages_per_minute=args.rate_per_min,
        log_interval=args.log_interval,
        input_file=bridge_input_file,
        output_file=out_path,
        zones_path=zones_path,
        processed_data_dir=proc_dir,
    )
    bridge.event_policy = args.event_policy
    bridge.event_optimizer = args.optimizer
    _ACTIVE_BRIDGE_FOR_DIAG = bridge

    _attach_llm_diagnostics(bridge, effective_llm_url)
    _print_llm_startup_banner(bridge, args.mode)

    # ---- Standalone Generator Mode ----
    if args.mode == "generator":
        try:
            active_model = getattr(bridge.llm_backend, "model", resolved_model)
            endpoint_tag = args.llm_url or getattr(bridge.llm_backend, "provider", "gemini")
            llm_tag = f"using {active_model} @ {endpoint_tag}" if bridge.llm_backend else "without LLM (deterministic)"
            pace_tag = "real-time (1:1)" if args.realtime else "simulated-clock (batched)"
            print(f"[generator] Starting {args.sim_minutes}-minute {pace_tag} stream generation ({llm_tag})...")
            gen_kwargs: Dict[str, Any] = {"total_minutes": args.sim_minutes}
            if "realtime" in inspect.signature(bridge.run_generator_only).parameters:
                gen_kwargs["realtime"] = args.realtime
            n_msgs = bridge.run_generator_only(**gen_kwargs)
            print(f"[generator] Generated {n_msgs} messages over {args.sim_minutes} minutes -> {out_path}")
        finally:
            _print_llm_diagnostics(bridge, args.mode)
            bridge.close()
            _ACTIVE_BRIDGE_FOR_DIAG = None
        return

    # ---- Standalone Ingestor Mode ----
    if args.mode == "ingestor":
        try:
            active_model = getattr(bridge.llm_backend, "model", resolved_model)
            endpoint_tag = args.llm_url or getattr(bridge.llm_backend, "provider", "gemini")
            source_desc = (
                str(in_path)
                if in_path and in_path.exists()
                else ("live real-time synthetic stream" if args.realtime else "in-memory batched synthetic stream")
            )
            llm_tag = f"using {active_model} @ {endpoint_tag}" if bridge.llm_backend else "without LLM (rule-based)"
            print(f"[ingestor] Ingesting from {source_desc} ({llm_tag})...")
            ing_kwargs: Dict[str, Any] = {"total_minutes": args.sim_minutes}
            if "realtime" in inspect.signature(bridge.run_ingestor_only).parameters:
                ing_kwargs["realtime"] = args.realtime
            events = bridge.run_ingestor_only(**ing_kwargs)
            print(f"[ingestor] Completed -> {out_path} ({len(events)} active events at end)")
            print("Ingestor Summary:", json.dumps(bridge.ingestor.summary(), indent=2, default=str))
        finally:
            _print_llm_diagnostics(bridge, args.mode)
            bridge.close()
            _ACTIVE_BRIDGE_FOR_DIAG = None
        return

    # ---- Downstream FleetPy Simulation ("both" or "simulation" mode) ----
    _patch_contracts_paths(proc_dir, _resolve_zones_csv(bridge, zones_path, proc_dir))
    install_fleetpy_hooks(bridge)
    if preingested_mode and in_path is not None:
        n_snaps = _install_preingested_replay(bridge, in_path, args.sim_date)
        print(f"[simulation] Replaying {n_snaps} pre-ingested event snapshots from {in_path} into FleetPy...")
    elif args.mode == "simulation":
        print("[simulation] No pre-ingested snapshot file found; running live in-memory generator + ingestor -> FleetPy...")

    from run_scenarios import run_scenarios
    import yaml

    scenarios = STUDY / "scenarios"
    stem, constant_config, scenario_file = _resolve_scenario_files(
        scenarios_dir=scenarios,
        repositioning=args.repositioning,
        forecaster=effective_forecaster,
        repeat=args.repeat,
        explicit_stem=args.scenario_stem,
    )
    print(f"[simulation] Using scenario config: {constant_config.name} + {scenario_file.name}")

    config: Dict[str, Any] = yaml.safe_load(constant_config.read_text(encoding="utf-8"))
    config.update(sim_overrides)

    if effective_forecaster not in ("myopic", None):
        for fc_key in ("op_fc_type", "op_zone_forecast", "op_demand_forecast", "op_forecast_model"):
            if fc_key in config:
                config[fc_key] = effective_forecaster
                break

    if args.repositioning == "event_aware":
        config["op_event_policy"] = args.event_policy
        config["op_event_optimizer"] = args.optimizer
        if args.event_scenario:
            config["op_event_scenario_path"] = str(_resolve_user_path(args.event_scenario))
        if args.lookahead_slots is not None:
            config["op_event_lookahead_slots"] = args.lookahead_slots
        if bridge.llm_backend is not None:
            provider_name = getattr(bridge.llm_backend, "provider", "remote")
            if provider_name == "remote":
                config["op_event_llm_url"] = args.llm_url
                config["op_event_llm_model"] = bridge.llm_backend.model
                config["op_event_llm_usage"] = float(bridge.ingestor.cfg.LLM_usage)
                if float(bridge.gen_state.get("llm_usage_scale", 0.0)) > 0.0:
                    config["op_event_llm_generator"] = True
    elif args.lookahead_slots is not None and "op_event_lookahead_slots" in config:
        config["op_event_lookahead_slots"] = args.lookahead_slots

    with tempfile.TemporaryDirectory(prefix="fleeteval-live-") as directory:
        with scenario_file.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            if args.scenario_name:
                row["scenario_name"] = args.scenario_name
            if args.rq_file:
                row["rq_file"] = args.rq_file
        scenario_names = list(dict.fromkeys(row["scenario_name"] for row in rows))

        temp_scenario = Path(directory) / "scenario.csv"
        with temp_scenario.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        override_config = scenarios / f"_override_{scenario_names[0]}.yaml"
        override_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        try:
            run_scenarios(
                str(override_config),
                str(temp_scenario),
                n_parallel_sim=1,
                n_cpu_per_sim=1,
                evaluate=1,
                log_level="info",
                keep_old=False,
            )
        finally:
            override_config.unlink(missing_ok=True)
            print("Ingestor Summary:", json.dumps(bridge.ingestor.summary(), indent=2, default=str))
            _print_llm_diagnostics(bridge, args.mode)
            bridge.close()
            _ACTIVE_BRIDGE_FOR_DIAG = None

    from comparison import print_run_comparison

    baseline_dir = _resolve_study_subdir("results/manhattan_basic_seed0")
    for name in scenario_names:
        result_dir = _resolve_study_subdir(f"results/{name}")
        if result_dir.exists() and baseline_dir.exists():
            print_run_comparison(
                result_dir,
                baseline_dir,
                args.warmup_seconds,
            )
        elif not result_dir.exists():
            print(f"[info] Skipping baseline comparison (simulation results not found at {result_dir}).")
        else:
            print(f"[info] Skipping baseline comparison (baseline not found at {baseline_dir}).")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[interrupted] Stopped by user; open stream files flushed and closed.")
        if _ACTIVE_BRIDGE_FOR_DIAG is not None:
            _print_llm_diagnostics(_ACTIVE_BRIDGE_FOR_DIAG, "interrupted")
            _ACTIVE_BRIDGE_FOR_DIAG.close()