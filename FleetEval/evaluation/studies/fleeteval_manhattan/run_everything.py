"""Run EventStreamGenerator, EventIngestor, and Manhattan FleetPy simulation together or independently.

Usage:
    # Both together (without / with LLM)
    python3 run_everything.py
    python3 run_everything.py --llm-url https://<your-colab-tunnel>.trycloudflare.com

    # Event-aware FleetPy repositioning with live LLM event stream
    python3 run_everything.py --repositioning event_aware --forecaster XGBoostDemandForecast --llm-url https://<your-colab-tunnel>.trycloudflare.com

    # Generator only (without / with LLM)
    python3 run_everything.py --mode generator --output-file raw_stream.jsonl
    python3 run_everything.py --mode generator --output-file raw_stream.jsonl --llm-url https://<your-colab-tunnel>.trycloudflare.com

    # Ingestor only (without / with LLM)
    python3 run_everything.py --mode ingestor --input-file raw_stream.jsonl --output-file output_stream.jsonl
    python3 run_everything.py --mode ingestor --input-file raw_stream.jsonl --output-file output_stream.jsonl --llm-url https://<your-colab-tunnel>.trycloudflare.com
"""
from __future__ import annotations

import argparse
import csv
import functools
import inspect
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Optional

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
EVENT_DIR = STUDY / "Event_Ingestor_and_Generator"
FLEETPY_ROOT = ROOT / "FleetPy"

sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(EVENT_DIR))
sys.path.insert(0, str(FLEETPY_ROOT))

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

    return in_path, out_path


def _resolve_scenario_files(
    scenarios_dir: Path,
    repositioning: str,
    forecaster: str,
    repeat: bool,
    explicit_stem: Optional[str] = None,
) -> tuple[str, Path, Path]:
    """Select an existing `constant_config_<stem>.yaml` and `<stem>.csv` in `scenarios/`."""
    if explicit_stem:
        candidates = [explicit_stem]
    else:
        use_gaussian = forecaster == "GaussianNoiseForecast"
        if repositioning == "event_aware":
            candidates = (
                [
                    "repo_event_gaussian_tlc_15min",
                    "repo_event_xgboost_tlc_15min",
                    "repo_greedy_gaussian_tlc_15min",
                    "repo_greedy_tlc_15min",
                ]
                if use_gaussian
                else [
                    "repo_event_xgboost_tlc_15min",
                    "repo_greedy_tlc_15min",
                    "repo_greedy_gaussian_tlc_15min",
                ]
            )
        else:
            candidates = (
                ["repo_greedy_gaussian_tlc_15min", "repo_greedy_tlc_15min"]
                if use_gaussian
                else ["repo_greedy_tlc_15min", "repo_greedy_gaussian_tlc_15min"]
            )

    suffix = "_repeat.csv" if repeat else ".csv"
    for stem in candidates:
        cfg_path = scenarios_dir / f"constant_config_{stem}.yaml"
        csv_path = scenarios_dir / f"{stem}{suffix}"
        if cfg_path.is_file() and csv_path.is_file():
            return stem, cfg_path, csv_path

    for cfg_path in sorted(scenarios_dir.glob("constant_config_*.yaml")):
        stem = cfg_path.stem.removeprefix("constant_config_")
        csv_path = scenarios_dir / f"{stem}{suffix}"
        if csv_path.is_file():
            return stem, cfg_path, csv_path

    raise FileNotFoundError(f"No matching constant_config_*.yaml and *{suffix} found in {scenarios_dir}")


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
    return diag


def _print_llm_startup_banner(bridge: LiveEventSimulationBridge, mode: str) -> None:
    diag: Optional[Dict[str, Any]] = getattr(bridge, "_llm_diag", None)
    if not diag or not diag.get("enabled"):
        print(f"[LLM] Mode={mode} | Status=DISABLED (no --llm-url provided; using deterministic/rule-based logic)")
        return

    cfg = diag["config"]
    print(
        f"[LLM] Mode={mode} | Status=ENABLED | Model={diag['model']} | URL={diag['url']} | "
        f"ConfigScales(gen={cfg['generator_llm_usage_scale']}, ingestor={cfg['ingestor_llm_usage']})"
    )


def _print_llm_diagnostics(bridge: LiveEventSimulationBridge, mode: str) -> None:
    diag: Optional[Dict[str, Any]] = getattr(bridge, "_llm_diag", None)
    print("\n=== LLM Diagnostic Summary ===")
    if not diag or not diag.get("enabled"):
        print("LLM Status          : DISABLED (no --llm-url provided)")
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
    print(f"Endpoint / Model    : {diag['url']}  |  model={diag['model']}")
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
    parser.add_argument(
        "--mode",
        choices=["both", "generator", "ingestor"],
        default="both",
        help="Run 'both' with FleetPy simulation (default), 'generator' only, or 'ingestor' only",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="Optional JSONL input stream file (used by ingestor mode or replay in both mode)",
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
    parser.add_argument(
        "--scenario-stem",
        default=None,
        help="Explicit scenario stem in scenarios/ (e.g. repo_greedy_tlc_15min or repo_event_xgboost_tlc_15min)",
    )
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument(
        "--forecaster",
        choices=["myopic", "DummyZoneForecast", "GaussianNoiseForecast", "XGBoostDemandForecast"],
        default="myopic",
        help="Zone demand forecaster ('myopic' -> repo_greedy_tlc_15min, 'GaussianNoiseForecast' -> repo_greedy_gaussian_tlc_15min)",
    )
    parser.add_argument("--repositioning", choices=["greedy", "event_aware"], default="greedy")
    parser.add_argument("--event-policy", choices=["none", "generic", "confidence", "decision_aware"], default="confidence")
    parser.add_argument("--optimizer", choices=["single", "lookahead"], default="single")
    parser.add_argument("--lookahead-slots", type=int, default=None)
    parser.add_argument("--fleet-size", type=int, default=None)
    parser.add_argument("--rq-file", default=None)
    parser.add_argument("--scenario-name", default="live_stream_llm_run")
    parser.add_argument("--warmup-seconds", type=int, default=3600)
    parser.add_argument("--stream-seed", type=int, default=0)
    parser.add_argument("--llm-model", default=None, help="Model name on Colab server (default: auto-detect)")
    parser.add_argument(
        "--llm-usage",
        type=float,
        default=None,
        help="Share of reports/messages sent to the LLM (0..1]; defaults to config or 0.5 when --llm-url is set",
    )
    parser.add_argument(
        "--llm-url",
        default=None,
        help="Public LLM link printed by the Colab notebook (e.g. https://<tunnel>.trycloudflare.com)",
    )
    args = parser.parse_args()

    if args.warmup_seconds < 0:
        parser.error("--warmup-seconds must be nonnegative")
    if args.scenario_name and not re.fullmatch(r"[A-Za-z0-9_-]+", args.scenario_name):
        parser.error("--scenario-name must contain only letters, digits, underscores or hyphens")

    data_dir = _resolve_user_path(args.data_dir) if args.data_dir else PROCESSED_DATA_DIR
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

    resolved_model = args.llm_model or (discover_remote_model(args.llm_url) if args.llm_url else None)

    bridge = LiveEventSimulationBridge(
        fleetpy_root=FLEETPY_ROOT,
        gen_config_path=gen_cfg_path,
        ingestor_config_path=ing_cfg_path,
        llm_url=args.llm_url,
        llm_model=resolved_model,
        llm_usage_override=args.llm_usage,
        sim_date=args.sim_date,
        seed=args.stream_seed,
        truth_db_path=truth_db,
        ingestor_db_path=ing_db,
        debug_db_path=dbg_db,
        debug=True if args.debug else None,
        target_concurrent_events=args.concurrent_events,
        messages_per_minute=args.rate_per_min,
        log_interval=args.log_interval,
        input_file=in_path,
        output_file=out_path,
        zones_path=zones_path,
        processed_data_dir=data_dir,
    )
    bridge.event_policy = args.event_policy
    bridge.event_optimizer = args.optimizer
    _ACTIVE_BRIDGE_FOR_DIAG = bridge

    _attach_llm_diagnostics(bridge, args.llm_url)
    _print_llm_startup_banner(bridge, args.mode)

    # ---- Standalone Generator Mode ----
    if args.mode == "generator":
        try:
            active_model = getattr(bridge.llm_backend, "model", resolved_model)
            llm_tag = f"using {active_model} @ {args.llm_url}" if bridge.llm_backend else "without LLM (deterministic)"
            pace_tag = "real-time (1:1)" if args.realtime else "simulated-clock"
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
            source_desc = (
                str(in_path)
                if in_path and in_path.exists()
                else ("live real-time synthetic stream" if args.realtime else "in-memory synthetic stream")
            )
            llm_tag = f"using {active_model} @ {args.llm_url}" if bridge.llm_backend else "without LLM (rule-based)"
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

    # ---- Combined Mode (Generator + Ingestor + FleetPy Simulation) ----
    install_fleetpy_hooks(bridge)

    from run_scenarios import run_scenarios
    import yaml

    scenarios = STUDY / "scenarios"
    stem, constant_config, scenario_file = _resolve_scenario_files(
        scenarios_dir=scenarios,
        repositioning=args.repositioning,
        forecaster=args.forecaster,
        repeat=args.repeat,
        explicit_stem=args.scenario_stem,
    )
    print(f"[simulation] Using scenario config: {constant_config.name} + {scenario_file.name}")

    config: Dict[str, Any] = yaml.safe_load(constant_config.read_text(encoding="utf-8"))

    if args.forecaster not in ("myopic", None):
        for fc_key in ("op_fc_type", "op_zone_forecast", "op_demand_forecast", "op_forecast_model"):
            if fc_key in config:
                config[fc_key] = args.forecaster
                break

    if args.repositioning == "event_aware":
        config["op_event_policy"] = args.event_policy
        config["op_event_optimizer"] = args.optimizer
        if args.lookahead_slots is not None:
            config["op_event_lookahead_slots"] = args.lookahead_slots
        if bridge.llm_backend is not None:
            config["op_event_llm_url"] = getattr(bridge.llm_backend, "root_url", bridge.llm_backend.base_url)
            config["op_event_llm_model"] = bridge.llm_backend.model
            config["op_event_llm_usage"] = float(bridge.ingestor.cfg.LLM_usage)
    elif args.lookahead_slots is not None and "op_event_lookahead_slots" in config:
        config["op_event_lookahead_slots"] = args.lookahead_slots

    if args.fleet_size is not None:
        if args.fleet_size < 1:
            parser.error("--fleet-size must be at least 1")
        config["op_fleet_composition"] = {"default_vehtype": args.fleet_size}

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