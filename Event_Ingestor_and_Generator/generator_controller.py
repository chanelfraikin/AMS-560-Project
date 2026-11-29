"""
Modular stream-only orchestrator for the Event Stream Generator.

Decouples four independent layers:
  1. Configuration Parsing & Strict Validation (`ControllerConfig`, `ConfigParser`)
  2. Generator Interface (`EventGeneratorInterface`, `StreamGeneratorAdapter`)
  3. Stream Output Sinks (`OutputSink`, `JsonStreamSink`, `CompositeSink`)
  4. Execution Loop & Orchestration (`ExecutionLoop`, `GeneratorController`)
"""
from __future__ import annotations

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import abc
import argparse
import ast
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, TextIO

import numpy as np
import pandas as pd

from contracts import VENUES, Event, Zones
from event_stream_generator import (
    EventStreamGenerator,
    GeneratedEventPayload,
    GeneratorConfig,
)


# ============================================================================
# 1. CONFIGURATION PARSING & STRICT SCHEMA VALIDATION
# ============================================================================

ALLOWED_SOURCE_TYPES = frozenset({
    "News",
    "Social Media",
    "Event Feeds",
    "Official Feeds",
})

ERROR_SCHEMA: Dict[str, frozenset[str]] = {
    "value_errors": frozenset({
        "single_wrong",
        "multiple_wrong",
        "stale",
        "contradictory",
    }),
    "field_metadata_errors": frozenset({
        "missing_data",
        "wrong_data",
    }),
    "adversarial_errors": frozenset({
        "spam",
        "prompt_injection",
        "malicious_bot_bursts",
    }),
}

REQUIRED_CONFIG_KEYS = frozenset({
    "source_types",
    "output_rate",
    "error_distribution",
    "runtime_limit",
    "llm_usage_scale",
    "debug",
})


class ConfigValidationError(ValueError):
    """Raised when Config.txt violates the strict configuration schema."""


@dataclass(frozen=True)
class ControllerConfig:
    """Validated, immutable runtime configuration."""
    source_types: List[str]
    output_rate: float
    error_distribution: Dict[str, Dict[str, float]]
    runtime_limit: Optional[float]
    llm_usage_scale: float
    debug: bool

    def to_config_state(
        self,
        seed: int,
        true_event: Optional[Event] = None,
        current_time: Optional[pd.Timestamp] = None,
    ) -> Dict[str, Any]:
        """Serialize into the config_state dictionary passed to generate_item()."""
        state: Dict[str, Any] = {
            "source_types": list(self.source_types),
            "output_rate": self.output_rate,
            "error_distribution": {
                cat: dict(sub) for cat, sub in self.error_distribution.items()
            },
            "runtime_limit": self.runtime_limit,
            "llm_usage_scale": self.llm_usage_scale,
            "debug": self.debug,
            "seed": int(seed),
        }
        if true_event is not None:
            state["true_event"] = true_event
        if current_time is not None:
            state["current_time"] = current_time
        return state


class ConfigParser:
    """Reads and strictly validates Config.txt into a ControllerConfig."""

    @staticmethod
    def _is_real_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @classmethod
    def parse_raw(cls, raw_text: str) -> Dict[str, Any]:
        text = raw_text.strip()
        if not text:
            raise ConfigValidationError("Configuration file is empty.")
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            try:
                data = ast.literal_eval(text)
            except (SyntaxError, ValueError) as exc:
                raise ConfigValidationError(
                    f"Configuration file must be valid JSON or a Python dictionary literal: {exc}"
                ) from exc
        if not isinstance(data, dict):
            raise ConfigValidationError("Top-level configuration must be a dictionary/object.")
        return data

    @classmethod
    def validate(cls, data: Dict[str, Any]) -> ControllerConfig:
        keys = set(data.keys())
        missing = REQUIRED_CONFIG_KEYS - keys
        if missing:
            raise ConfigValidationError(f"Missing required config keys: {sorted(missing)}")
        unknown = keys - REQUIRED_CONFIG_KEYS
        if unknown:
            raise ConfigValidationError(f"Unknown config keys not allowed by schema: {sorted(unknown)}")

        # 1. source_types
        raw_sources = data["source_types"]
        if not isinstance(raw_sources, list) or not raw_sources:
            raise ConfigValidationError("'source_types' must be a non-empty list of strings.")
        source_types: List[str] = []
        for src in raw_sources:
            if not isinstance(src, str) or src not in ALLOWED_SOURCE_TYPES:
                raise ConfigValidationError(
                    f"Invalid source_type {src!r}; allowed values: {sorted(ALLOWED_SOURCE_TYPES)}"
                )
            if src not in source_types:
                source_types.append(src)

        # 2. output_rate
        rate = data["output_rate"]
        if not cls._is_real_number(rate) or float(rate) <= 0.0:
            raise ConfigValidationError("'output_rate' must be a positive number (items per second).")

        # 3. error_distribution
        err_dist = data["error_distribution"]
        if not isinstance(err_dist, dict):
            raise ConfigValidationError("'error_distribution' must be a nested mapping.")
        unknown_cats = set(err_dist.keys()) - set(ERROR_SCHEMA.keys())
        if unknown_cats:
            raise ConfigValidationError(
                f"Unknown error categories {sorted(unknown_cats)}; allowed: {sorted(ERROR_SCHEMA.keys())}"
            )

        validated_errors: Dict[str, Dict[str, float]] = {}
        total_pct = 0.0
        for category, allowed_subtypes in ERROR_SCHEMA.items():
            sub_map = err_dist.get(category, {})
            if not isinstance(sub_map, dict):
                raise ConfigValidationError(f"'error_distribution.{category}' must be a mapping.")
            unknown_sub = set(sub_map.keys()) - allowed_subtypes
            if unknown_sub:
                raise ConfigValidationError(
                    f"Unknown errors under '{category}': {sorted(unknown_sub)}; "
                    f"allowed: {sorted(allowed_subtypes)}"
                )
            validated_sub: Dict[str, float] = {}
            for err_name, pct in sub_map.items():
                if not cls._is_real_number(pct) or not (0.0 <= float(pct) <= 100.0):
                    raise ConfigValidationError(
                        f"'error_distribution.{category}.{err_name}' must be a % likelihood in [0.0, 100.0]."
                    )
                val = float(pct)
                validated_sub[err_name] = val
                total_pct += val
            validated_errors[category] = validated_sub

        if total_pct > 100.0 + 1e-9:
            raise ConfigValidationError(
                f"Combined error likelihoods sum to {total_pct:.2f}%, exceeding 100.0%."
            )

        # 4. runtime_limit
        runtime_limit = data["runtime_limit"]
        if runtime_limit is not None:
            if not cls._is_real_number(runtime_limit) or float(runtime_limit) <= 0.0:
                raise ConfigValidationError("'runtime_limit' must be None/null or a positive number of seconds.")
            runtime_limit = float(runtime_limit)

        # 5. llm_usage_scale
        llm_scale = data["llm_usage_scale"]
        if not cls._is_real_number(llm_scale) or not (0.0 <= float(llm_scale) <= 1.0):
            raise ConfigValidationError("'llm_usage_scale' must be a float between 0.0 and 1.0.")

        # 6. debug
        debug_flag = data["debug"]
        if not isinstance(debug_flag, bool):
            raise ConfigValidationError("'debug' must be a boolean (True or False).")

        return ControllerConfig(
            source_types=source_types,
            output_rate=float(rate),
            error_distribution=validated_errors,
            runtime_limit=runtime_limit,
            llm_usage_scale=float(llm_scale),
            debug=debug_flag,
        )

    @classmethod
    def load(cls, path: str | Path) -> ControllerConfig:
        p = Path(path)
        if not p.exists() and p.name == "Config.txt":
            alt = p.with_name("config.txt")
            if alt.exists():
                p = alt
        if not p.exists():
            raise FileNotFoundError(f"Configuration file not found: {p}")
        return cls.validate(cls.parse_raw(p.read_text(encoding="utf-8")))


# ============================================================================
# 2. GENERATOR INTERFACE & ADAPTER
# ============================================================================

class EventGeneratorInterface(abc.ABC):
    """Abstract contract decoupling the execution loop from concrete generators."""

    @abc.abstractmethod
    def generate_item(self, config_state: Dict[str, Any]) -> GeneratedEventPayload:
        """Generate exactly one structured event item per call."""


def _load_zones_with_fallback() -> Zones:
    """Load NYC TLC zones from disk, or synthesize Manhattan venue zones if processed CSV is absent."""
    try:
        return Zones()
    except FileNotFoundError:
        z = Zones.__new__(Zones)
        venue_items = list(VENUES.items())
        rows = []
        for idx, (venue, zone_name) in enumerate(venue_items):
            zid = 100 + idx
            rows.append({
                "zone_id": zid,
                "zone_name": zone_name,
                "index": idx,
                "cx_ft": 989500.0 + idx * 1800.0,
                "cy_ft": 215900.0 + idx * 2200.0,
            })
        df = pd.DataFrame(rows)
        z.df = df
        z.ids = df["zone_id"].astype(int).tolist()
        z.Z = len(df)
        z.names = dict(zip(df["zone_id"].astype(int), df["zone_name"]))
        z._index = dict(zip(df["zone_id"].astype(int), df["index"].astype(int)))
        xy = df[["cx_ft", "cy_ft"]].to_numpy()
        z.dist_mi = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) / 5280.0
        name_to_id = {v: k for k, v in z.names.items()}
        z.venue_zone = {v: name_to_id[zn] for v, zn in VENUES.items() if zn in name_to_id}
        z.zone_venue = {zid: v for v, zid in z.venue_zone.items()}
        return z


class StreamGeneratorAdapter(EventGeneratorInterface):
    """Wraps EventStreamGenerator behind EventGeneratorInterface."""

    def __init__(
        self,
        zones: Optional[Zones] = None,
        seed: int = 42,
        text_backend: str = "template",
        events: Optional[Sequence[Event]] = None,
    ):
        self.zones = zones or _load_zones_with_fallback()
        self.seed = int(seed)
        gen_cfg = GeneratorConfig(text_backend=text_backend)
        self._generator = EventStreamGenerator(self.zones, config=gen_cfg, seed=self.seed)
        self._events = list(events) if events else self._default_events(self.zones)
        self._call_count = 0

    @staticmethod
    def _default_events(zones: Zones) -> List[Event]:
        candidate_zones = list(zones.venue_zone.values()) or zones.ids[:4]
        templates = [
            ("evt-msg-concert", "concert", candidate_zones[0], pd.Timestamp("2026-11-20 22:00"), 15000),
            ("evt-garden-game", "basketball game", candidate_zones[min(1, len(candidate_zones) - 1)], pd.Timestamp("2026-11-20 21:30"), 18500),
            ("evt-midtown-festival", "festival", candidate_zones[min(2, len(candidate_zones) - 1)], pd.Timestamp("2026-11-20 20:00"), 8000),
        ]
        return [Event(eid, etype, zid, end_ts, mag) for eid, etype, zid, end_ts, mag in templates]

    def generate_item(self, config_state: Dict[str, Any]) -> GeneratedEventPayload:
        state = dict(config_state)
        if "true_event" not in state:
            state["true_event"] = self._events[self._call_count % len(self._events)]
        if "seed" not in state:
            state["seed"] = self.seed + self._call_count
        self._call_count += 1

        item = self._generator.generate_item(state)
        if isinstance(item, dict):
            dbg = item.get("debug", {})
            err_info = dbg.get("error_info", {})
            truth_info = dbg.get("truth_info", {})
            payload_dict = dict(item["payload"])
            msg_id = str(item.get("message_id") or payload_dict.get("message_id") or uuid.uuid4())
            payload_dict["message_id"] = msg_id
            item = GeneratedEventPayload(
                source=str(item["source"]),
                payload=payload_dict,
                error_type=err_info.get("error_type"),
                fields_with_errors=list(err_info.get("fields_with_errors", [])),
                is_adversarial=bool(err_info.get("is_adversarial", False)),
                seed=int(item["seed"]),
                message_id=msg_id,
                debug_enabled=bool(dbg),
                error_info=dict(err_info),
                truth_info=dict(truth_info),
            )
        return item


# ============================================================================
# 3. STREAM OUTPUT SINKS (NO DATABASE STORAGE)
# ============================================================================

class OutputSink(abc.ABC):
    """Abstract destination for streamed event items."""

    def open(self) -> None:
        pass

    @abc.abstractmethod
    def write(self, item: GeneratedEventPayload) -> None:
        """Emit a single generated event payload to the stream."""

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self) -> "OutputSink":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.flush()
        finally:
            self.close()


class JsonStreamSink(OutputSink):
    """Streams each generated item as a newline-delimited JSON record to stdout and/or a stream file."""

    def __init__(self, path: Optional[str | Path] = None, echo_stream: Optional[TextIO] = None):
        self.path = Path(path) if path is not None else None
        self.echo_stream = echo_stream
        self._fp: Optional[TextIO] = None

    def open(self) -> None:
        if self.path is not None and self._fp is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self.path.open("w", encoding="utf-8")

    def write(self, item: GeneratedEventPayload) -> None:
        if self.path is not None and self._fp is None:
            self.open()
        line = json.dumps(item.to_dict(), ensure_ascii=False)
        if self._fp is not None:
            self._fp.write(line + "\n")
            self._fp.flush()
        if self.echo_stream is not None:
            self.echo_stream.write(line + "\n")
            self.echo_stream.flush()

    def flush(self) -> None:
        if self._fp is not None:
            self._fp.flush()
        if self.echo_stream is not None:
            self.echo_stream.flush()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


class CompositeSink(OutputSink):
    """Fans out every streamed item to multiple decoupled OutputSink instances."""

    def __init__(self, sinks: Iterable[OutputSink]):
        self.sinks: List[OutputSink] = list(sinks)

    def open(self) -> None:
        for sink in self.sinks:
            sink.open()

    def write(self, item: GeneratedEventPayload) -> None:
        for sink in self.sinks:
            sink.write(item)

    def flush(self) -> None:
        for sink in self.sinks:
            sink.flush()

    def close(self) -> None:
        errors: List[Exception] = []
        for sink in self.sinks:
            try:
                sink.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]


# ============================================================================
# 4. EXECUTION LOOP & ORCHESTRATOR
# ============================================================================

@dataclass
class RunMetrics:
    items_generated: int
    clean_items: int
    error_items: int
    adversarial_items: int
    debug_items_emitted: int
    elapsed_seconds: float
    json_stream_path: Optional[str]


class ExecutionLoop:
    """Rate-controlled iterative generation loop decoupled from config parsing and sink internals."""

    def __init__(
        self,
        generator: EventGeneratorInterface,
        sink: Optional[OutputSink] = None,
        output_rate: float = 1.0,
        runtime_limit: Optional[float] = None,
        max_items: Optional[int] = None,
    ):
        self.generator = generator
        self.sink = sink
        self.output_rate = float(output_rate)
        self.runtime_limit = runtime_limit
        self.max_items = max_items

    def iter_items(self, config: ControllerConfig, base_seed: int = 42) -> Iterator[GeneratedEventPayload]:
        """Yield generated items one by one at `output_rate` until `runtime_limit` or `max_items`."""
        interval = 1.0 / self.output_rate
        start_mono = time.monotonic()
        next_tick = start_mono
        total = 0

        try:
            while True:
                now = time.monotonic()
                if self.runtime_limit is not None and (now - start_mono) >= self.runtime_limit:
                    break
                if self.max_items is not None and total >= self.max_items:
                    break

                config_state = config.to_config_state(seed=base_seed + total)
                item = self.generator.generate_item(config_state)
                total += 1
                yield item

                next_tick += interval
                sleep_for = next_tick - time.monotonic()
                if self.runtime_limit is not None:
                    remaining = self.runtime_limit - (time.monotonic() - start_mono)
                    if remaining <= 0:
                        break
                    sleep_for = min(sleep_for, remaining)
                if sleep_for > 0:
                    time.sleep(sleep_for)
        except KeyboardInterrupt:
            pass

    def run(self, config: ControllerConfig, base_seed: int = 42) -> Dict[str, int]:
        total = 0
        clean = 0
        errors = 0
        adversarial = 0
        debug_emitted = 0

        for item in self.iter_items(config=config, base_seed=base_seed):
            if self.sink is not None:
                self.sink.write(item)
            total += 1
            if item.error_type is None:
                clean += 1
            else:
                errors += 1
            if item.is_adversarial:
                adversarial += 1
            if item.has_debug:
                debug_emitted += 1

        return {
            "items_generated": total,
            "clean_items": clean,
            "error_items": errors,
            "adversarial_items": adversarial,
            "debug_items_emitted": debug_emitted,
        }


class GeneratorController:
    """Top-level stream-only orchestrator wiring ConfigParser, EventGeneratorInterface, and JsonStreamSink."""

    def __init__(
        self,
        config_path: str | Path = "Config.txt",
        json_stream_path: Optional[str | Path] = None,
        text_backend: str = "claude",
        base_seed: int = 42,
        max_items: Optional[int] = None,
        echo_stdout: bool = True,
    ):
        self.config_path = Path(config_path)
        self.json_stream_path = Path(json_stream_path) if json_stream_path is not None else None
        self.text_backend = text_backend
        self.base_seed = int(base_seed)
        self.max_items = max_items
        self.echo_stdout = echo_stdout

    def _build_generator(self, config: ControllerConfig) -> StreamGeneratorAdapter:
        effective_text_backend = self.text_backend if config.llm_usage_scale > 0.0 else "template"
        return StreamGeneratorAdapter(
            seed=self.base_seed,
            text_backend=effective_text_backend,
        )

    def stream(self) -> Iterator[GeneratedEventPayload]:
        """Yield generated items directly as an in-process Python stream."""
        config = ConfigParser.load(self.config_path)
        generator = self._build_generator(config)
        loop = ExecutionLoop(
            generator=generator,
            output_rate=config.output_rate,
            runtime_limit=config.runtime_limit,
            max_items=self.max_items,
        )
        yield from loop.iter_items(config=config, base_seed=self.base_seed)

    def run(self) -> RunMetrics:
        config = ConfigParser.load(self.config_path)
        generator = self._build_generator(config)

        stream_sink = JsonStreamSink(
            path=self.json_stream_path,
            echo_stream=_sys.stdout if self.echo_stdout else None,
        )

        loop = ExecutionLoop(
            generator=generator,
            sink=stream_sink,
            output_rate=config.output_rate,
            runtime_limit=config.runtime_limit,
            max_items=self.max_items,
        )

        t0 = time.monotonic()
        with stream_sink:
            counts = loop.run(config=config, base_seed=self.base_seed)
        elapsed = time.monotonic() - t0

        return RunMetrics(
            items_generated=counts["items_generated"],
            clean_items=counts["clean_items"],
            error_items=counts["error_items"],
            adversarial_items=counts["adversarial_items"],
            debug_items_emitted=counts["debug_items_emitted"],
            elapsed_seconds=round(elapsed, 4),
            json_stream_path=str(stream_sink.path) if stream_sink.path is not None else None,
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Stream generated events from Config.txt (no database storage).")
    parser.add_argument("--config", default="Config.txt", help="Path to configuration file (default: Config.txt)")
    parser.add_argument("--json-out", default=None, help="Optional file path to also write newline-delimited JSON")
    parser.add_argument("--no-stdout", action="store_true", help="Do not print streamed JSON lines to stdout")
    parser.add_argument("--text-backend", default="claude", help="Preferred LLM backend (falls back to templates/regex)")
    parser.add_argument("--seed", type=int, default=42, help="Base deterministic random seed")
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap on total generated items")
    args = parser.parse_args(argv)

    controller = GeneratorController(
        config_path=args.config,
        json_stream_path=args.json_out,
        text_backend=args.text_backend,
        base_seed=args.seed,
        max_items=args.max_items,
        echo_stdout=not args.no_stdout,
    )
    metrics = controller.run()
    print(
        f"Streamed {metrics.items_generated} items in {metrics.elapsed_seconds:.2f}s "
        f"(clean={metrics.clean_items}, errors={metrics.error_items}, adversarial={metrics.adversarial_items}, "
        f"debug_emitted={metrics.debug_items_emitted})",
        file=_sys.stderr,
    )


if __name__ == "__main__":
    main()