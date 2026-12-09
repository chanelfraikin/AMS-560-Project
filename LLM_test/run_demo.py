"""Run reports through batched extraction and the event tracker, one 15-minute step at a time.

    export GEMINI_API_KEY=...          # from aistudio.google.com/apikey
    python3 run_demo.py                # sample_reports.jsonl through Gemini 3.5 Flash-Lite (default)
    python3 run_demo.py --mock         # same pipeline with the rule-based stand-in, no key needed
    python3 run_demo.py --dry-run      # show batches and token estimates, call nothing
    python3 run_demo.py --interval 60  # one batch per hour instead of per step
    python3 run_demo.py --backend groq            # Groq gpt-oss-120b (needs GROQ_API_KEY)
    python3 run_demo.py --backend gemini          # Gemini Decision 1, one request per tweet
    python3 run_demo.py --backend gemini --mock   # Gemini Decision path with its offline stand-in

Input: JSON lines with report_id, timestamp (ISO), source_type (twitter|news|feed|trusted), source_id, text.
Output: outputs/<run>/step_HHMM.json with the extractions, report-to-event assignments and beliefs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from cache import ExtractionCache  # noqa: E402
from extractor import ATTRS, BatchExtractor, Report, user_message  # noqa: E402
from groq_client import DailyLimitReached, GroqClient, estimate_tokens  # noqa: E402
from tracker import EventTracker  # noqa: E402


def slot_start(ts: datetime, interval: int = config.SLOT_MIN) -> datetime:
    """Start of the extraction window holding ts (windows are aligned to midnight)."""
    mins = (ts.hour * 60 + ts.minute) // interval * interval
    return ts.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(minutes=mins)


def load_steps(path: Path, interval: int = config.SLOT_MIN) -> "OrderedDict[datetime, List[Report]]":
    reports = [Report.from_dict(json.loads(l)) for l in open(path) if l.strip()]
    steps: "OrderedDict[datetime, List[Report]]" = OrderedDict()
    for r in sorted(reports, key=lambda r: r.timestamp):
        steps.setdefault(slot_start(r.timestamp, interval), []).append(r)
    return steps


def print_beliefs(snapshot: List[Dict]) -> None:
    for e in snapshot:
        label = e["event_type"] or "event"
        print(f"    {e['event_id']} {label:<14} reports={e['n_reports']}")
        for a in ATTRS:
            b = e[a]
            dist = ", ".join(f"{v}: {p:.0%}" for v, p in b["distribution"][:3])
            shown = b["value"][-5:] if (a == "end_time" and b["value"]) else b["value"]
            print(f"        {a:<10} {str(shown):<24} conf {b['confidence']:.0%}   "
                  f"[{dist}{', ' if dist else ''}unknown: {b['p_unknown']:.0%}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=config.HERE / "sample_reports.jsonl")
    ap.add_argument("--backend", choices=("groq", "flash", "gemini"), default=config.DEFAULT_BACKEND,
                    help="groq | flash (Gemini 3.5 Flash-Lite, batched) | gemini (Gemini Decision 1, per tweet)")
    ap.add_argument("--interval", type=int, default=config.EXTRACT_INTERVAL_MIN,
                    help="minutes of reports per extraction batch (15 = every step, 60 = hourly)")
    ap.add_argument("--model", default=None, help=f"default: {config.GROQ_MODEL} / {config.GEMINI_MODEL}")
    ap.add_argument("--mock", action="store_true", help="use the rule-based stand-in instead of Groq")
    ap.add_argument("--dry-run", action="store_true", help="print batches and token estimates only")
    ap.add_argument("--no-cache", action="store_true", help="keep the cache in memory for this run only")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    steps = load_steps(args.input, args.interval)
    places, place_zone = config.known_places()
    gemini = args.backend == "gemini"
    model = args.model or (config.GEMINI_MODEL if gemini else config.PROVIDERS[args.backend]["model"])

    if args.dry_run and gemini:
        from decision_extractor import build_questions, input_text
        n = sum(len(r) for r in steps.values())
        per = [estimate_tokens(input_text(r) + json.dumps(build_questions(r, places))) for rs in steps.values() for r in rs]
        print(f"{n} requests (one per report), ~{sum(per):,} tokens, ~{sum(per) // max(1, n):,} per report "
              f"(caps {config.GEMINI_LIMITS['tpm']:,} tokens/min, {config.GEMINI_LIMITS['rpd']:,} requests/day)")
        return
    if args.dry_run:
        from extractor import SYSTEM_TEMPLATE
        sys_tok = estimate_tokens(SYSTEM_TEMPLATE.format(places=json.dumps(places)))
        total = 0
        for start, reps in steps.items():
            tok = sys_tok + estimate_tokens(user_message(reps)) + config.OUTPUT_TOKENS_PER_REPORT * len(reps) \
                + config.REASONING_TOKEN_ALLOWANCE
            total += tok
            print(f"{start:%H:%M}  {len(reps):>3} reports  ~{tok:,} tokens")
        print(f"{len(steps)} calls, ~{total:,} tokens "
              f"(daily caps {config.LIMITS['rpd']} requests / {config.LIMITS['tpd']:,} tokens)")
        print(f"system prompt alone: ~{sys_tok:,} tokens per call")
        return

    cache = ExtractionCache(None if (args.mock or args.no_cache) else config.CACHE_PATH)
    if gemini:
        from decision_extractor import DecisionExtractor
        from gemini_decision_client import GeminiDecisionClient
        if args.mock:
            from mock_model import MockDecisions
            client = GeminiDecisionClient(model="mock-decision", transport=MockDecisions(), usage_log=None)
        else:
            client = GeminiDecisionClient(model=model)
        extractor = DecisionExtractor(client, cache, places, place_zone)
    else:
        if args.mock:
            from mock_model import MockGroq
            client = GroqClient(model="mock", transport=MockGroq(), usage_log=None, provider=args.backend)
        else:
            client = GroqClient(model=model, provider=args.backend)
        extractor = BatchExtractor(client, cache, places, place_zone)
    tracker = EventTracker(place_zone)
    out_dir = args.out or config.OUTPUT_DIR / f"{args.input.stem}_{client.model.replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for start, reps in steps.items():
        now = start + timedelta(minutes=args.interval)
        t0 = time.perf_counter()
        try:
            extractions = extractor.extract(reps)
        except DailyLimitReached as e:
            print(f"Stopped at {start:%H:%M}: {e}")
            break
        log = tracker.process_step(extractions, reps, now)
        snap = tracker.snapshot(now)

        print(f"\n=== step {start:%H:%M}-{now:%H:%M}: {len(reps)} reports, extracted in {time.perf_counter() - t0:.1f} s ===")
        for line, r in zip(log, sorted(reps, key=lambda r: r.timestamp)):
            added = ", ".join(f"{a} +{w}" for a, w in line["added"].items()) or "-"
            print(f"  {r.report_id} [{r.source_type:<7}] -> {line['event_id'] or '--':<3} {line['rule']:<34} {added}")
        print("  beliefs:")
        print_beliefs(snap)

        with open(out_dir / f"step_{start:%H%M}.json", "w") as f:
            json.dump({"step_start": f"{start:%Y-%m-%d %H:%M}", "step_end": f"{now:%Y-%m-%d %H:%M}",
                       "extractions": [x.to_json() for x in extractions], "assignments": log, "events": snap},
                      f, indent=2, default=str)

    print(f"\nAPI calls: {extractor.stats['calls']}  cache hits: {cache.hits}  "
          f"single retries: {extractor.stats['single_retries']}  failed: {extractor.stats['failed']}")
    if not args.mock:
        tokens = getattr(client, "tokens_today", None)
        print(f"Used today on {client.model}: {client.requests_today} requests"
              + (f", {tokens:,} tokens" if tokens is not None else f"; this run {client.session_tokens:,} tokens"))
    print(f"Step files written to {out_dir}")


if __name__ == "__main__":
    main()
