"""Measure cost, speed and accuracy per batch size, and estimate how many reports fit per step.

    python3 benchmark.py                 # Gemini 3.5 Flash-Lite (default), batches of 25 and 100
    python3 benchmark.py --sizes 25 100 250 --span 3600
    python3 benchmark.py --backend groq  # Groq, batch sizes 1 5 10 20 30 (about 20K tokens)
    python3 benchmark.py --backend gemini --sizes 1 10 30   # Gemini Decision 1: one request per tweet

Uses fresh synthetic tweets and an in-memory cache, so every call really goes to Groq.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from cache import ExtractionCache  # noqa: E402
from extractor import BatchExtractor, Extraction, Report, validate  # noqa: E402
from groq_client import GroqClient  # noqa: E402

TEMPLATES = [
    "heading to {v} for the {t}, doors opening soon and it runs until {h}",
    "line outside {v} for tonight's {t} is already huge, expecting {m} people",
    "inside {v} right now for the {t}, easily {m} people here until {h}",
    "{v} {t} lets out at {h}. good luck getting a cab",
    "anyone else at the {t} at {v}? ends {h} right?",
    "just got to {v} for the {t}, this place is packed",
    "heard like {m} people are at {v} tonight",
    "Organizers say {m} ticket holders are expected at {v} for tonight's {t}, scheduled through {h}.",
    "[venue feed] {v}: {t} in progress, est. attendance {m}, ends {h}",
    "traffic on 8th ave is a nightmare rn, why is everyone out tonight",
    "new pizza place on 34th st is fire, go try it",
]
TYPES = ["concert", "basketball game", "hockey game", "comedy show", "boxing match"]
SOURCES = ["twitter"] * 6 + ["news", "feed"]


TRUTH = {}   # report_id -> the values the text really states (None = not stated)
HOURS = {"9:45 PM": "21:45", "10:00 PM": "22:00", "10:30 PM": "22:30", "22:45": "22:45", "11 pm": "23:00"}


def synthetic(n: int, rng: random.Random, start: datetime, tag: str, span_s: int = 900):
    out = []
    for i in range(n):
        h = rng.choice(list(HOURS))
        t, v, m = rng.choice(TEMPLATES), rng.choice(list(config.VENUES)), rng.randrange(20, 200) * 100
        text = t.format(v=v, t=rng.choice(TYPES), h=h, m=f"{m:,}")
        text += rng.choice(["", " 🔥", " lol", " #nyc", " smh", f" ({rng.randrange(1, 99)})"])
        rid = f"{tag}-{i:03d}"
        TRUTH[rid] = {"location": v if "{v}" in t else None, "end_time": HOURS[h] if "{h}" in t else None,
                      "magnitude": m if "{m}" in t else None}
        out.append(Report(rid, text, rng.choice(SOURCES),
                          start + timedelta(seconds=rng.randrange(span_s)), f"u{rng.randrange(10**6)}"))
    return out


def score(extractions) -> dict:
    """Compare extractions with TRUTH. Attendance counts as right within 15%."""
    res = {"right": 0, "wrong": 0, "invented": 0, "missed": 0}
    for x in extractions:
        for a, tv in TRUTH[x.report_id].items():
            c = x.claims.get(a) if x.ok else None
            got = None if c is None else (c.value.strftime("%H:%M") if a == "end_time" else c.value)
            if tv is None:
                res["right" if got is None else "invented"] += 1
            elif got is None:
                res["missed"] += 1
            elif got == tv or (a == "magnitude" and abs(got / tv - 1) <= 0.15):
                res["right"] += 1
            else:
                res["wrong"] += 1
    return res


def fit(xs, ys):
    """Least-squares line y = a + b x."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sum((x - mx) ** 2 for x in xs) or 1)
    return my - b * mx, b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=None,
                    help="default: 25 100 (flash), 1 5 10 20 30 (groq), 1 10 30 (gemini)")
    ap.add_argument("--seed", type=int, default=int(time.time()))
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", choices=("groq", "flash", "gemini"), default=config.DEFAULT_BACKEND)
    ap.add_argument("--span", type=int, default=900, help="seconds the tweets' posting times are spread over")
    args = ap.parse_args()
    args.sizes = args.sizes or {"flash": [25, 100], "groq": [1, 5, 10, 20, 30], "gemini": [1, 10, 30]}[args.backend]
    if args.backend == "gemini":
        return gemini_main(args)
    args.model = args.model or config.PROVIDERS[args.backend]["model"]

    client = GroqClient(model=args.model, provider=args.backend)
    ex = BatchExtractor(client, ExtractionCache(None))
    rng = random.Random(args.seed)
    start = datetime(2026, 3, 16, 20, 0)
    rows = []
    print(f"model {client.model}  (tweets spread over {args.span // 60} min)\n{'batch':>5} {'round-trip':>10} "
          f"{'waited':>7} {'prompt':>7} {'output':>7} {'total':>7} {'answered':>9} {'correct':>9} {'wrong':>5} "
          f"{'invent':>6} {'missed':>6}")
    for n in args.sizes:
        batch = synthetic(n, rng, start, f"b{n}-{args.seed}", args.span)
        got = ex._call(batch)
        rec = client.last_result
        u = rec.usage
        xs = [validate(got[r.report_id], r, ex.place_zone) if r.report_id in got
              else Extraction(r.report_id, ok=False) for r in batch]
        sc = score(xs)
        rows.append((n, rec.latency_s, u.get("total_tokens", 0)))
        print(f"{n:>5} {rec.latency_s:>9.2f}s {rec.waited_s:>6.1f}s {u.get('prompt_tokens', 0):>7,} "
              f"{u.get('completion_tokens', 0):>7,} {u.get('total_tokens', 0):>7,} {len(got):>4}/{n:<4} "
              f"{sc['right']:>4}/{3 * n:<4} {sc['wrong']:>5} {sc['invented']:>6} {sc['missed']:>6}")

    ns = [r[0] for r in rows]
    fixed_tok, per_tok = fit(ns, [r[2] for r in rows]) if len(rows) > 1 else (0, rows[0][2] / rows[0][0])
    fixed_s, per_s = fit(ns, [r[1] for r in rows]) if len(rows) > 1 else (0, rows[0][1] / rows[0][0])
    print(f"\ntokens per call  ~ {fixed_tok:,.0f} fixed + {per_tok:,.0f} per report")
    print(f"time per call    ~ {fixed_s:.2f} s fixed + {per_s * 1000:,.0f} ms per report")

    lim = client.limits
    tpm, tpd, rpm, rpd = lim["tpm"], lim["tpd"], lim["rpm"], lim["rpd"]
    out_cap = (65_536 - ex.reasoning_allowance - 200) // ex.output_per_report
    max_batch = min(int((tpm - fixed_tok) // per_tok), out_cap, ex.max_reports)
    print(f"\nlargest single batch: ~{max_batch} reports (limits: {tpm:,} tokens/min, 65,536 output tokens, "
          f"configured cap {ex.max_reports}), ~{fixed_s + per_s * max_batch:.0f} s")
    print(f"requests per day: {rpd:,}  ->  hourly batches use 24, 15-min batches use 96")
    if tpd < 10**11:
        budget = tpd * config.SAFETY
        print(f"per 15-min step, the daily cap ({budget:,.0f} usable tokens) spread over a day's uncached steps:")
        for steps in (16, 32, 64, 96):
            per_step = min(15 * max_batch, int((budget / steps - fixed_tok) // per_tok)) if per_tok else 0
            print(f"    {steps:>3} steps/day ({steps // 16} evening scenario{'s' if steps > 16 else ''} of 4 h) -> "
                  f"~{max(per_step, 0):,} reports per step")
    else:
        print(f"no daily token cap: per hour, up to {rpm} calls/min x {max_batch} reports, limited by "
              f"{tpm:,} tokens/min -> ~{int(tpm // per_tok):,} reports per minute")


def gemini_main(args) -> None:
    """Gemini Decision 1 has no batches: time a step's tweets sent concurrently, one request each."""
    from decision_extractor import DecisionExtractor
    from gemini_decision_client import GeminiDecisionClient
    client = GeminiDecisionClient(model=args.model or config.GEMINI_MODEL)
    rng = random.Random(args.seed)
    start = datetime(2026, 3, 16, 20, 0)
    print(f"model {client.model}, {config.GEMINI_WORKERS} requests in flight\n"
          f"{'tweets':>6} {'wall':>7} {'per tweet':>10} {'tokens':>8} {'tok/tweet':>9} {'ok':>7}")
    rows = []
    for n in args.sizes:
        ex = DecisionExtractor(client, ExtractionCache(None))
        tok0 = client.session_tokens
        t0 = time.perf_counter()
        out = ex.extract(synthetic(n, rng, start, f"g{n}-{args.seed}"))
        wall = time.perf_counter() - t0
        tok = client.session_tokens - tok0
        rows.append((n, wall, tok))
        print(f"{n:>6} {wall:>6.2f}s {wall / n * 1000:>8.0f}ms {tok:>8,} {tok / n:>9,.0f} "
              f"{sum(x.ok for x in out):>3}/{n:<3}")
    per_tok = sum(r[2] for r in rows) / sum(r[0] for r in rows)
    lim = config.GEMINI_LIMITS
    per_min = min(lim["rpm"], int(lim["tpm"] // per_tok))
    print(f"\n~{per_tok:,.0f} tokens per tweet (no output tokens)")
    print(f"per minute: ~{per_min} tweets (limits {lim['rpm']} requests, {lim['tpm']:,} tokens)")
    print(f"per 15-min step: ~{15 * per_min:,} tweets;  per day: {int(lim['rpd'] * config.SAFETY):,} tweets "
          f"(no published daily token cap)")


if __name__ == "__main__":
    main()
