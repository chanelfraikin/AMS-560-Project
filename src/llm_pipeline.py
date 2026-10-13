"""
Three-phase LLM pipeline, so the model runs ONCE per unique message and the simulation grid
never needs a model:

  1. dump        generate every report stream of a grid on CPU, write the unique messages
                 python -I src/llm_pipeline.py dump --full --seeds 5 --out results/messages.jsonl
  2. extract     run the model over the uncached messages (the GPU / API job), fill the claim cache
                 python -I src/llm_pipeline.py extract --messages results/messages.jsonl \\
                        --cache results/claims_cache.json --backend ollama --model qwen3:8b
  3. score       extraction accuracy of the cache against the values each message encodes
                 python -I src/llm_pipeline.py score --messages results/messages.jsonl --cache results/claims_cache.json
  then the grid: python -I src/experiment_harness.py --full --seeds 5 --claims-cache results/claims_cache.json

  paraphrase     one-off: have the model rewrite each template N ways (keeps placeholders), for
                 GeneratorConfig(text_backend="bank", bank_path=...) / --bank in the harness
                 python -I src/llm_pipeline.py paraphrase --backend ollama --n 20 --out results/paraphrase_bank.json

--backend dryrun uses the regex extractor instead of a model, to test the whole pipeline anywhere.
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
import argparse
import itertools
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import pandas as pd

from contracts import ATTRS, ROOT, Zones, mag_bin
from event_ingestor import ClaimCache, LLMExtractor, parse_clock
from event_stream_generator import CONDITIONS, TEMPLATES, ErrorSpec, EventStreamGenerator, GeneratorConfig
from experiment_harness import default_scenario

RESULTS = ROOT / "results"


def _grid_args(ap):
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--attrs", nargs="+"); ap.add_argument("--sizes", nargs="+"); ap.add_argument("--conditions", nargs="+")
    ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--magnitude", type=int, default=15000)
    ap.add_argument("--bank", default=None, help="paraphrase bank JSON to generate from")


def _cells(args):
    attrs = args.attrs or (list(ATTRS) if args.full else ["location"])
    sizes = args.sizes or (["small", "medium", "large"] if args.full else ["medium"])
    conds = args.conditions or list(CONDITIONS)
    return list(itertools.product(attrs, sizes, conds))


# ---------------------------------------------------------------- 1. dump
def dump(args):
    zones = Zones(); sc = default_scenario(args.magnitude); ev = sc.true_event
    cfg = GeneratorConfig(text_backend="bank", bank_path=args.bank) if args.bank else GeneratorConfig()
    seen: Dict[str, dict] = {}
    for (a, s, c), seed in itertools.product(_cells(args), range(args.seeds)):
        gen = EventStreamGenerator(zones, cfg, seed=seed)            # same seed as the harness -> same stream
        reports = gen.generate(ev, sc.start, sc.end, ErrorSpec(a, s, c))
        for attr in ATTRS:                                          # verification channel texts too
            reports += gen.trusted_reports(ev, attr, sc.start)
        for r in reports:
            k = ClaimCache.key(r.text)
            if k not in seen:
                seen[k] = {"hash": k, "text": r.text, "source_type": r.source_type,
                           "truth": {a2: (v.isoformat() if hasattr(v, "isoformat") else v) for a2, v in r.truth.items()}}
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for row in seen.values():
            f.write(json.dumps(row) + "\n")
    print(f"{len(seen)} unique messages from {len(_cells(args)) * args.seeds} streams -> {out}")


# ---------------------------------------------------------------- 2. extract
def extract(args):
    from llm_backend import make_backend
    backend = make_backend(args.backend, args.model, args.endpoint)
    zones = Zones(); ext = LLMExtractor(zones, backend, fallback=False)
    cache = ClaimCache(args.cache)
    rows = [json.loads(l) for l in open(args.messages)]
    todo = [r for r in rows if cache.get(r["text"]) is None][: args.limit or None]
    print(f"{len(rows)} messages, {len(cache)} cached, {len(todo)} to extract with {backend.describe()}")
    t0 = time.perf_counter(); errors = 0
    for i, r in enumerate(todo, 1):
        try:
            cache.put(r["text"], backend.extract(r["text"], ext.known_names))
        except Exception as e:                                       # keep going; the miss stays a miss
            errors += 1
            print(f"  ! {r['hash'][:8]}: {str(e)[:120]}")
        if i % args.save_every == 0 or i == len(todo):
            cache.save()
            rate = (time.perf_counter() - t0) / i
            print(f"  {i}/{len(todo)} done, {rate:.2f} s/message, ~{rate * (len(todo) - i) / 60:.1f} min left")
    cache.save()
    meta = {"backend": backend.describe(), "messages": str(args.messages), "n_cached": len(cache), "errors": errors,
            "finished": pd.Timestamp.now().isoformat()}
    Path(args.cache).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print("cache:", args.cache, "| errors:", errors)
    score(args)


# ---------------------------------------------------------------- 3. score
def score(args):
    zones = Zones(); ext = LLMExtractor(zones, None, fallback=False); cache = ClaimCache(args.cache)
    rows = [json.loads(l) for l in open(args.messages)]
    tot, ok, missing = Counter(), Counter(), 0
    for r in rows:
        out = cache.get(r["text"])
        if out is None:
            missing += 1; continue
        truth = r["truth"]
        if "location" in truth:
            tot["location"] += 1; ok["location"] += ext.map_location(out.get("location_name")) == truth["location"]
        if "end_time" in truth:
            t = pd.Timestamp(truth["end_time"]); hm = parse_clock(out.get("end_time"))
            tot["end_time"] += 1; ok["end_time"] += hm == (t.hour, t.minute)
        if "magnitude" in truth:
            m = out.get("magnitude")
            tot["magnitude"] += 1; ok["magnitude"] += isinstance(m, (int, float)) and mag_bin(m) == truth["magnitude"]
    print(f"extraction accuracy over {len(rows) - missing} cached messages ({missing} not in cache):")
    acc = {}
    for a in ATTRS:
        acc[a] = ok[a] / tot[a] if tot[a] else float("nan")
        print(f"  {a:10s} {ok[a]:5d}/{tot[a]:5d}  {100 * acc[a]:5.1f}%")
    Path(args.cache).with_suffix(".accuracy.json").write_text(json.dumps({"n": len(rows) - missing, "missing": missing, **acc}, indent=1))
    return acc


# ---------------------------------------------------------------- paraphrase bank
def paraphrase(args):
    from llm_backend import make_backend
    backend = make_backend(args.backend, args.model, args.endpoint)
    bank: Dict[str, List[str]] = {}
    for source_type, tpls in TEMPLATES.items():
        for tpl, _m in tpls:
            vs = backend.paraphrase(tpl, source_type, args.n)
            bank[tpl] = sorted(set(vs))
            print(f"  {source_type:8s} {len(bank[tpl]):2d} variants  <- {tpl[:60]}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(bank, indent=1))
    print(f"bank with {sum(len(v) for v in bank.values())} variants -> {args.out}  ({backend.describe()})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump"); _grid_args(d); d.add_argument("--out", default=str(RESULTS / "messages.jsonl"))
    for name in ("extract", "score"):
        e = sub.add_parser(name)
        e.add_argument("--messages", default=str(RESULTS / "messages.jsonl")); e.add_argument("--cache", default=str(RESULTS / "claims_cache.json"))
        if name == "extract":
            e.add_argument("--backend", default="ollama"); e.add_argument("--model", default=None); e.add_argument("--endpoint", default=None)
            e.add_argument("--limit", type=int, default=0); e.add_argument("--save-every", type=int, default=25)
    pp = sub.add_parser("paraphrase")
    pp.add_argument("--backend", default="ollama"); pp.add_argument("--model", default=None); pp.add_argument("--endpoint", default=None)
    pp.add_argument("--n", type=int, default=20); pp.add_argument("--out", default=str(RESULTS / "paraphrase_bank.json"))
    args = ap.parse_args(argv)
    {"dump": dump, "extract": extract, "score": score, "paraphrase": paraphrase}[args.cmd](args)


if __name__ == "__main__":
    main()
