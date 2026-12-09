"""Settings for the Groq event-extraction test bed. Standard library only."""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ZONES_CSV = ROOT / "data" / "processed" / "zones.csv"
CACHE_PATH = HERE / "cache" / "extractions.sqlite"
USAGE_LOG = HERE / "cache" / "usage.jsonl"
OUTPUT_DIR = HERE / "outputs"

# ---------------------------------------------------------------- Groq
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
API_KEY_ENV = "GROQ_API_KEY"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

# Base (free/developer) limits for openai/gpt-oss-120b and -20b from
# console.groq.com/docs/rate-limits (Dec 2026). Your account's real numbers are at
# console.groq.com/settings/limits; override here if they differ.
LIMITS = {"rpm": 30, "rpd": 1000, "tpm": 8000, "tpd": 200_000}
SAFETY = 0.9                      # stop at 90% of the daily caps

# ---------------------------------------------------------------- Gemini Decision 1 (separate backend)
GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
GEMINI_KEY_ENV = "GEMINI_API_KEY"
GEMINI_MODEL = os.environ.get("GEMINI_DECISION_MODEL", "gemini-decision-1")
# Free tier from aistudio.google.com/docs/rate-limits (Dec 2026). No daily token cap is published.
GEMINI_LIMITS = {"rpm": 200, "rpd": 10_000, "tpm": 50_000}
GEMINI_WORKERS = 8                # tweets sent at the same time (one request per tweet)
END_SLOTS_BEFORE_MIN = 120        # end-time options run from 2 h before posting...
END_SLOTS_AFTER_MIN = 480         # ...to 8 h after, every 15 minutes
DECISION_MIN_PROB = 0.3          # claim the best real option if at least this likely, even if "not stated" is ahead
MAG_BIN_RATIO = 1.3               # attendance options are ranges ~30% wide (centre within ~15%)
MAG_MIN, MAG_MAX = 200, 120_000
EVENT_TYPES = [                   # the stream generator's types, plus a catch-all
    "concert", "arena tour", "album release show", "symphony performance", "opera premiere",
    "comedy show", "awards show", "charity gala", "basketball game", "hockey game", "playoff game",
    "soccer match", "boxing match", "tennis tournament", "charity 5K run", "film festival screening",
    "tech expo", "design convention", "book fair", "food fair", "outdoor night market",
    "street festival", "cultural parade", "public rally", "other event",
]

# ---------------------------------------------------------------- batching
SLOT_MIN = 15                     # one batch per 15-minute simulation step
MAX_REPORTS_PER_CALL = 25
MAX_EST_TOKENS_PER_CALL = 7000    # prompt + expected output; keeps one call under the 8K TPM cap
OUTPUT_TOKENS_PER_REPORT = 200     # measured ~145 incl. hidden reasoning; headroom avoids cut-off answers
REASONING_TOKEN_ALLOWANCE = 800

# ---------------------------------------------------------------- OpenAI-compatible providers (batch extractor)
# Gemini 3.5 Flash-Lite through Google's OpenAI-compatible endpoint. Free-tier limits from the
# project's AI Studio rate-limit page (Dec 2026): 15 RPM, 250K TPM, 500 RPD, no daily token cap shown.
FLASH_MODEL = os.environ.get("GEMINI_FLASH_MODEL", "gemini-3.5-flash-lite")
FLASH_LIMITS = {"rpm": 15, "rpd": 500, "tpm": 250_000, "tpd": 10**12}
EXTRACT_INTERVAL_MIN = 15         # how often reports are sent for extraction (60 = hourly batches)
DEFAULT_BACKEND = "flash"         # flash (Gemini 3.5 Flash-Lite) | groq | gemini (Decision 1)

PROVIDERS = {
    "groq": {"name": "Groq", "base_url": GROQ_BASE_URL, "key_env": API_KEY_ENV, "model": GROQ_MODEL,
             "limits": LIMITS, "max_reports": MAX_REPORTS_PER_CALL, "max_est_tokens": MAX_EST_TOKENS_PER_CALL,
             "output_per_report": OUTPUT_TOKENS_PER_REPORT, "reasoning_allowance": REASONING_TOKEN_ALLOWANCE,
             "key_help": "console.groq.com/keys"},
    "flash": {"name": "Gemini Flash-Lite", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
              "key_env": GEMINI_KEY_ENV, "model": FLASH_MODEL, "limits": FLASH_LIMITS,
              "max_reports": 250, "max_est_tokens": 120_000,     # 1M-token input, 65K-token output per call
              "output_per_report": 200, "reasoning_allowance": 1000, "key_help": "aistudio.google.com/apikey"},
}

# ---------------------------------------------------------------- belief tracking
SOURCE_RELIABILITY = {"twitter": 0.5, "news": 0.8, "feed": 0.9, "trusted": 3.0}
DEFAULT_RELIABILITY = 0.4
HALF_LIFE_MIN = 90.0              # evidence weight halves every 90 minutes
PRIOR_UNKNOWN_WEIGHT = 1.0        # pseudo-evidence for "we don't know yet"
COPY_EXTRA_WEIGHT = 0.2           # each extra copy of a report adds 20% of one report
COPY_SIMILARITY = 0.8             # word-overlap (Jaccard) at which two reports count as copies
AMBIGUOUS_WEIGHT = 0.5            # weight for reports attached only because one event was active
CONFLICT_CONFIDENCE = 0.25         # belief needed before a disagreeing report counts as a conflict
TIME_TOLERANCE_MIN = 15           # end times this close count as the same claim
MAG_TOLERANCE = 0.15              # attendance figures within 15% count as the same claim
MAG_BIN = 250
ACTIVE_WINDOW_MIN = 360           # forget events with no reports for 6 hours
ENDED_GRACE_MIN = 60              # ...or that ended more than an hour ago

# Venue -> TLC zone name. Copied from src/contracts.py so this folder needs no pandas.
VENUES = {
    "Madison Square Garden": "Penn Station/Madison Sq West",
    "Radio City Music Hall": "Midtown Center",
    "Carnegie Hall": "Midtown North",
    "Lincoln Center": "Lincoln Square East",
    "Beacon Theatre": "Upper West Side South",
    "Javits Center": "West Chelsea/Hudson Yards",
    "Apollo Theater": "Central Harlem",
    "Webster Hall": "East Village",
}

# Nicknames the model might return instead of the exact name.
ALIASES = {
    "msg": "Madison Square Garden",
    "the garden": "Madison Square Garden",
    "radio city": "Radio City Music Hall",
    "the beacon": "Beacon Theatre",
    "beacon theater": "Beacon Theatre",
    "the apollo": "Apollo Theater",
    "javits": "Javits Center",
}


def known_places(path: Path = ZONES_CSV) -> Tuple[List[str], Dict[str, int]]:
    """Venue names first, then every Manhattan TLC zone name, each mapped to a zone id."""
    zone_ids: Dict[str, int] = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                zone_ids[row["zone_name"]] = int(row["zone_id"])
    names = list(VENUES)
    place_zone = {v: zone_ids.get(z, -1) for v, z in VENUES.items()}
    for z, zid in zone_ids.items():
        if z not in place_zone:
            names.append(z)
            place_zone[z] = zid
    return names, place_zone
