# LLM_test: batched LLM extraction and event belief tracking

A standalone test bed for the "reader" part of the system: it turns noisy text about events
(tweets, news snippets, venue feeds) into a running belief about each event's **location**,
**end time** and **attendance (magnitude)**, with a confidence for each.

- Default model: **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`, free tier, needs `GEMINI_API_KEY`).
  Groq (`--backend groq`, `openai/gpt-oss-120b`) and Gemini Decision 1 (`--backend gemini`) are
  still available.
- Standard library only (Python 3.10+). No pandas, no `pip install`.
- Independent of `src/llm_backend.py`; nothing else in the repo imports it yet.

## How it works

```
reports in one 15-min step
        │
        ▼
 extractor.py ── cache hit? ──yes──► stored answer
        │ no                              │
        ▼                                 │
 one model call for the whole step        │
 (groq_client.py: pacing, 429 retries)    │
        │                                 │
        ▼                                 ▼
 checked answer per report: value + confidence + quote for each attribute
        │
        ▼
 tracker.py: match report to an event ──► add evidence ──► belief per attribute
```

Every 15 minutes of simulated time:

1. **Batch.** All reports posted in that step go to the model in one request (split only above
   20 reports or ~6K tokens).
2. **Extract.** For each report the model returns what *that report* states, and nothing else:
   - `about_event`: false for spam, ads, unrelated chatter
   - `event_type` (e.g. "concert") and `event_name` (performer, teams) if given
   - `location`, `end_time`, `magnitude`: each `{value, confidence, evidence}`
   - `crowd_signal`: none / low / medium / high, from words like "packed"
3. **Check.** Answers are validated in code before they are used (see below).
4. **Track.** Each report is matched to a tracked event, or starts a new one, and adds
   evidence **only for the attributes it states**.
5. **Output.** A belief per event and attribute, written to `outputs/<run>/step_HHMM.json`.

### Example

> tweet, 20:00: "OMG, MSG is packed, so many people. Hard to get a cab."

Groq returns location = Madison Square Garden (evidence "MSG"), crowd_signal = high, and no end
time or attendance. The tracker attaches it to the MSG event and raises only the location
belief; end time and attendance are left exactly as they were. "Packed" is never turned into a
number.

## Design choices

### The model extracts, the tracker remembers

The model sees each report on its own and never sees the tracked events or other reports'
answers. Event memory, matching and belief updates are plain Python in `tracker.py`, because:

- the experiment plants wrong, copied, stale and contradictory reports on purpose; a model that
  saw the current belief could quietly "fix" them and hide the effect being measured;
- the same reports always give the same beliefs;
- each report's answer can be cached on its own.

### What "confidence" means

The model's confidence says **how clearly the report states a value**, not whether the value is
true: 0.9–1.0 stated plainly, 0.6–0.8 approximate ("around 10", "like 15k"), 0.3–0.5 hedged or
a question ("ends 11 right?"). Whether a value is *true* is the tracker's job.

In practice `gpt-oss-120b` gives 1.0 to most plain statements and only scores real hedges lower,
so source reliability, copy discounting and ageing do most of the weighting.

### Checks on every answer

| Check | Action |
|---|---|
| Location not one of the 8 venues or 66 Manhattan zone names (nicknames like "MSG" allowed) | dropped |
| End time unreadable | dropped |
| End time "00:30" posted at 22:00 | placed on the next day (window: 6 h before to 18 h after posting) |
| Attendance not a number or out of range | dropped |
| Quoted evidence not actually in the report | confidence halved |
| Report missing from a batch answer, or malformed | re-sent on its own once |
| Model rejects the strict JSON schema | switches to plain JSON mode |

### Matching a report to an event

Tried in order:

1. **Same name** (performer, teams, title).
2. **Same place** as an active event.
3. **Only active event of this type.** A different place becomes *competing evidence* for that
   event (e.g. MSG 78% vs Javits 7%), not a new event, unless the report also disagrees on
   end time or attendance, which suggests a genuinely different event.
4. **Only one event active at all**: attached at half weight.

Otherwise the report is left unassigned rather than guessed. A report with no place or name
cannot start a new event.

### Belief and confidence per attribute

```
weight of a report  = source reliability × model confidence × decay(age) × copy discount
P(value)            = weight on that value / (1 + total weight)
P(unknown)          = 1 / (1 + total weight)
confidence          = P(most likely value)
```

| Ingredient | Default | Why |
|---|---|---|
| Source reliability | twitter 0.5, news 0.8, feed 0.9, trusted 3.0 | official sources should outweigh tweets |
| Decay | weight halves every 90 min | stale reports should fade |
| Copy discount | a group of k copies counts as 1 + 0.2(k − 1) reports | one wrong message retweeted is still one source |
| Copies | same account, or ≥ 80% word overlap | catches retweets and reposts |
| Agreeing claims | end times within 15 min, attendance within 15% | "15,000" and "15k" support each other |
| Prior "unknown" weight | 1.0 | one tweet never makes the system certain |
| Event expiry | 6 h without reports, or 1 h after a confident end time | drop finished events |

The most likely end time is put on the simulator's 15-minute grid and attendance is rounded to
250, matching `src/contracts.py`.

### Rate limits and budget (Groq)

Groq's base limits for `gpt-oss-120b`: 30 requests/min, 1,000 requests/day, 8K tokens/min,
200K tokens/day (check your account at console.groq.com/settings/limits).

- Calls are spaced to stay under the per-minute limits.
- On HTTP 429 the client waits as long as Groq asks (`retry-after`), then retries.
- It stops cleanly at 90% of either daily cap (`DailyLimitReached`) instead of looping; cached
  answers still work.
- Every call is logged to `cache/usage.jsonl` with its token count.

Measured with `benchmark.py` (Dec 2026, `gpt-oss-120b`):

| Batch | Round trip | Tokens | Complete |
|---:|---:|---:|---:|
| 1 | 0.95 s | 1,635 | 1/1 |
| 10 | 5.3 s | 4,077 | 10/10 |
| 20 | 10.5 s | 6,776 | 20/20 |
| 25 | 11.5 s | 7,819 | 25/25 |

Rule of thumb: **~1,430 tokens fixed per call + ~260 per report**, and ~0.7 s + ~0.45 s per
report. The largest batch that fits under 8K tokens/min is about 25 reports. Speed is never the
limit; the token caps are:

| Uncached steps per day | Reports per 15-min step |
|---|---:|
| 16 (one 4-hour evening) | ~37 |
| 32 (two evenings) | ~16 |
| 64 (four evenings) | ~5 |

Within a single step the per-minute cap alone would allow ~375 reports (one full call a minute),
but that would use most of the day's tokens. Re-running a scenario costs nothing (see cache).

### Disk cache

`cache/extractions.sqlite` stores the model's raw answer for each report. The key is built from
the model, prompt version, place list, and the report's text, source type and posting time;
change any of them and the old answers are simply not used.

- The fact-checking strategies (none / generic / confidence / ours) read the same messages, so
  only the first one pays for extraction.
- Re-runs after changes to the controller, optimizer or tracker make no API calls.
- The cache keeps the exact answers behind reported results; commit it with them so others can
  reproduce the numbers without an API key.

## Other backend: Gemini Decision 1

`--backend gemini` swaps the Groq extractor for Google's `gemini-decision-1` (Gemini Decisions API,
released Nov 2026). The tracker, cache and output files are shared; only the client
(`gemini_decision_client.py`) and extractor (`decision_extractor.py`) differ.

Gemini Decision 1 does not write text. Each request sends **one tweet** with a fixed set of
questions, and every answer comes back as probabilities:

| Question | Type | Options |
|---|---|---|
| `about_event` | yes/no | |
| `location` | choice | 8 venues + 66 zones + "not stated" (nicknames hinted, e.g. MSG) |
| `end_time` | choice | 15-min times from 2 h before to 8 h after posting, each labelled with its offset + "not stated" |
| `magnitude` | choice | 25 attendance ranges ~30% wide (200 to 141,100) + "not stated" |
| `event_type` | choice | the generator's 24 event types + "other event" + "not stated" |
| `hedged` | yes/no | is the writer unsure ("I heard", "ends 11 right?") |

Turned into the same per-report claims the tracker uses:

- a value is claimed from the most likely real option if it has at least 30% probability;
- confidence = probability of that option × (1 − 0.5 × P(hedged));
- attendance becomes the centre of its range (within ~15% of the stated number), end time is
  placed on the right day around the posting time;
- the full probability for every option is kept in `distributions` in the step files.

Compared with the Groq path:

| | Groq (`gpt-oss-120b`) | Gemini Decision 1 |
|---|---|---|
| Requests | one per 15-min step | one per tweet, 8 in flight |
| Tweets influence each other? | possible within a batch | never |
| Values | exact, written by the model | picked from lists (no invented values possible) |
| Confidence | model's self-rating (coarse) | probabilities |
| Evidence quotes | yes, checked | none |
| Event names | yes | no (free text not possible) |
| Free-tier limits | 30 req/min, 1,000 req/day, 8K tok/min, 200K tok/day | 200 req/min, 10,000 req/day, 50K tok/min, no daily token cap |
| Tokens per tweet (measured) | ~340 in batches of ~20 | ~2,345 (option lists count as input) |
| Time per request (measured) | 5.6 s for a batch of 12 | median 0.41 s per tweet, 8 in parallel |
| Tweets per minute | ~23 (8K tokens/min) | ~21 (50K tokens/min) |
| Tweets per day | ~525 (200K tokens/day) | ~9,000 (10,000 requests/day) |
| Accuracy, 30 clean + 12 messy tweets (Dec 2026) | 124/126 | 124/126 |

Both missed only the same two "capacity N" feed lines (capacity is not attendance). Gemini's
end-time options are labelled with their offset from posting ("45 min after posting") so relative
times resolve, and the best real option is claimed whenever it is at least 30% likely, even if
"not stated" scores higher, so near ties become weaker evidence instead of nothing. Free-tier
inputs may be used by Google to improve its products.

## Default backend: Gemini 3.5 Flash-Lite (large batches)

This is the default (`--backend flash`, set by `DEFAULT_BACKEND` in `config.py`). It runs the same batch extractor as Groq (same prompt, schema, checks and cache)
against `gemini-3.5-flash-lite` through Google's OpenAI-compatible endpoint, using
`GEMINI_API_KEY`. Thinking cannot be switched off on Gemini 3.x; it runs at `minimal`.
Providers are defined in `config.PROVIDERS`, so another OpenAI-compatible service is one entry.

Free-tier limits (from the project's AI Studio rate-limit page, Dec 2026): **15 requests/min,
250,000 tokens/min, 500 requests/day**, no daily token cap shown. Calls carry up to 65,536 output
tokens, so one call holds about 250 tweets (configured cap; ~180 output tokens per tweet).

Measured (synthetic tweets spread over one hour, one call each):

| Batch | Round trip | Tokens | Complete | Correct values |
|---:|---:|---:|---:|---:|
| 25 | 8.1 s | 7,053 | 25/25 | 75/75 |
| 100 | 30.7 s | 26,148 | 100/100 | 300/300 |
| 250 | 78.8 s | 63,866 | 250/250 | 750/750 |

About 810 tokens per call plus ~250 per tweet. On the 30 clean + 12 messy known-answer tweets it
scored 126/126 (it counts "capacity N" as attendance, like gpt-oss-20b).

### Extraction interval

`--interval 60` sends one batch per hour instead of one per 15-minute step; the tracker updates
when each window closes. Beliefs end up the same, but they arrive later: a report posted at 20:04
is only used at 21:00, so the controller plans three of every four 15-minute steps on beliefs up to
an hour old. Flash-Lite's limits allow 15-minute batches anyway (96 requests a day; 16 per 4-hour
evening, ~31 evenings a day); hourly batching only matters beyond that.

## Setup

1. Create a Gemini key at aistudio.google.com/apikey (used by the default backend and by
   `--backend gemini`).
2. Make it available to your shell (never put it in a project file):

   ```bash
   echo 'export GEMINI_API_KEY=your_key_here' >> ~/.zshrc && source ~/.zshrc
   ```

3. For `--backend groq`, set `GROQ_API_KEY` the same way (key from console.groq.com/keys).
4. Optional: pick another model with `--model`, or `GEMINI_FLASH_MODEL` / `GROQ_MODEL`.

## Usage

Run from inside `LLM_test/`:

```bash
python3 run_demo.py                     # sample_reports.jsonl through Flash-Lite, batch per 15-min step
python3 run_demo.py --dry-run           # show batches and token estimate, call nothing
python3 run_demo.py --mock              # same pipeline with the regex stand-in, no key needed
python3 run_demo.py --interval 60       # one batch per hour instead
python3 run_demo.py --input my.jsonl    # your own reports
python3 run_demo.py --no-cache          # ignore the disk cache for this run
python3 -m unittest discover -s tests   # offline tests (no key, no network)
python3 benchmark.py                    # time, tokens and accuracy for batches of 25 and 100
python3 benchmark.py --sizes 25 100 250 --span 3600

python3 run_demo.py --backend groq              # Groq gpt-oss-120b (needs GROQ_API_KEY)
python3 benchmark.py --backend groq             # Groq batch sizes 1-30
python3 run_demo.py --backend gemini            # same pipeline on Gemini Decision 1
python3 run_demo.py --backend gemini --mock     # Gemini path with its offline stand-in
python3 run_demo.py --backend gemini --dry-run  # requests and token estimate
python3 benchmark.py --backend gemini --sizes 1 10 30
```

### Input format

One JSON object per line:

```json
{"report_id": "r05", "timestamp": "2026-03-16T20:00:00", "source_type": "twitter", "source_id": "twitter_u07", "text": "OMG, MSG is packed, so many people. Hard to get a cab."}
```

`source_type` is one of `twitter`, `news`, `feed`, `trusted` (same as `src/contracts.py`).
`source_id` identifies the account, used to spot copies.

### Output

The console shows, for each step, where each report went and why, followed by the beliefs:

```
=== step 20:30-20:45: 1 reports ===
  r12 [trusted] -> E1  same place          location +3.0, end_time +3.0, magnitude +3.0
  beliefs:
    E1 concert        reports=9
        location   Madison Square Garden    conf 78%   [Madison Square Garden: 78%, Javits Center: 7%, unknown: 15%]
        end_time   22:30                    conf 81%   [2026-03-16 22:30: 81%, 2026-03-16 23:00: 3%, unknown: 16%]
        magnitude  15500                    conf 82%   [15500: 82%, unknown: 18%]
```

The `+` weights are before copy discount and ageing, which are applied when beliefs are
computed. Each `outputs/<run>/step_HHMM.json` holds the checked extractions, the
report-to-event assignments, and each event's full distribution per attribute (with zone id for
the location).

## Files

| File | Role |
|---|---|
| `config.py` | Model, rate limits, batch sizes, all tracker weights and thresholds, venue list |
| `extractor.py` | Prompt, JSON schema, batching, answer checks, per-report fallback |
| `tracker.py` | Report-to-event matching; per-attribute beliefs and confidence |
| `groq_client.py` | OpenAI-compatible client (Groq, Gemini Flash-Lite): pacing, 429 retry, daily stop, usage log |
| `cache.py` | SQLite cache of raw answers, one row per report |
| `gemini_decision_client.py` | Gemini Decisions API client: pacing, retries, daily stop, thread-safe |
| `decision_extractor.py` | Gemini questions and option lists; answers to the tracker's claims |
| `mock_model.py` | Regex stand-ins for Groq and for Gemini Decisions (plumbing tests only) |
| `run_demo.py` | Runs a JSONL of reports step by step |
| `benchmark.py` | Times batches of synthetic tweets and estimates reports per step |
| `sample_reports.jsonl` | 12 reports: an MSG concert, a comedy show, spam, a hedged tweet, and a fake "Javits Center" report copied three times |
| `tests/test_pipeline.py` | 16 offline tests for the tracker, Groq extractor and client |
| `tests/test_decisions.py` | 14 offline tests for the Gemini questions, extractor and client |

`outputs/` and `cache/usage.jsonl` are git-ignored; `cache/extractions.sqlite` is not.

## Tuning

Everything is in `config.py`. The settings most worth experimenting with:

- `SOURCE_RELIABILITY`: how much each source type counts
- `HALF_LIFE_MIN`: how fast old reports fade
- `PRIOR_UNKNOWN_WEIGHT`: how much evidence it takes to become confident
- `COPY_EXTRA_WEIGHT`, `COPY_SIMILARITY`: how hard copies are discounted
- `CONFLICT_CONFIDENCE`: how sure an event must be before a disagreeing report counts as a conflict

Changing the prompt in `extractor.py`? Bump `PROMPT_VERSION` so old cached answers are not reused.

## Known limitations

- The model's confidence is coarse (mostly 1.0), so it mainly separates hedged from plain reports.
- Two tracked events that turn out to be the same are never merged.
- Reports that state no place, time or size ("the comedy show is killing it") are skipped.
- A second event of the same type at a different place, with no time or size given, is merged
  into the first as conflicting evidence until it disagrees on another attribute.
- `VENUES` is copied from `src/contracts.py`; keep the two in sync.
- Not yet connected to the event stream generator or the controller.
- Gemini path: Google documents no retry header for rate limits, so the client backs off
  exponentially; attendance is only as precise as its range (2,800 became 2,500).
