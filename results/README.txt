results/ - experiment outputs and how to read them
=====================================================================

Every CSV comes from src/experiment_harness.py. One row = one run of one scenario under one
verification policy with one random seed. Files produced after the config feature was added
have a <name>.config.json beside them recording the scenario, every parameter, and which
extractor read the messages; the three earliest files do not.

All runs so far use ONE scenario and ONE seed:
  15,000-person concert at Madison Square Garden, ends 7:30 pm, Tuesday 2026-03-10,
  simulated 6:00-9:00 pm in 15-minute steps, real March 2026 taxi demand replayed underneath.
  Oracle (knows the true event, never verifies) true cost: $80,095 at $0.50 per taxi-minute.
The numbers are therefore a working demonstration, not the final results (see caveats).

---------------------------------------------------------------------
HOW TO READ A ROW
---------------------------------------------------------------------
  scenario, error, policy, seed   error = attribute/size/stream condition that was injected
  true_cost        what the fleet really spent over the evening (repositioning + lost fares), $
  predicted_cost   what the optimizer expected its plans to cost, $
  oracle_cost      true cost of the oracle run with the same seed, $
  regret           true_cost - oracle_cost: the cost of not knowing the truth. THE HEADLINE NUMBER.
  n_verify         verification requests made; verify_location / verify_end_time / verify_magnitude split it
  loc_correct      1 if the final most-likely location was right; loc_err_mi distance if not (miles)
  time_err_min     final end-time error in minutes;  mag_rel_err  final crowd-size error, relative
  demand_mae       mean absolute error of the demand forecast per zone per step (pickups)
  unmet            pickups nobody served over the evening
  n_reports, n_corrupt   messages in the stream and how many were deliberately wrong
  n_fallback       messages not found in the claim cache and read by the regex instead (cache runs only)
  runtime_s        seconds for the run

Policies:  none = never verify;  generic = verify attributes in turn;  confidence = verify the
least certain attribute;  decision_aware = verify the attribute whose error would cost most
(our method). Noise floor: differences under about $150, including small negative regrets, are
not real. The oracle knows the true event but forecasts ordinary demand from the weekday median
like everyone else, so a policy can beat it slightly by chance.

---------------------------------------------------------------------
FILES AND THEIR MEAN REGRET ($) BY POLICY AND STREAM CONDITION
---------------------------------------------------------------------

grid_quick.csv
  cells: location errors, medium size, 4 stream conditions
  budget: 1 verification per step (12 per evening);  repositioning cost $0.50 per taxi-minute
    policy              contradictory     duplicated         single          stale   verifications
    none                        9,991             54             54             20             0.0
    generic                        13             18             27             12            12.0
    confidence                     13             18             27             12            12.0
    decision_aware                 13             28             28             12             7.0

grid_quick_budget2.csv
  cells: location errors, medium size, 4 stream conditions
  budget: 2 verifications per evening;  repositioning cost $0.50 per taxi-minute
    policy              contradictory     duplicated         single          stale   verifications
    none                        9,991             54             54             20             0.0
    generic                        21             35             38             13             2.0
    confidence                     21             35             38             13             2.0
    decision_aware                 17             28             34             12             2.0

grid_time_mag_budget2.csv
  cells: end-time and crowd-size errors, large size, contradictory and stale streams
  budget: 2 verifications per evening;  repositioning cost $0.50 per taxi-minute
    policy              contradictory          stale   verifications
    none                          448          4,943             0.0
    generic                        42          3,335             2.0
    confidence                     42          3,335             2.0
    decision_aware                 36          1,704             2.0

grid_quick_cache.csv
  cells: same cells as grid_quick.csv, run from the claim cache with 2 parallel workers (dry-run extractor)
  budget: 1 verification per step;  repositioning cost $0.50 per taxi-minute;  config: grid_quick_cache.config.json
    policy              contradictory     duplicated         single          stale   verifications
    none                        9,991             54             54             20             0.0
    generic                        13             18             27             12            12.0
    confidence                     13             18             27             12            12.0
    decision_aware                 13             28             28             12             7.0

grid_quick_budget2_cpm0.25.csv
  cells: as grid_quick_budget2.csv
  budget: 2 verifications per evening;  repositioning cost $0.25 per taxi-minute;  config: grid_quick_budget2_cpm0.25.config.json
    policy              contradictory     duplicated         single          stale   verifications
    none                       11,984            268            268            -54             0.0
    generic                       -27             25             27            -61             2.0
    confidence                    -27             25             27            -61             2.0
    decision_aware                -57            -12             -7            -96             2.0

grid_quick_budget2_cpm1.0.csv
  cells: as grid_quick_budget2.csv
  budget: 2 verifications per evening;  repositioning cost $1.00 per taxi-minute;  config: grid_quick_budget2_cpm1.0.config.json
    policy              contradictory     duplicated         single          stale   verifications
    none                        6,262           -143           -143              4             0.0
    generic                         6           -127           -126              4             2.0
    confidence                      6           -127           -126              4             2.0
    decision_aware                  4           -142           -142              2             2.0

grid_time_mag_budget2_cpm0.25.csv
  cells: as grid_time_mag_budget2.csv
  budget: 2 verifications per evening;  repositioning cost $0.25 per taxi-minute;  config: grid_time_mag_budget2_cpm0.25.config.json
    policy              contradictory          stale   verifications
    none                          688          6,690             0.0
    generic                       248          4,938             2.0
    confidence                    248          4,938             2.0
    decision_aware                 26          3,394             2.0

grid_time_mag_budget2_cpm1.0.csv
  cells: as grid_time_mag_budget2.csv
  budget: 2 verifications per evening;  repositioning cost $1.00 per taxi-minute;  config: grid_time_mag_budget2_cpm1.0.config.json
    policy              contradictory          stale   verifications
    none                          872          2,534             0.0
    generic                      -133          2,375             2.0
    confidence                   -133          2,375             2.0
    decision_aware               -127          1,960             2.0

---------------------------------------------------------------------
WHAT THE RESULTS SAY SO FAR
---------------------------------------------------------------------
1. The belief model alone handles most errors. With no verification at all, a single wrong
   message, a wrong message copied by several accounts, or stale early messages cost under
   $60 against the oracle: weighting sources, discounting copies and fading old messages is
   enough. Only a contradictory stream (every other message wrong) hurts: about $10,000 for
   a wrong location, i.e. 12% of the evening's cost.
2. With generous verification (one check per step) every verifying policy fixes the
   contradictory case. Decision-aware reaches the same cost with 7 checks instead of 12,
   because it stops asking once nothing would change the plan.
3. With scarce verification (two checks per evening) the policies separate on timing and
   crowd-size errors in a stale stream: decision-aware roughly halves the loss of the
   round-robin and least-certain baselines (about $1,700 vs $3,300 at $0.50 per minute).
4. The ranking is the same at $0.25, $0.50 and $1.00 per taxi-minute. All gaps shrink as
   moving a taxi gets more expensive, which is the expected direction.
5. grid_quick_cache.csv reproduces grid_quick.csv exactly, which shows that reading messages
   from the claim cache with parallel workers changes nothing. (Its extractor was the dry-run
   regex; the same file produced with Qwen3-8B will differ wherever the model misreads a message.)

---------------------------------------------------------------------
CAVEATS
---------------------------------------------------------------------
- One seed, one synthetic event on one evening. Run 5 seeds and several real evenings before
  quoting any number.
- The event is invented: taxi share (15%) and the pickup timing kernel are guesses until
  data/events.csv exists and the demand model is calibrated on real events.
- Messages are template text read by a regex; the model-read version (Qwen3-8B via
  src/llm_pipeline.py) has not been run yet, so there is no extraction error in these numbers.
- Absolute costs are not realistic: unmet pickups are an artifact of zone-level matching.
  Compare policies; do not quote the dollar totals as real fleet costs.
- Under the current demand model the location only matters in the 45 minutes after the
  event ends, so verifying earlier has no value; a look-ahead sensitivity would change that.

---------------------------------------------------------------------
REPRODUCE
---------------------------------------------------------------------
  python -I src/experiment_harness.py --quick                                   -> grid_quick.csv
  python -I src/experiment_harness.py --quick --budget 2                        -> grid_quick_budget2.csv
  python -I src/experiment_harness.py --attrs end_time magnitude --sizes large --conditions contradictory stale --budget 2
                                                                                -> grid_time_mag_budget2.csv
  add --cost-per-minute 0.25 / 1.0 and --out <name>.csv for the sweep files
  add --workers 4 to run seeds in parallel; --claims-cache <file> to use model-read messages
