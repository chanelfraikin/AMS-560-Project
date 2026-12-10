# Event Stream Generator Configuration Guide (`config.txt`)

`config.txt` controls how `EventStreamGenerator` selects events, filters messages, a
nd streams data from your CSV files during a simulation run.
---


---

## Configuration Options Explained

### 1. Data Files
* **`messages_input_path`**: Path to the raw incoming message feed (default: `"messages_input.csv"`).
* **`messages_ground_truth_path`**: Path to the ground-truth file used to track true events, corruptions, and accuracy (default: `"messages_ground_truth.csv"`).

### 2. Time & Event Selection
* **`time_period`**: Sets the `"start"` and `"end"` window for the simulation (e.g., `"2026-09-12 10:00"` to `"2026-09-12 12:00"`).
* **`num_events`**: How many real storyline events to pull into the simulation (e.g., `15`).
* **`event_types`**: The percentage mix of event categories to sample. For example:
  ```json
  "event_types": {
    "concert": 40.0,
    "sports": 25.0,
    "festival": 20.0,
    "conference": 15.0
  }
  ```
  This aims for 40% concerts, 25% sports, 20% festivals, and 15% conferences.
* **`places`**: Filters events by location. Use `"everywhere"` to include all locations, or pass a list of venue names, neighborhoods, or NYC zone IDs (e.g., `["Madison Square Garden", "Midtown", 186]`).

### 3. Stream Behavior
* **`source_types`**: Which message channels to include (`"News"`, `"Social Media"`, `"Event Feeds"`, `"Official Feeds"`).
* **`messages_per_minute` & `output_rate`**: How many messages to emit per minute during real-time streaming (`1.0` = 1 message per minute). Keep both set to the same positive number.
* **`runtime_limit`**: Maximum runtime in seconds (`3600.0` = 1 hour).

### 4. Error & Noise Rates (`error_distribution`)
Every number in `error_distribution` represents a **percentage (`%`)** of the run's sampled data:

* **`value_errors`**: Incorrect details inside otherwise normal event posts.
  * `single_wrong` (`5.0` = 5%): One wrong field (such as the end time).
  * `multiple_wrong` (`3.0` = 3%): Multiple wrong fields (location, end time, and attendance).
  * `stale` (`4.0` = 4%): Outdated schedule information.
  * `contradictory` (`3.0` = 3%): Conflicting crowd size or attendance reports.
* **`field_metadata_errors`**: Structural or missing-field issues.
  * `missing_data` (`3.0` = 3%): Posts missing key details like location, times, or attendance.
  * `wrong_data` (`4.0` = 4%): Swapped or mismatched metadata fields.
* **`adversarial_errors`**: Malicious or distractor posts.
  * `spam` (`2.0` = 2%): Irrelevant spam messages.
  * `prompt_injection` (`1.5` = 1.5%): Messages containing adversarial prompt-injection text.
  * `malicious_bot_bursts` (`1.5` = 1.5%): Coordinated misleading bot posts.

> **How percentages add up:** The generator sums all error percentages (`5 + 3 + 4 + 3 + 3 + 4 + 2 + 1.5 + 1.5 = 27%`) and treats the remaining percentage (`73%`) as clean, accurate messages. If the CSV database does not have enough rows of a specific error type to fill its exact quota, the generator uses what is available and fills the rest from the remaining pool.

### 5. System & Debugging
* **`seed`**: A fixed random seed (`42`) so the generator picks the exact same events and messages on every run. Change this number to test a different random sample.
* **`debug`**: When `true`, attaches ground-truth and error labels to each emitted message and logs the run to `generator_debug.db`. Set to `false` to hide ground-truth labels during blind testing.
* **`llm_usage_scale`**: Controls synthetic LLM text generation (`0.0` uses only existing messages from your CSV database).

---

## Quick Recipes

* **Run with zero errors (clean baseline):**
  ```json
  "error_distribution": {}
  ```
* **Filter to specific Manhattan venues:**
  ```json
  "places": ["Central Park Great Lawn", "Javits Center", "Madison Square Garden"]
  ```
* **Generate a new random scenario:**
  Change `"seed": 42` to another number such as `"seed": 101`.