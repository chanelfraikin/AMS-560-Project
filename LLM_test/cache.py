"""Per-report disk cache of raw model answers (SQLite, one row per report).

The key covers everything that can change the answer: model, prompt version, the list of
known places, and the report itself (text, source, posted time). Change any of them and
the old answers are simply not found, so stale results are never reused.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def make_key(**parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


class ExtractionCache:
    def __init__(self, path: Optional[Path]):
        """path=None keeps the cache in memory only (useful for tests or --no-cache)."""
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(":memory:" if path is None else str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, model TEXT, "
                        "prompt_version TEXT, report_id TEXT, created TEXT, answer TEXT)")
        self.hits = self.misses = 0

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        row = self.db.execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, key: str, answer: Dict[str, Any], *, model: str, prompt_version: str, report_id: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?, ?, ?)",
                        (key, model, prompt_version, report_id,
                         datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(answer)))
        self.db.commit()

    def __len__(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
