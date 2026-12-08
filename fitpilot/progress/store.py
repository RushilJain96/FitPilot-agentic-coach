"""Local SQLite store for training and wellness logs (data/fitpilot.db, git-ignored).

Long histories live here, not in the graph state: the state only holds summaries that the
Progress Analyst computes from these tables (DECISIONS D36).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from fitpilot.core.config import DATA_DIR, env

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (user_id TEXT, date TEXT, week INTEGER, session TEXT, status TEXT,
                                     program_version INTEGER, PRIMARY KEY (user_id, date, session));
CREATE TABLE IF NOT EXISTS workout_logs (user_id TEXT, date TEXT, week INTEGER, session TEXT, exercise_id TEXT,
                                         role TEXT, set_no INTEGER, weight_kg REAL, reps INTEGER, rir INTEGER);
CREATE TABLE IF NOT EXISTS wellness_logs (user_id TEXT, date TEXT, sleep_hours REAL, sleep_quality INTEGER,
                                          soreness INTEGER, energy INTEGER, body_weight_kg REAL, notes TEXT,
                                          PRIMARY KEY (user_id, date));
CREATE TABLE IF NOT EXISTS events (user_id TEXT, date TEXT, type TEXT, payload_json TEXT);
"""


class LogStore:
    def __init__(self, path: str | Path | None = None):
        path = Path(path or env("FITPILOT_DB") or DATA_DIR / "fitpilot.db")
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def clear(self, user_id: str) -> None:
        for table in ("sessions", "workout_logs", "wellness_logs", "events"):
            self.db.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
        self.db.commit()

    # ---------------------------------------------------------------- writes
    def log_session(self, user_id: str, date: str, week: int, session: str, status: str, version: int) -> None:
        self.db.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
                        (user_id, date, week, session, status, version))
        self.db.commit()

    def log_sets(self, user_id: str, date: str, week: int, session: str, rows: list[tuple]) -> None:
        """rows: (exercise_id, role, set_no, weight_kg, reps, rir)"""
        self.db.executemany("INSERT INTO workout_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            [(user_id, date, week, session, *r) for r in rows])
        self.db.commit()

    def log_wellness(self, user_id: str, date: str, sleep_hours: float, sleep_quality: int, soreness: int,
                     energy: int, body_weight_kg: float, notes: str = "") -> None:
        self.db.execute("INSERT OR REPLACE INTO wellness_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (user_id, date, sleep_hours, sleep_quality, soreness, energy, body_weight_kg, notes))
        self.db.commit()

    def log_event(self, user_id: str, date: str, type_: str, payload_json: str) -> None:
        self.db.execute("INSERT INTO events VALUES (?, ?, ?, ?)", (user_id, date, type_, payload_json))
        self.db.commit()

    # ---------------------------------------------------------------- reads
    def sessions(self, user_id: str, until: str | None = None) -> list[dict]:
        q = "SELECT * FROM sessions WHERE user_id = ?" + (" AND date <= ?" if until else "") + " ORDER BY date"
        return [dict(r) for r in self.db.execute(q, (user_id, until) if until else (user_id,))]

    def sets(self, user_id: str, until: str | None = None) -> list[dict]:
        q = "SELECT * FROM workout_logs WHERE user_id = ?" + (" AND date <= ?" if until else "") + " ORDER BY date"
        return [dict(r) for r in self.db.execute(q, (user_id, until) if until else (user_id,))]

    def wellness(self, user_id: str, until: str | None = None) -> list[dict]:
        q = "SELECT * FROM wellness_logs WHERE user_id = ?" + (" AND date <= ?" if until else "") + " ORDER BY date"
        return [dict(r) for r in self.db.execute(q, (user_id, until) if until else (user_id,))]


_store: LogStore | None = None


def get_store() -> LogStore:
    global _store
    if _store is None:
        _store = LogStore()
    return _store


def set_store(store: LogStore | None) -> None:
    global _store
    _store = store
