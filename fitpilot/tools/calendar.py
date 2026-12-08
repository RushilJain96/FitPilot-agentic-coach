"""Mock calendar (SQLite), free-slot finder and .ics writer (DECISIONS D42-D44).

The calendar is a tool with side effects, so FitPilot only writes to it after the user approved
the exact changes (task ``approve_calendar``). The mock stands in for Google Calendar: same
operations (free_slots / create / move / delete), no account or key needed, and evaluation never
touches a real calendar. Every operation returns ``{"ok": bool, "error": str | None, ...}`` and
never raises. ``FAULT_INJECT=calendar`` makes every call fail (outage), ``calendar_write`` only the
writes, and ``calendar:N`` / ``calendar_write:N`` only the first N calls (transient faults).
"""
from __future__ import annotations

import math
import os
import sqlite3
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fitpilot.core.config import DATA_DIR, fault_injected, settings
from fitpilot.core.state import WEEKDAYS, CalendarChange, CalendarProposal, TrainingBlock

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, user_id TEXT, title TEXT, start TEXT, end TEXT,
                                   kind TEXT, week INTEGER, session TEXT, program_version INTEGER,
                                   description TEXT DEFAULT '');
"""


def cfg() -> dict:
    return settings()["calendar"]


class MockCalendar:
    def __init__(self, path: str | Path | None = None):
        path = path or os.getenv("FITPILOT_CALENDAR_DB") or DATA_DIR / "calendar.db"
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def clear(self, user_id: str) -> None:
        self.db.execute("DELETE FROM events WHERE user_id = ?", (user_id,))
        self.db.commit()

    def add(self, user_id: str, title: str, start: str, end: str, kind: str = "busy", week: int | None = None,
            session: str | None = None, version: int | None = None, description: str = "") -> str:
        eid = uuid.uuid4().hex[:12]
        self.db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (eid, user_id, title, start, end, kind, week, session, version, description))
        self.db.commit()
        return eid

    def update(self, user_id: str, event_id: str, start: str, end: str, version: int | None) -> bool:
        cur = self.db.execute("UPDATE events SET start = ?, end = ?, program_version = ? WHERE id = ? AND user_id = ?",
                              (start, end, version, event_id, user_id))
        self.db.commit()
        return cur.rowcount == 1

    def remove(self, user_id: str, event_id: str) -> bool:
        cur = self.db.execute("DELETE FROM events WHERE id = ? AND user_id = ?", (event_id, user_id))
        self.db.commit()
        return cur.rowcount == 1

    def events(self, user_id: str, kind: str | None = None, start_from: str | None = None,
               until: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM events WHERE user_id = ?", [user_id]
        if kind:
            q, args = q + " AND kind = ?", args + [kind]
        if start_from:
            q, args = q + " AND end > ?", args + [start_from]
        if until:
            q, args = q + " AND start < ?", args + [until]
        return [dict(r) for r in self.db.execute(q + " ORDER BY start", args)]


_calendar: MockCalendar | None = None


def get_calendar() -> MockCalendar:
    global _calendar
    if _calendar is None:
        _calendar = MockCalendar()
    return _calendar


def set_calendar(cal: MockCalendar | None) -> None:
    global _calendar
    _calendar = cal


# ---------------------------------------------------------------- the tool (fault-injectable, never raises)
def calendar_tool(op: str, user_id: str, **kw) -> dict:
    """op: free_slots | create | move | delete. Writes are only called after approve_calendar."""
    if fault_injected("calendar"):
        return {"ok": False, "error": "calendar service unavailable (injected fault)"}
    if op != "free_slots" and fault_injected("calendar_write"):
        return {"ok": False, "error": "calendar write rejected: HTTP 503 (injected fault)"}
    cal = get_calendar()
    try:
        if op == "free_slots":
            day = date.fromisoformat(kw["day"])
            busy = busy_intervals(cal.events(user_id, start_from=f"{day}T00:00", until=f"{day}T23:59"))
            return {"ok": True, "error": None, "slots": free_slots(busy, day, kw.get("minutes", 60))}
        if op == "create":
            eid = cal.add(user_id, kw["title"], kw["start"], kw["end"], "session", kw.get("week"),
                          kw.get("session"), kw.get("version"), kw.get("description", ""))
            return {"ok": True, "error": None, "event_id": eid}
        if op == "move":
            ok = cal.update(user_id, kw["event_id"], kw["start"], kw["end"], kw.get("version"))
            return {"ok": ok, "error": None if ok else f"no event {kw['event_id']}"}
        if op == "delete":
            ok = cal.remove(user_id, kw["event_id"])
            return {"ok": ok, "error": None if ok else f"no event {kw['event_id']}"}
        return {"ok": False, "error": f"unknown op {op}"}
    except Exception as exc:                     # tools never raise
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------- busy time and free slots
def _t(s: str) -> tuple[int, int]:
    h, m = s.split(":")
    return int(h), int(m)


def seed_busy(cal: MockCalendar, user_id: str, specs: list[dict] | None, first_day: date, days: int) -> int:
    """Write a user's recurring busy blocks ({days: [...], start, end, title}) and one-offs ({date, ...})."""
    specs = cfg()["default_busy"] if specs is None else specs
    n = 0
    for i in range(days):
        d = first_day + timedelta(days=i)
        code = WEEKDAYS[d.weekday()]
        for sp in specs:
            if sp.get("date") == d.isoformat() or code in sp.get("days", []):
                cal.add(user_id, sp.get("title", "Busy"), f"{d}T{sp['start']}", f"{d}T{sp['end']}")
                n += 1
    return n


def busy_intervals(events: list[dict]) -> list[tuple[datetime, datetime, str]]:
    return [(datetime.fromisoformat(e["start"]), datetime.fromisoformat(e["end"]), e["title"]) for e in events]


def _fits(start: datetime, end: datetime, busy) -> list[str]:
    return [title for b0, b1, title in busy if start < b1 and b0 < end]


def free_slots(busy, day: date, minutes: int) -> list[str]:
    """All start times on `day` (in the configured window) where `minutes` fit."""
    c = cfg()
    t = datetime.combine(day, datetime.min.time()).replace(hour=_t(c["earliest"])[0], minute=_t(c["earliest"])[1])
    last = t.replace(hour=_t(c["latest"])[0], minute=_t(c["latest"])[1])
    out = []
    while t + timedelta(minutes=minutes) <= last:
        if not _fits(t, t + timedelta(minutes=minutes), busy):
            out.append(t.strftime("%H:%M"))
        t += timedelta(minutes=c["step_minutes"])
    return out


def best_slot(busy, day: date, minutes: int, preferred: str) -> tuple[datetime, datetime, str] | None:
    """The free start closest to the preferred time (later first on ties); None if the day is full."""
    slots = free_slots(busy, day, minutes)
    if not slots:
        return None
    ph, pm = _t(preferred)
    pref = ph * 60 + pm

    def distance(s: str) -> tuple[int, int]:
        h, m = _t(s)
        return abs(h * 60 + m - pref), -(h * 60 + m)

    chosen = min(slots, key=distance)
    start = datetime.combine(day, datetime.min.time()).replace(hour=_t(chosen)[0], minute=_t(chosen)[1])
    end = start + timedelta(minutes=minutes)
    note = ""
    if chosen != preferred:
        pstart = start.replace(hour=ph, minute=pm)
        clash = _fits(pstart, pstart + timedelta(minutes=minutes), busy)
        note = f"at {chosen} instead of {preferred}" + (f" (busy: {', '.join(sorted(set(clash)))})" if clash else "")
    return start, end, note


# ---------------------------------------------------------------- scheduler logic (code, no LLM)
def session_minutes(est: float | None) -> int:
    return int(math.ceil(((est or 45) + cfg()["buffer_minutes"]) / 5) * 5)


def title_for(session: str, week: int) -> str:
    return f"FitPilot: {session} (week {week})"


def desired_schedule(block: TrainingBlock, plan_start: str, today: date, busy, preferred: str) -> tuple[list[dict], list[str]]:
    """Where each coming session should be: [{week, session, title, start, end, note}], plus unscheduled ones."""
    start0 = date.fromisoformat(plan_start)
    taken = list(busy)
    out, unscheduled = [], []
    for w in block.weeks:
        if w.week < block.current_week:
            continue
        for s in sorted(w.sessions, key=lambda x: WEEKDAYS.index(x.day)):
            d = start0 + timedelta(days=7 * (w.week - 1) + WEEKDAYS.index(s.day))
            if d < today or (w.week == block.current_week and WEEKDAYS.index(s.day) <= block.days_done):
                continue                                   # history: already done or missed
            slot = best_slot(taken, d, session_minutes(s.est_minutes), preferred)
            if slot is None:
                unscheduled.append(f"week {w.week} {s.name} ({d.isoformat()}): no free time that day")
                continue
            st, en, note = slot
            taken.append((st, en, title_for(s.name, w.week)))     # sessions never overlap each other
            out.append({"week": w.week, "session": s.name, "title": title_for(s.name, w.week),
                        "start": st.isoformat(timespec="minutes"), "end": en.isoformat(timespec="minutes"),
                        "note": note})
    return out, unscheduled


def propose(user_id: str, block: TrainingBlock, plan_start: str, today: date, preferred: str | None = None,
            cal: MockCalendar | None = None) -> CalendarProposal:
    """Compare where sessions should be with what the calendar has; return create / move / delete changes."""
    cal = cal or get_calendar()
    preferred = preferred or cfg()["preferred_time"]
    since = f"{today.isoformat()}T00:00"
    busy = busy_intervals(cal.events(user_id, kind="busy", start_from=since))
    wanted, unscheduled = desired_schedule(block, plan_start, today, busy, preferred)
    existing = {(e["week"], e["session"]): e for e in cal.events(user_id, kind="session", start_from=since)}
    changes: list[CalendarChange] = []
    for item in wanted:
        old = existing.pop((item["week"], item["session"]), None)
        if old is None:
            changes.append(CalendarChange(action="create", **item))
        elif (old["start"], old["end"]) != (item["start"], item["end"]):
            changes.append(CalendarChange(action="move", event_id=old["id"], old_start=old["start"],
                                          old_end=old["end"], **item))
    for (week, session), old in existing.items():
        if old["start"][:10] <= today.isoformat():      # today's or past events are history: left alone
            continue
        changes.append(CalendarChange(action="delete", title=old["title"], week=week, session=session,
                                      event_id=old["id"], old_start=old["start"],
                                      note="no longer in the plan"))
    return CalendarProposal(program_version=block.version, changes=changes, unscheduled=unscheduled,
                            preferred_time=preferred)


def describe(change: CalendarChange) -> str:
    when = lambda iso: datetime.fromisoformat(iso).strftime("%a %d %b %H:%M")  # noqa: E731
    if change.action == "create":
        text = f"add {change.session} (week {change.week}) {when(change.start)}-{change.end[-5:]}"
    elif change.action == "move" and change.old_start == change.start:
        text = (f"change length of {change.session} (week {change.week}) {when(change.start)}: ends "
                f"{(change.old_end or '?')[-5:]} -> {change.end[-5:]}")
    elif change.action == "move":
        text = f"move {change.session} (week {change.week}) {when(change.old_start)} -> {when(change.start)}"
    else:
        text = f"remove {change.session} (week {change.week}) {when(change.old_start)}"
    return text + (f" [{change.note}]" if change.note else "")


# ---------------------------------------------------------------- .ics (RFC 5545, written by hand)
def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line: str) -> list[str]:
    """Lines longer than 75 octets continue on the next line after a space."""
    out, raw = [], line.encode("utf-8")
    while len(raw) > 75:
        cut = 75 if not out else 74
        while (raw[cut] & 0xC0) == 0x80:          # never split a UTF-8 character
            cut -= 1
        out.append(raw[:cut].decode("utf-8"))
        raw = raw[cut:]
    out.append(raw.decode("utf-8"))
    return [out[0]] + [" " + x for x in out[1:]]


def _ics_time(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%Y%m%dT%H%M%S")


def to_ics(events: list[dict], name: str = "FitPilot") -> str:
    """events: {title, start, end, description?, id?}. Times are floating local time (no time zone)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//FitPilot//THA-3//EN", "CALSCALE:GREGORIAN",
             f"X-WR-CALNAME:{_escape(name)}"]
    for e in events:
        uid = e.get("id") or uuid.uuid5(uuid.NAMESPACE_URL, f"{e['title']}|{e['start']}").hex
        lines += ["BEGIN:VEVENT", f"UID:{uid}@fitpilot", f"DTSTAMP:{stamp}", f"DTSTART:{_ics_time(e['start'])}",
                  f"DTEND:{_ics_time(e['end'])}", f"SUMMARY:{_escape(e['title'])}"]
        if e.get("description"):
            lines.append(f"DESCRIPTION:{_escape(e['description'])}")
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(x for line in lines for x in _fold(line)) + "\r\n"


def parse_ics(text: str) -> list[dict]:
    """Minimal reader for our own files (tests): unfolds lines and returns the VEVENT properties."""
    lines: list[str] = []
    for raw in text.splitlines():
        if raw.startswith(" ") and lines:
            lines[-1] += raw[1:]
        elif raw:
            lines.append(raw)
    out, cur = [], None
    for line in lines:
        if line == "BEGIN:VEVENT":
            cur = {}
        elif line == "END:VEVENT":
            out.append(cur)
            cur = None
        elif cur is not None:
            key, _, value = line.partition(":")
            cur[key.split(";")[0]] = value.replace("\\n", "\n").replace("\\,", ",").replace("\\;", ";") \
                .replace("\\\\", "\\")
    return out
