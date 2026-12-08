"""Checkpoint storage stays small: one checkpoint per user, resumable, compactable (DECISIONS D46)."""
import sqlite3

from fitpilot.graph import build_graph, compact_checkpoints, sqlite_checkpointer
from fitpilot.runner import Runner
from fitpilot.sim.persona_user import PersonaUser, load_persona


def counts(path, thread):
    db = sqlite3.connect(str(path))
    return (db.execute("SELECT count(*) FROM checkpoints WHERE thread_id = ?", (thread,)).fetchone()[0],
            db.execute("SELECT count(*) FROM writes WHERE thread_id = ?", (thread,)).fetchone()[0])


def test_state_has_no_delta_channels():
    """Pruning to the latest checkpoint is only safe because no channel stores deltas."""
    graph = build_graph()
    assert not [n for n, ch in graph.channels.items() if "Delta" in type(ch).__name__]


def test_one_checkpoint_per_user_and_resume_after_restart(tmp_path):
    path = tmp_path / "cp.db"
    persona = PersonaUser(load_persona("P02"))
    first = Runner("p02", sqlite_checkpointer(path), save_trace=False)
    pending = first.send(persona.opening)
    pending = first.resume(persona.answer(pending))
    assert counts(path, "p02")[0] == 1                       # only the latest is kept
    second = Runner("p02", sqlite_checkpointer(path), save_trace=False)     # "process restarted" at a gate
    assert second.pending() == pending
    while pending is not None:
        pending = second.resume(persona.answer(pending))
    assert second.values["status"] == "approved"
    assert counts(path, "p02")[0] == 1


def test_compact_shrinks_a_bloated_file(tmp_path):
    path = tmp_path / "cp.db"
    persona = PersonaUser(load_persona("P06"))
    runner = Runner("p06", sqlite_checkpointer(path), save_trace=False)
    assert runner.drive(persona.opening, persona.answer) is None
    version = runner.values["approved_version"]
    # bloat it like the old behaviour did: many stale copies of the checkpoint, then deleted rows
    db = sqlite3.connect(str(path))
    row = db.execute("SELECT * FROM checkpoints WHERE thread_id = 'p06'").fetchone()
    for i in range(300):
        db.execute("INSERT INTO checkpoints VALUES (?,?,?,?,?,?,?)", (row[0], row[1], f"0000-old-{i:04d}", *row[3:]))
    db.execute("CREATE TABLE junk (x BLOB)")
    db.executemany("INSERT INTO junk VALUES (?)", [(b"x" * 100_000,)] * 50)
    db.execute("DROP TABLE junk")
    db.commit()
    db.close()
    before, after = compact_checkpoints(path)
    assert after < before / 3
    assert counts(path, "p06")[0] == 1
    again = Runner("p06", sqlite_checkpointer(path), save_trace=False)
    assert again.values["approved_version"] == version and again.pending() is None
