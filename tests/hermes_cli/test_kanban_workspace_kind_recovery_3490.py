"""Regression tests for #3490: dispatcher orphan-claims content cards on an
invalid ``workspace_kind`` and its own failure-recovery writes are then aborted
by a board's content stage-order trigger — orphaning the card (``running``,
dead claim, no failure recorded) and killing every subsequent dispatcher tick
on the board (incidents 2026-12-18 and 2026-12-27 on the vevcast board).

Fixes under test:
- C1: invalid ``workspace_kind`` cards are blocked BEFORE claim+spawn, with the
  reason stamped; valid cards on the same board keep dispatching.
- C2: every dispatcher recovery write (spawn-failure release, crash reclaim,
  stale claim, max-runtime, orphan reconcile) falls back to ``blocked`` when a
  stage-order trigger refuses the running→ready transition, instead of
  raising out of the tick.
- C3: the tick survives per-card exceptions.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


# The vevcast board's content stage-order trigger (2026-12-27 backup DDL):
# forward-only for operator/worker transitions; does NOT admit the
# dispatcher's running→ready recovery, but DOES admit running→blocked.
TRIGGER_DDL = """
CREATE TRIGGER trg_content_stage_order
BEFORE UPDATE OF status ON tasks
FOR EACH ROW
WHEN NEW.card_type = 'content' AND OLD.status IS NOT NEW.status
BEGIN
    SELECT CASE WHEN NOT ((OLD.status = 'blocked' AND NEW.status = 'cancelled') OR (OLD.status = 'blocked' AND NEW.status = 'ready') OR (OLD.status = 'blocked' AND NEW.status = 'review') OR (OLD.status = 'blocked' AND NEW.status = 'scheduled') OR (OLD.status = 'blocked' AND NEW.status = 'todo') OR (OLD.status = 'done' AND NEW.status = 'archived') OR (OLD.status = 'done' AND NEW.status = 'cancelled') OR (OLD.status = 'ready' AND NEW.status = 'blocked') OR (OLD.status = 'ready' AND NEW.status = 'cancelled') OR (OLD.status = 'ready' AND NEW.status = 'running') OR (OLD.status = 'review' AND NEW.status = 'blocked') OR (OLD.status = 'review' AND NEW.status = 'cancelled') OR (OLD.status = 'review' AND NEW.status = 'scheduled') OR (OLD.status = 'review' AND NEW.status = 'todo') OR (OLD.status = 'running' AND NEW.status = 'blocked') OR (OLD.status = 'running' AND NEW.status = 'cancelled') OR (OLD.status = 'running' AND NEW.status = 'done') OR (OLD.status = 'scheduled' AND NEW.status = 'blocked') OR (OLD.status = 'scheduled' AND NEW.status = 'cancelled') OR (OLD.status = 'scheduled' AND NEW.status = 'ready') OR (OLD.status = 'todo' AND NEW.status = 'blocked') OR (OLD.status = 'todo' AND NEW.status = 'cancelled') OR (OLD.status = 'todo' AND NEW.status = 'review') OR (OLD.status = 'triage' AND NEW.status = 'blocked') OR (OLD.status = 'triage' AND NEW.status = 'cancelled') OR (OLD.status = 'triage' AND NEW.status = 'todo'))
        THEN RAISE(ABORT, 'content card: illegal stage transition')
    END;
END
"""


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def content_board(conn):
    """The default board + the vevcast-style content stage-order trigger."""
    conn.execute("ALTER TABLE tasks ADD COLUMN card_type TEXT")
    conn.execute(TRIGGER_DDL)
    conn.commit()
    return conn


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


def _content_task(conn, title, *, workspace_kind="scratch", assignee="worker"):
    tid = kb.create_task(conn, title=title, assignee=assignee, workspace_kind=workspace_kind)
    conn.execute("UPDATE tasks SET card_type = 'content' WHERE id = ?", (tid,))
    conn.commit()
    return tid


def test_invalid_workspace_kind_blocked_before_claim(content_board):
    """C1: an invalid workspace_kind card is blocked pre-claim with the reason
    stamped; a healthy sibling card still spawns in the same tick."""
    from hermes_cli.profiles import create_profile

    create_profile("worker", no_alias=True, no_skills=True, seed_model=False)
    poisoned = _content_task(content_board, "poisoned")
    content_board.execute("UPDATE tasks SET workspace_kind = 'default' WHERE id = ?", (poisoned,))
    content_board.commit()
    healthy = _content_task(content_board, "healthy")

    spawned = []

    def spawn_fn(task, workspace, board=None):
        spawned.append(task.id)

    result = kbd.dispatch_once(content_board, spawn_fn=spawn_fn, failure_limit=5)

    assert spawned == [healthy], "only the valid card may reach spawn"
    row = content_board.execute(
        "SELECT status, claim_lock, last_failure_error FROM tasks WHERE id = ?", (poisoned,)
    ).fetchone()
    assert row["status"] == "blocked"
    assert row["claim_lock"] is None
    assert "unknown workspace_kind" in (row["last_failure_error"] or "")
    event = content_board.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'invalid_workspace_kind'",
        (poisoned,),
    ).fetchone()
    assert event is not None
    assert poisoned in result.auto_blocked


def test_spawn_failure_recovery_write_survives_trigger(content_board):
    """C2 (2026-12-27 path): the spawn-failure recovery (running→ready,
    release_claim=True) is refused by the trigger; the fallback to 'blocked'
    releases the claim, records the failure and does NOT raise."""
    from hermes_cli.profiles import create_profile

    create_profile("worker", no_alias=True, no_skills=True, seed_model=False)
    tid = _content_task(content_board, "spawn-fail")
    claimed = kb.claim_task(content_board, tid, claimer=f"{kb._claimer_id().split(':', 1)[0]}:A")

    assert claimed is not None
    # The exact recovery the dispatcher performs after resolve_workspace raises.
    kbd._record_task_failure(
        content_board, tid, "workspace: unknown workspace_kind: default",
        outcome="spawn_failed", failure_limit=5, release_claim=True, end_run=True,
    )
    row = content_board.execute(
        "SELECT status, claim_lock, worker_pid, consecutive_failures, last_failure_error "
        "FROM tasks WHERE id = ?", (tid,),
    ).fetchone()
    assert row["status"] == "blocked"
    assert row["claim_lock"] is None
    assert row["worker_pid"] is None
    assert row["consecutive_failures"] >= 1
    assert "unknown workspace_kind" in (row["last_failure_error"] or "")
    fallback = content_board.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'recovery_trigger_fallback'",
        (tid,),
    ).fetchone()
    assert fallback is not None


def test_crash_reclaim_survives_trigger(content_board):
    """C2 (2026-12-18 path): the crash-sweep reclaim of a content card is
    refused by the trigger; the fallback un-orphans the card as 'blocked' and
    the sweep returns normally instead of aborting every later tick."""
    from hermes_cli.profiles import create_profile

    create_profile("worker", no_alias=True, no_skills=True, seed_model=False)
    tid = _content_task(content_board, "crash")
    host = kb._claimer_id().split(":", 1)[0]
    kb.claim_task(content_board, tid, claimer=f"{host}:A")
    dead = subprocess.Popen(["true"])
    dead.wait()
    kbd._set_worker_pid(content_board, tid, dead.pid)
    content_board.execute("UPDATE tasks SET started_at = started_at - 9999 WHERE id = ?", (tid,))
    content_board.execute("UPDATE task_runs SET started_at = started_at - 9999 WHERE task_id = ?", (tid,))
    content_board.commit()
    kbd._record_worker_exit(dead.pid, 1 << 8)  # nonzero exit → crash

    crashed = kbd.detect_crashed_workers(content_board)
    assert tid in crashed
    row = content_board.execute(
        "SELECT status, claim_lock, worker_pid FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert row["status"] == "blocked", "trigger-refused reclaim must fall back to blocked, not orphan"
    assert row["claim_lock"] is None
    assert row["worker_pid"] is None


def test_valid_content_cards_dispatch_normally(content_board):
    """Cards of a valid workspace_kind are accepted end-to-end: claim,
    workspace resolve, spawn."""
    from hermes_cli.profiles import create_profile

    create_profile("worker", no_alias=True, no_skills=True, seed_model=False)
    tid = _content_task(content_board, "valid", workspace_kind="scratch")

    spawned = []

    def spawn_fn(task, workspace, board=None):
        spawned.append(task.id)

    kbd.dispatch_once(content_board, spawn_fn=spawn_fn, failure_limit=5)
    assert spawned == [tid]
    row = content_board.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert row["status"] == "running"
