"""Re-decomposition guard (#3360): a worker whose card already decomposed must
not re-create its children when a promoted root run re-executes the decomposer
instructions embedded in the card body."""
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_db_graph import decompose_triage_task


def _board(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    return kbc.connect_closing()


def test_recreated_child_title_is_refused(tmp_path, monkeypatch):
    with _board(tmp_path, monkeypatch) as conn:
        root = kb.create_task(conn, title="root", triage=True)
        child_ids = decompose_triage_task(
            conn, root, root_assignee="default",
            children=[{"title": "W2-S1: deliver the thing", "assignee": "default"},
                      {"title": "W2-S2: other work", "assignee": "default"}])
        assert child_ids and len(child_ids) == 2
        # A re-run of the root (creator_task_id=root) re-creating a delivered
        # child by exact title must refuse, naming the existing card.
        with pytest.raises(ValueError, match="already decomposed a child"):
            kb.create_task(conn, title="W2-S1: deliver the thing",
                           creator_task_id=root, assignee="default")
        # A genuinely new title under the same creator is still allowed.
        fresh = kb.create_task(conn, title="W3-S1: brand new work",
                               creator_task_id=root, assignee="default")
        assert kb.get_task(conn, fresh).title == "W3-S1: brand new work"


def test_creator_without_decomposed_event_is_unaffected(tmp_path, monkeypatch):
    with _board(tmp_path, monkeypatch) as conn:
        # Not a decomposer root: same-title creates behave as before.
        plain = kb.create_task(conn, title="plain", assignee="default")
        dup = kb.create_task(conn, title="plain", creator_task_id=plain,
                             assignee="default")
        assert kb.get_task(conn, dup).title == "plain"


def test_recreated_child_title_guard_is_exact_not_substring(tmp_path, monkeypatch):
    with _board(tmp_path, monkeypatch) as conn:
        root = kb.create_task(conn, title="root", triage=True)
        decompose_triage_task(
            conn, root, root_assignee="default",
            children=[{"title": "W2-S1", "assignee": "default"}])
        # A different title that merely contains the guarded title is fine.
        ok = kb.create_task(conn, title="W2-S1 (rerun)", creator_task_id=root,
                            assignee="default")
        assert kb.get_task(conn, ok).title == "W2-S1 (rerun)"
        # Case/whitespace differences must NOT slip a duplicate through.
        with pytest.raises(ValueError, match="already decomposed a child"):
            kb.create_task(conn, title="  w2-s1  ", creator_task_id=root,
                           assignee="default")
