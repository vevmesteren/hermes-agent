"""A stuck triage card escalates its skip reason to WARNING after N failures.

2026-12-19: a truncated glm-5.3-flash reply made every decompose tick return
``ok=False "LLM returned malformed JSON"`` logged at DEBUG — invisible in the
gateway journal, which surfaces >=WARNING only, so the board looked parked
for an hour (diagnosis on kanban card t_665840e8). The streak escalation makes
that state observable ~5 minutes after the fault starts, without WARNING
chatter on healthy ticks.
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

from gateway import kanban_watchers_dispatcher as kwd


def _dispatcher():
    settings = kwd._DispatcherSettings(60.0, None, None, 2, 0, True, None, None)
    return kwd._KanbanDispatcher(SimpleNamespace(DEFAULT_BOARD="default"), settings)


class _StubDecomp:
    """``decompose_task`` stub returning a fixed outcome each call."""

    def __init__(self, reason: str, *, ok: bool = False):
        self._reason = reason
        self._ok = ok

    def decompose_task(self, task_id, author=None):
        return SimpleNamespace(
            ok=self._ok, fanout=False, child_ids=None,
            reason=(None if self._ok else self._reason),
        )


def _auto_decompose_warnings(caplog) -> list:
    return [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and "auto-decompose" in r.getMessage()
    ]


def test_stuck_reason_escalates_after_threshold_then_rate_limits(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    d = _dispatcher()
    clock = {"t": 1000.0}
    monkeypatch.setattr(kwd, "time", SimpleNamespace(monotonic=lambda: clock["t"]))

    stub = _StubDecomp("LLM returned malformed JSON")
    # One tick before the threshold: quiet at WARNING.
    for i in range(d.DECOMPOSE_STUCK_AFTER - 1):
        assert d._decompose_one(stub, "default", "t_stuck") == 0
        assert not _auto_decompose_warnings(caplog), f"unexpected WARNING on attempt {i + 1}"

    # Threshold attempt: exactly one WARNING, naming board, task and reason.
    assert d._decompose_one(stub, "default", "t_stuck") == 0
    warns = _auto_decompose_warnings(caplog)
    assert len(warns) == 1
    msg = warns[0].getMessage()
    assert "default" in msg and "t_stuck" in msg
    assert "LLM returned malformed JSON" in msg
    assert str(d.DECOMPOSE_STUCK_AFTER) in msg

    # Within the re-warn window: the streak keeps counting, no new WARNING.
    caplog.clear()
    for _ in range(10):
        assert d._decompose_one(stub, "default", "t_stuck") == 0
        assert not _auto_decompose_warnings(caplog)

    # Past the window: one re-warn, then quiet again.
    caplog.clear()
    clock["t"] += d.DECOMPOSE_STUCK_REWARN_SECONDS + 1
    assert d._decompose_one(stub, "default", "t_stuck") == 0
    assert len(_auto_decompose_warnings(caplog)) == 1
    caplog.clear()
    assert d._decompose_one(stub, "default", "t_stuck") == 0
    assert not _auto_decompose_warnings(caplog)


def test_streak_is_per_task_and_resets_on_success(caplog):
    caplog.set_level(logging.DEBUG)
    d = _dispatcher()
    stuck = _StubDecomp("LLM error: TimeoutError")
    healthy = _StubDecomp("specified", ok=True)

    # Another card's streak never leaks into this one: t_other crossing its
    # own threshold does not arm t_stuck's.
    for _ in range(d.DECOMPOSE_STUCK_AFTER + 3):
        assert d._decompose_one(stuck, "default", "t_other") == 0
    caplog.clear()
    assert d._decompose_one(stuck, "default", "t_stuck") == 0
    assert not _auto_decompose_warnings(caplog)

    # A success clears the streak: the next run of failures starts from zero.
    for _ in range(d.DECOMPOSE_STUCK_AFTER):
        assert d._decompose_one(stuck, "default", "t_stuck") == 0
    assert len(_auto_decompose_warnings(caplog)) == 1
    assert d._decompose_one(healthy, "default", "t_stuck") == 1
    caplog.clear()
    for i in range(d.DECOMPOSE_STUCK_AFTER - 1):
        assert d._decompose_one(stuck, "default", "t_stuck") == 0
        assert not _auto_decompose_warnings(caplog), f"unexpected WARNING on attempt {i + 1}"
    assert d._decompose_one(stuck, "default", "t_stuck") == 0
    assert len(_auto_decompose_warnings(caplog)) == 1


def test_healthy_skip_reasons_never_escalate(caplog):
    caplog.set_level(logging.DEBUG)
    d = _dispatcher()
    healthy_reasons = (
        "auxiliary client unavailable",
        "task is not in triage (status='todo')",
        "unknown task id",
        "task moved out of triage before promotion",
        "task already decomposed or moved out of triage",
    )
    for reason in healthy_reasons:
        caplog.clear()
        stub = _StubDecomp(reason)
        for _ in range(d.DECOMPOSE_STUCK_AFTER * 3):
            assert d._decompose_one(stub, "default", "t_healthy") == 0
        assert not _auto_decompose_warnings(caplog), f"healthy reason escalated: {reason}"

    # A healthy skip also drops any streak the card had accumulated.
    caplog.clear()
    stuck = _StubDecomp("LLM returned malformed JSON")
    for _ in range(d.DECOMPOSE_STUCK_AFTER - 1):
        assert d._decompose_one(stuck, "default", "t_flip") == 0
    assert d._decompose_one(_StubDecomp("auxiliary client unavailable"), "default", "t_flip") == 0
    caplog.clear()
    for _ in range(d.DECOMPOSE_STUCK_AFTER - 1):
        assert d._decompose_one(stuck, "default", "t_flip") == 0
    assert not _auto_decompose_warnings(caplog)


def test_auto_decompose_tick_escalates_a_persistently_stuck_card(monkeypatch, caplog):
    """End-to-end through the tick loop the gateway actually runs."""
    import hermes_cli

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(kwd, "_board_slugs", lambda kb: ["default"])

    def failing(task_id, author=None):
        return SimpleNamespace(
            ok=False, fanout=False, child_ids=None, reason="LLM returned malformed JSON",
        )

    fake = SimpleNamespace(list_triage_ids=lambda: ["t_stuck"], decompose_task=failing)
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_decompose", fake)
    monkeypatch.setattr(hermes_cli, "kanban_decompose", fake, raising=False)

    d = _dispatcher()
    for _ in range(d.DECOMPOSE_STUCK_AFTER - 1):
        assert d.auto_decompose_tick(5) == 0
        assert not _auto_decompose_warnings(caplog)
    assert d.auto_decompose_tick(5) == 0
    warns = _auto_decompose_warnings(caplog)
    assert len(warns) == 1
    assert "t_stuck" in warns[0].getMessage()
    assert "LLM returned malformed JSON" in warns[0].getMessage()


# CI-hygiene marker (t_8b766336 lane): see gateway/kanban_watchers_dispatcher.py
# — runnerless fork workflows disabled; commit claims ride zero-check-run shas.