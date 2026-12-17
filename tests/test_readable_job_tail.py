"""job_tail readability: coalesced text, folded heartbeats, ACP activity."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

from acp.schema import (
    AgentPlanUpdate,
    PlanEntry,
    ToolCallProgress,
    ToolCallStart,
)

from agent_crossbar.acp_client import AcpResult, _OneShotClient
from agent_crossbar.acp_runtime import run_acp_job
from agent_crossbar.event_coalesce import coalesce_events
from agent_crossbar.jobs import JobStore
from agent_crossbar.models import Autonomy


def _delta(seq: int, text: str) -> dict:
    return {
        "seq": seq,
        "ts": f"2026-01-01T00:00:{seq % 60:02d}+00:00",
        "level": "info",
        "type": "log_delta",
        "message": "ACP output received",
        "redacted": False,
        "data": {"text": text},
    }


def _beat(seq: int, elapsed: int) -> dict:
    return {
        "seq": seq,
        "ts": "2026-01-01T00:01:00+00:00",
        "level": "info",
        "type": "execution_heartbeat",
        "message": "ACP execution coroutine is still active",
        "redacted": False,
        "data": {"process_alive": True, "elapsed_sec": elapsed},
    }


def test_coalesce_joins_text_and_keeps_last_seq():
    out = coalesce_events([_delta(3, "He"), _delta(4, "llo"), _delta(5, " world")])
    assert len(out) == 1
    assert out[0]["data"]["text"] == "Hello world"
    assert out[0]["seq"] == 5
    assert out[0]["data"]["first_seq"] == 3
    assert out[0]["data"]["chunks"] == 3


def test_coalesce_splits_on_char_cap_and_other_events():
    other = {**_delta(4, ""), "type": "tool_call", "data": {"title": "ls"}}
    out = coalesce_events(
        [_delta(1, "aaa"), _delta(2, "bbb"), other, _delta(5, "c")], max_text_chars=4
    )
    assert [e["seq"] for e in out] == [1, 2, 4, 5]
    assert out[2] is other


def test_coalesce_leaves_non_acp_log_deltas_alone():
    a, b = _delta(1, "line 1"), _delta(2, "line 2")
    a["message"] = b["message"] = "Provider output"
    assert [e["seq"] for e in coalesce_events([a, b])] == [1, 2]


def test_coalesce_folds_heartbeats():
    out = coalesce_events([_beat(1, 30), _beat(2, 60), _beat(3, 90)])
    assert len(out) == 1
    assert out[0]["seq"] == 3
    assert out[0]["data"]["count"] == 3
    assert out[0]["data"]["first_seq"] == 1
    assert out[0]["data"]["elapsed_sec"] == 90


def test_coalesce_does_not_mutate_input():
    src = [_delta(1, "a"), _delta(2, "b")]
    coalesce_events(src)
    assert src[0]["data"] == {"text": "a"}


def test_job_tail_returns_few_events_and_resumes(tmp_path):
    store = JobStore(tmp_path)
    job = store.create_job(profile="codex", operation="dev")
    for i in range(60):
        store.send_event(job.job_id, "info", "log_delta", "ACP output received", {"text": "ab"})
    store.send_event(job.job_id, "info", "execution_heartbeat", "beat", {"elapsed_sec": 30})
    store.send_event(job.job_id, "info", "execution_heartbeat", "beat", {"elapsed_sec": 60})

    tail = store.job_tail(job.job_id, since_seq=0)
    types = [e["type"] for e in tail["events"]]
    assert types == ["log_delta", "execution_heartbeat"]
    delta = next(e for e in tail["events"] if e["type"] == "log_delta")
    assert delta["data"]["text"] == "ab" * 60
    assert tail["last_seq"] == job.events.last_seq

    again = store.job_tail(job.job_id, since_seq=tail["last_seq"])
    assert again["events"] == []


def test_job_tail_truncation_cursor_is_resumable(tmp_path):
    store = JobStore(tmp_path)
    job = store.create_job(profile="codex", operation="dev")
    store.send_event(job.job_id, "info", "log_delta", "ACP output received", {"text": "x" * 1500})
    store.send_event(job.job_id, "info", "tool_call", "m", {"title": "ls"})
    first = store.job_tail(job.job_id, since_seq=0, max_events=1)
    assert first["truncated"] is True
    second = store.job_tail(job.job_id, since_seq=first["last_seq"])
    assert second["events"][0]["seq"] > first["last_seq"]


# ── ACP client activity ──────────────────────────────────────────────


async def _feed(client: _OneShotClient, *updates) -> None:
    for u in updates:
        await client.session_update("s", u)


def test_client_reports_tool_calls_and_plan_compactly():
    seen: list[tuple[str, dict]] = []
    client = _OneShotClient(Autonomy.READ_ONLY, on_activity=lambda t, d: seen.append((t, d)))
    long_title = "run " + "x" * 500 + " token=abc123SECRETVALUE"
    asyncio.run(
        _feed(
            client,
            ToolCallStart(
                session_update="tool_call", tool_call_id="c1", title=long_title, kind="execute"
            ),
            ToolCallProgress(
                session_update="tool_call_update", tool_call_id="c1", status="in_progress"
            ),
            ToolCallProgress(
                session_update="tool_call_update", tool_call_id="c1", status="in_progress"
            ),
            ToolCallProgress(
                session_update="tool_call_update", tool_call_id="c1", status="completed"
            ),
            AgentPlanUpdate(
                session_update="plan",
                entries=[PlanEntry(content="step one", priority="medium", status="pending")],
            ),
        )
    )
    assert [t for t, _ in seen] == ["tool_call", "tool_call", "tool_call", "plan_update"]
    assert seen[0][1]["tool_kind"] == "execute"
    assert len(seen[0][1]["title"]) <= 200
    assert "abc123SECRETVALUE" not in seen[0][1]["title"]
    assert [d["status"] for t, d in seen[1:3]] == ["in_progress", "completed"]
    assert seen[3][1]["entries"] == [{"content": "step one", "status": "pending"}]


def _run_feed(*updates) -> list[dict]:
    seen: list[tuple[str, dict]] = []
    client = _OneShotClient(Autonomy.READ_ONLY, on_activity=lambda t, d: seen.append((t, d)))
    asyncio.run(_feed(client, *updates))
    return [d for t, d in seen if t == "tool_call"]


def test_progress_updates_reuse_start_title():
    # opencode shape: title only on the start update, bare tool name.
    calls = _run_feed(
        ToolCallStart(session_update="tool_call", tool_call_id="c1", title="bash", kind="execute"),
        ToolCallProgress(
            session_update="tool_call_update", tool_call_id="c1", status="in_progress"
        ),
        ToolCallProgress(session_update="tool_call_update", tool_call_id="c1", status="completed"),
    )
    assert [c["title"] for c in calls] == ["bash", "bash", "bash"]
    assert [c["tool_kind"] for c in calls] == ["execute"] * 3


def test_label_derived_from_raw_input_when_title_is_bare():
    calls = _run_feed(
        ToolCallStart(session_update="tool_call", tool_call_id="c1", title="read", kind="read"),
        ToolCallProgress(
            session_update="tool_call_update",
            tool_call_id="c1",
            status="in_progress",
            raw_input={"filePath": "/repo/src/a.py", "content": "FILE BODY"},
        ),
        ToolCallProgress(session_update="tool_call_update", tool_call_id="c1", status="completed"),
    )
    assert calls[1]["title"] == "read /repo/src/a.py"
    assert calls[2]["title"] == "read /repo/src/a.py"
    assert "FILE BODY" not in str(calls)


def test_label_from_command_pattern_and_locations_redacted_and_bounded():
    calls = _run_feed(
        ToolCallProgress(
            session_update="tool_call_update",
            tool_call_id="a",
            status="in_progress",
            kind="execute",
            raw_input={"command": "curl -H token=abc123SECRETVALUE " + "x" * 400},
        ),
        ToolCallProgress(
            session_update="tool_call_update",
            tool_call_id="b",
            status="in_progress",
            kind="search",
            raw_input={"pattern": "**/*.py"},
        ),
        ToolCallProgress(
            session_update="tool_call_update",
            tool_call_id="c",
            status="in_progress",
            kind="edit",
            locations=[{"path": "/repo/b.py"}],
        ),
    )
    assert calls[0]["title"].startswith("execute curl")
    assert len(calls[0]["title"]) <= 200
    assert "abc123SECRETVALUE" not in calls[0]["title"]
    assert calls[1]["title"] == "search **/*.py"
    assert calls[2]["title"] == "edit /repo/b.py"


def test_descriptive_title_is_kept_and_unknown_call_gets_kind_fallback():
    calls = _run_feed(
        ToolCallStart(
            session_update="tool_call", tool_call_id="c1", title="Run unit tests", kind="execute"
        ),
        ToolCallProgress(
            session_update="tool_call_update",
            tool_call_id="c1",
            status="in_progress",
            raw_input={"command": "pytest"},
        ),
        ToolCallProgress(session_update="tool_call_update", tool_call_id="z", status="completed"),
    )
    assert calls[1]["title"] == "Run unit tests"
    assert "title" not in calls[2]


# ── runtime: plain-text output tail for ACP jobs ─────────────────────


def test_acp_job_exposes_output_tail_and_activity(tmp_path):
    store = JobStore(tmp_path)
    job = store.create_job(profile="opencode", operation="dev")

    async def fake_prompt(*args, **kwargs):
        for chunk in ("Hel", "lo ", "wor", "ld"):
            kwargs["on_text_delta"](chunk)
        kwargs["on_activity"]("tool_call", {"title": "ls", "status": "completed"})
        tail = store.job_tail(job.job_id, since_seq=0)
        assert tail["output_tail"]["text"] == "Hello world"
        assert tail["output_next_bytes"] == 11
        inc = store.job_tail(job.job_id, since_seq=0, output_since_bytes=6)
        assert inc["output_tail"]["text"] == "world"
        assert any(e["type"] == "tool_call" for e in tail["events"])
        return AcpResult(output="Hello world", stop_reason="end_turn", session_id="s")

    with patch("agent_crossbar.acp_runtime.run_acp_prompt", new=AsyncMock(side_effect=fake_prompt)):
        asyncio.run(
            run_acp_job(
                store,
                job.job_id,
                provider="opencode",
                prompt="p",
                cwd=str(tmp_path),
                task="dev",
                model="m",
                effort=None,
                autonomy=Autonomy.EDIT_LOCAL,
                max_runtime_sec=12,
            )
        )


def test_snapshot_cursor_excludes_concurrent_append(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    job = store.create_job("opencode", "review", transport="print")
    path = job.path / "stdout.log"
    path.write_bytes(b"abc")
    read = store._read_output_tail

    def append_after_snapshot(path, limit):
        snapshot = read(path, limit)
        with path.open("ab") as stream:
            stream.write(b"d")
        return snapshot

    monkeypatch.setattr(store, "_read_output_tail", append_after_snapshot)
    first = store.job_tail(job.job_id, max_bytes=2)
    assert first["output_tail"]["text"] == "bc"
    assert first["output_next_bytes"] == 3
    second = store.job_tail(job.job_id, output_since_bytes=first["output_next_bytes"])
    assert second["output_tail"]["text"] == "d"


def test_tail_retries_incomplete_utf8(tmp_path):
    store = JobStore(tmp_path)
    job = store.create_job("opencode", "review", transport="print")
    path = job.path / "stdout.log"
    for symbol in ("Я", "€", "🐼"):
        encoded = symbol.encode()
        for split in range(1, len(encoded)):
            path.write_bytes(b"A" + encoded[:split])
            snapshot = store.job_tail(job.job_id, max_bytes=1)
            assert snapshot["output_next_bytes"] == 1
            assert snapshot["output_tail"] is None
            for offset in (None, 0, 1):
                result = store.job_tail(job.job_id, output_since_bytes=offset)
                assert result["output_next_bytes"] == 1
                if offset == 1:
                    assert result["output_tail"] is None
                else:
                    assert result["output_tail"]["text"] == "A"
            with path.open("ab") as stream:
                stream.write(encoded[split:])
            result = store.job_tail(job.job_id, output_since_bytes=1, max_bytes=1)
            assert result["output_tail"]["text"] == symbol
            assert result["output_next_bytes"] == 1 + len(encoded)
