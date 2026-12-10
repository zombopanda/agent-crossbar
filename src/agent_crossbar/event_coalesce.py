"""Read-time folding of noisy job events for ``job_tail``.

ACP providers stream agent text token by token, so the durable event log holds
hundreds of tiny ``log_delta`` events.  The log stays untouched (it is the
audit trail); ``job_tail`` folds consecutive runs of them into a few readable
events.  The folded event carries the *last* source ``seq`` so a client that
resumes with ``since_seq=last_seq`` never sees the same text twice, and the
first source ``seq`` in ``data.first_seq``.
"""

from __future__ import annotations

from typing import Any

# Upper bound for one folded text event, so a long run still splits into
# chunks that ``max_bytes`` / ``max_events`` can clip on event boundaries.
MAX_COALESCED_TEXT_CHARS = 2000
# Message written by acp_runtime for each streamed agent text chunk.
ACP_TEXT_MESSAGE = "ACP output received"


def coalesce_events(
    events: list[dict[str, Any]], *, max_text_chars: int = MAX_COALESCED_TEXT_CHARS
) -> list[dict[str, Any]]:
    """Fold consecutive ``log_delta`` and ``execution_heartbeat`` events."""
    out: list[dict[str, Any]] = []
    for event in events:
        kind = event.get("type")
        prev = out[-1] if out else None
        if prev is not None and prev.get("type") == kind:
            if kind == "log_delta" and _is_text(event) and _is_text(prev):
                text = str(event["data"]["text"])
                if len(prev["data"]["text"]) + len(text) <= max_text_chars:
                    _fold_text(prev, event, text)
                    continue
            elif kind == "execution_heartbeat":
                _fold_heartbeat(prev, event)
                continue
        if kind == "log_delta" and _is_text(event):
            out.append(_start_text(event))
        elif kind == "execution_heartbeat":
            out.append(_start_heartbeat(event))
        else:
            out.append(event)
    return out


def _is_text(event: dict[str, Any]) -> bool:
    # Only ACP token chunks are safe to concatenate.  Other producers (e.g. the
    # Claude log monitor) emit whole, stripped line batches that must stay apart.
    data = event.get("data")
    return (
        event.get("message") == ACP_TEXT_MESSAGE
        and isinstance(data, dict)
        and isinstance(data.get("text"), str)
    )


def _start_text(event: dict[str, Any]) -> dict[str, Any]:
    folded = dict(event)
    folded["data"] = {**event["data"], "first_seq": event["seq"], "chunks": 1}
    return folded


def _fold_text(prev: dict[str, Any], event: dict[str, Any], text: str) -> None:
    prev["seq"] = event["seq"]
    prev["ts"] = event.get("ts", prev.get("ts"))
    prev["redacted"] = bool(prev.get("redacted")) or bool(event.get("redacted"))
    prev["data"]["text"] += text
    prev["data"]["chunks"] += 1


def _start_heartbeat(event: dict[str, Any]) -> dict[str, Any]:
    folded = dict(event)
    folded["data"] = {**(event.get("data") or {}), "first_seq": event["seq"], "count": 1}
    return folded


def _fold_heartbeat(prev: dict[str, Any], event: dict[str, Any]) -> None:
    first_seq = prev["data"]["first_seq"]
    count = prev["data"]["count"] + 1
    prev["seq"] = event["seq"]
    prev["ts"] = event.get("ts", prev.get("ts"))
    prev["data"] = {**(event.get("data") or {}), "first_seq": first_seq, "count": count}
