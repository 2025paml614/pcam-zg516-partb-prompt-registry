"""Reference implementation of SOP-7 (SLA rules) used to build the sla_validator ground truth.

Each golden case stores hand-labelled structured events (the hidden labels). This module:
  1. renders them into the free-text work-notes journal the model sees (as the ITSM tool exports it);
  2. computes the correct SLA audit from the labels, which is the expected output.

The LLM never sees the labels, only the rendered journal, where customer updates and internal
notes are both free text and have to be told apart by meaning.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from schemas.common import (
    GROUP_DISPLAY,
    MAX_REASSIGNMENTS,
    SLA_TARGETS,
    SOC_ASSIGNMENT_LIMIT_MIN,
    Category,
    Priority,
    ResolverGroup,
)

STATE_DISPLAY = {
    "new": "New",
    "in_progress": "In Progress",
    "pending_customer": "Pending Customer",
    "resolved": "Resolved",
}
EVENT_TYPES = {"created", "assign", "reassign", "state", "note", "customer_update"}


def render_journal(created_at: datetime, channel: str, reporter_id: str, events: list[dict]) -> list[dict[str, Any]]:
    """Render labelled events into journal entries {ts, author, text}."""
    entries: list[dict[str, Any]] = []
    state = "new"
    group: ResolverGroup | None = None
    last_t = -1
    for ev in events:
        etype = ev["type"]
        if etype not in EVENT_TYPES:
            raise ValueError(f"unknown event type {etype}")
        t = int(ev["t"])
        if t < last_t:
            raise ValueError(f"events out of order at t={t}")
        last_t = t
        ts = (created_at + timedelta(minutes=t)).isoformat()
        if etype == "created":
            entries.append({"ts": ts, "author": "System", "text": f"Incident created via {channel} by {reporter_id}. State: New."})
        elif etype == "assign":
            group = ResolverGroup(ev["group"])
            entries.append({"ts": ts, "author": "System", "text": f"Assignment group set to {GROUP_DISPLAY[group]}."})
        elif etype == "reassign":
            new = ResolverGroup(ev["group"])
            if group is None:
                raise ValueError("reassign before first assignment")
            entries.append(
                {
                    "ts": ts,
                    "author": "System",
                    "text": f"Assignment group changed from {GROUP_DISPLAY[group]} to {GROUP_DISPLAY[new]}.",
                }
            )
            group = new
        elif etype == "state":
            new_state = ev["to"]
            by = f" (by {ev['by']})" if ev.get("by") else ""
            entries.append(
                {
                    "ts": ts,
                    "author": "System",
                    "text": f"State changed from {STATE_DISPLAY[state]} to {STATE_DISPLAY[new_state]}{by}.",
                }
            )
            state = new_state
        else:  # note / customer_update: free text written by an agent
            entries.append({"ts": ts, "author": ev["by"], "text": ev["text"]})
    return entries


def compute_sla(events: list[dict], priority: Priority, category: Category, created_at: datetime) -> dict[str, Any]:
    """Compute the SOP-7 audit from labelled events. Returns an SLAOutput-shaped dict."""
    priority = Priority(priority)
    category = Category(category)
    target = SLA_TARGETS[priority]

    def hhmm(t: int) -> str:
        return (created_at + timedelta(minutes=t)).strftime("%d %b %H:%M")

    response_t = next(int(e["t"]) for e in events if e["type"] == "state" and e["to"] == "in_progress")
    resolved_t = next((int(e["t"]) for e in events if e["type"] == "state" and e["to"] == "resolved"), None)

    # paused time = intervals spent in Pending Customer (before resolution)
    paused = 0
    pause_start = None
    for e in events:
        if e["type"] != "state":
            continue
        if e["to"] == "pending_customer":
            pause_start = int(e["t"])
        elif pause_start is not None:
            paused += int(e["t"]) - pause_start
            pause_start = None
    resolution = None if resolved_t is None else resolved_t - paused

    reassignments = sum(1 for e in events if e["type"] == "reassign")
    soc_t = next(
        (int(e["t"]) for e in events if e["type"] in ("assign", "reassign") and e["group"] == ResolverGroup.SOC.value),
        None,
    )

    max_gap = None
    if priority in (Priority.P1, Priority.P2) and resolved_t is not None:
        points = [response_t] + [
            int(e["t"]) for e in events if e["type"] == "customer_update" and response_t <= int(e["t"]) <= resolved_t
        ]
        points = sorted(set(points + [resolved_t]))
        max_gap = max(b - a for a, b in zip(points, points[1:])) if len(points) > 1 else 0

    checks = []
    # SLA-01 response
    ok = response_t <= target["response"]
    checks.append(
        {
            "rule_id": "SLA-01",
            "status": "pass" if ok else "fail",
            "evidence": f"In Progress at {hhmm(response_t)}, {response_t} min after creation; {priority.value} response target {target['response']} min.",
        }
    )
    # SLA-02 resolution
    if resolution is None:
        checks.append({"rule_id": "SLA-02", "status": "not_applicable", "evidence": "Ticket is not resolved yet."})
    else:
        ok = resolution <= target["resolution"]
        pause_txt = f" minus {paused} min paused" if paused else ""
        checks.append(
            {
                "rule_id": "SLA-02",
                "status": "pass" if ok else "fail",
                "evidence": f"Resolved at {hhmm(resolved_t)}: {resolved_t} min{pause_txt} = {resolution} min; target {target['resolution']} min.",
            }
        )
    # SLA-03 reassignments
    ok = reassignments <= MAX_REASSIGNMENTS
    checks.append(
        {
            "rule_id": "SLA-03",
            "status": "pass" if ok else "fail",
            "evidence": f"{reassignments} assignment-group change(s) after the first assignment; limit {MAX_REASSIGNMENTS}.",
        }
    )
    # SLA-04 update cadence
    if priority in (Priority.P1, Priority.P2):
        ok = max_gap is not None and max_gap <= target["update"]
        checks.append(
            {
                "rule_id": "SLA-04",
                "status": "pass" if ok else "fail",
                "evidence": f"Longest gap between customer updates was {max_gap} min; {priority.value} cadence {target['update']} min.",
            }
        )
    else:
        checks.append({"rule_id": "SLA-04", "status": "not_applicable", "evidence": "Update cadence applies to P1/P2 only."})
    # SLA-05 SOC assignment
    if category == Category.SECURITY:
        ok = soc_t is not None and soc_t <= SOC_ASSIGNMENT_LIMIT_MIN
        when = f"{soc_t} min after creation" if soc_t is not None else "never"
        checks.append(
            {
                "rule_id": "SLA-05",
                "status": "pass" if ok else "fail",
                "evidence": f"Assigned to SOC {when}; limit {SOC_ASSIGNMENT_LIMIT_MIN} min.",
            }
        )
    else:
        checks.append({"rule_id": "SLA-05", "status": "not_applicable", "evidence": "Not a security incident."})

    violations = sorted(c["rule_id"] for c in checks if c["status"] == "fail")
    if violations:
        verdict = "non_compliant"
    elif resolution is None:
        verdict = "needs_review"
    else:
        verdict = "compliant"

    parts = [f"{priority.value} ticket: response {response_t} min"]
    if resolution is not None:
        parts.append(f"resolution {resolution} min" + (f" after {paused} min paused" if paused else ""))
    parts.append(f"{reassignments} reassignment(s)")
    if max_gap is not None:
        parts.append(f"longest update gap {max_gap} min")
    summary = ", ".join(parts) + ". "
    summary += f"Breached: {', '.join(violations)}." if violations else "All applicable SLA rules met."

    return {
        "response_minutes": response_t,
        "paused_minutes": paused,
        "resolution_minutes": resolution,
        "reassignment_count": reassignments,
        "max_update_gap_minutes": max_gap,
        "soc_assignment_minutes": soc_t if category == Category.SECURITY else None,
        "checks": checks,
        "violations": violations,
        "verdict": verdict,
        "summary": summary,
    }
