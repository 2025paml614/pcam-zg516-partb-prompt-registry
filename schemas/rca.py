"""Prompt 4 - rca_summary: turn the resolver's closure note into a structured RCA / closure record."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, ValidationInfo, model_validator

from .common import (
    Priority,
    ResolverGroup,
    RuleId,
    StrictModel,
    Ticket,
    TriageSummary,
    as_model,
    ctx_get,
    internal_identifiers,
)

RootCause = Literal[
    "configuration_change",
    "software_defect",
    "hardware_failure",
    "capacity",
    "third_party",
    "user_error",
    "security_event",
    "process_gap",
    "no_fault",
    "unknown",
]


class RCAInput(StrictModel):
    ticket: Ticket
    triage: TriageSummary
    resolution_note: str = Field(min_length=20, max_length=4000, description="Resolver's free-text closure note")
    sla_verdict: Literal["compliant", "non_compliant", "needs_review"]
    sla_violations: list[RuleId] = Field(max_length=5)
    recurrence_count_30d: int = Field(ge=0, le=500, description="Similar tickets in the last 30 days")


class Action(StrictModel):
    action_type: Literal["corrective", "preventive"]
    description: str = Field(min_length=15, max_length=300)
    owner_group: ResolverGroup
    due_in_days: int = Field(ge=1, le=90)


ShortText = Annotated[str, Field(min_length=5, max_length=200)]


class RCAOutput(StrictModel):
    summary: str = Field(min_length=40, max_length=600)
    root_cause_category: RootCause
    root_cause: str = Field(min_length=20, max_length=500)
    contributing_factors: list[ShortText] = Field(max_length=5)
    actions: list[Action] = Field(min_length=1, max_length=6)
    problem_record_required: bool
    kb_update_needed: bool = Field(
        description="true only if L1 could have fixed it with a missing KB step, or a KB article was wrong or unsafe"
    )
    customer_message: str = Field(min_length=30, max_length=700)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _business_rules(self, info: ValidationInfo) -> "RCAOutput":
        errors: list[str] = []
        triage = as_model(ctx_get(info, "triage"), TriageSummary)
        recurrence = ctx_get(info, "recurrence_count_30d")

        # BR-C1 (PRB-1): a problem record is mandatory for P1/P2, for >= 3 recurrences in 30 days,
        #                and when the root cause is unknown.
        must_raise = self.root_cause_category == "unknown"
        if triage is not None and triage.priority in (Priority.P1, Priority.P2):
            must_raise = True
        if recurrence is not None and int(recurrence) >= 3:
            must_raise = True
        if must_raise and not self.problem_record_required:
            errors.append(
                "[BR-C1] problem_record_required must be true (P1/P2, recurrence >= 3 in 30 days, or unknown cause)"
            )

        # BR-C2 (PRB-2): a problem record needs at least one preventive action.
        if self.problem_record_required and not any(a.action_type == "preventive" for a in self.actions):
            errors.append("[BR-C2] a problem record requires at least one preventive action")

        # BR-C3 (DH-02): no internal IPs, hostnames or agent ids in the customer message.
        leaked = internal_identifiers(self.customer_message)
        if leaked:
            errors.append(f"[BR-C3] customer_message contains internal identifiers {leaked[:3]}")

        # BR-C4 (PRB-3): corrective actions for a P1 are due within 5 days.
        if triage is not None and triage.priority == Priority.P1:
            late = [a.description[:40] for a in self.actions if a.action_type == "corrective" and a.due_in_days > 5]
            if late:
                errors.append(f"[BR-C4] P1 corrective actions must be due within 5 days: {late}")

        if errors:
            raise ValueError("; ".join(errors))
        return self
