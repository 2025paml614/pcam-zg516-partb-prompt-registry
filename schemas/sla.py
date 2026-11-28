"""Prompt 3 - sla_validator: read a free-text work-notes journal and audit it against SOP-7.

The model extracts times from the journal and decides each rule. The validator cannot see
the true event times, but it guarantees that every verdict agrees with the numbers the model
extracted, so the model cannot compute 45 minutes and still call a 30-minute target "pass".
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field, ValidationInfo, field_validator, model_validator

from .common import (
    MAX_REASSIGNMENTS,
    SLA_RULE_IDS,
    SLA_TARGETS,
    SOC_ASSIGNMENT_LIMIT_MIN,
    Category,
    JournalEntry,
    Priority,
    RuleId,
    StrictModel,
    Ticket,
    TriageSummary,
    as_model,
    ctx_get,
    ensure_chronological,
)


class SLAInput(StrictModel):
    ticket: Ticket
    triage: TriageSummary
    journal: list[JournalEntry] = Field(min_length=2, max_length=120)

    @field_validator("journal")
    @classmethod
    def _ordered(cls, v: list[JournalEntry]) -> list[JournalEntry]:
        ensure_chronological(v)
        if not (v[0].author == "System" and v[0].text.startswith("Incident created")):
            raise ValueError("[BR-IN] the journal must start with the System 'Incident created' entry")
        return v


Status = Literal["pass", "fail", "not_applicable"]


class RuleCheck(StrictModel):
    rule_id: RuleId
    status: Status
    evidence: str = Field(min_length=10, max_length=400)


class SLAOutput(StrictModel):
    response_minutes: int = Field(ge=0, le=100000, description="Created -> first change to In Progress")
    paused_minutes: int = Field(ge=0, le=100000, description="Total time in Pending Customer")
    resolution_minutes: int | None = Field(
        default=None, ge=0, le=100000, description="Created -> Resolved minus paused time; null if not resolved"
    )
    reassignment_count: int = Field(ge=0, le=50, description="Assignment-group changes after the first assignment")
    max_update_gap_minutes: int | None = Field(
        default=None, ge=0, le=100000, description="P1/P2 only: longest gap between customer updates"
    )
    soc_assignment_minutes: int | None = Field(
        default=None, ge=0, le=100000, description="Security only: created -> first assignment to SOC"
    )
    checks: list[RuleCheck] = Field(min_length=5, max_length=5)
    violations: list[RuleId] = Field(max_length=5)
    verdict: Literal["compliant", "non_compliant", "needs_review"]
    summary: str = Field(min_length=30, max_length=600)

    @model_validator(mode="after")
    def _business_rules(self, info: ValidationInfo) -> "SLAOutput":
        errors: list[str] = []
        status = {c.rule_id: c.status for c in self.checks}

        # BR-S1: each of the five SOP-7 rules is checked exactly once.
        ids = [c.rule_id for c in self.checks]
        s1_ok = sorted(ids) == list(SLA_RULE_IDS)
        if not s1_ok:
            errors.append(f"[BR-S1] checks must contain each of {list(SLA_RULE_IDS)} exactly once, got {ids}")

        # BR-S2: violations list = the failed checks.
        failed = sorted(r for r, s in status.items() if s == "fail")
        if sorted(self.violations) != failed:
            errors.append(f"[BR-S2] violations {sorted(self.violations)} must equal the failed checks {failed}")

        # BR-S3: verdict follows the checks.
        if failed:
            expected_verdict = "non_compliant"
        elif self.resolution_minutes is None:
            expected_verdict = "needs_review"
        else:
            expected_verdict = "compliant"
        if self.verdict != expected_verdict:
            errors.append(f"[BR-S3] verdict must be {expected_verdict} for these checks, not {self.verdict}")

        # BR-S4 (SOP-7): each rule status must agree with the extracted minutes and the ticket's priority.
        triage = as_model(ctx_get(info, "triage"), TriageSummary)
        if triage is not None and s1_ok:
            t = SLA_TARGETS[triage.priority]

            def expect(rule: str, want: str, why: str) -> None:
                if status.get(rule) != want:
                    errors.append(f"[BR-S4] {rule} must be '{want}' ({why}), got '{status.get(rule)}'")

            expect(
                "SLA-01",
                "pass" if self.response_minutes <= t["response"] else "fail",
                f"response {self.response_minutes} min vs target {t['response']} min",
            )
            if self.resolution_minutes is None:
                expect("SLA-02", "not_applicable", "ticket not resolved")
            else:
                expect(
                    "SLA-02",
                    "pass" if self.resolution_minutes <= t["resolution"] else "fail",
                    f"resolution {self.resolution_minutes} min vs target {t['resolution']} min",
                )
            expect(
                "SLA-03",
                "pass" if self.reassignment_count <= MAX_REASSIGNMENTS else "fail",
                f"{self.reassignment_count} reassignments vs limit {MAX_REASSIGNMENTS}",
            )
            if triage.priority in (Priority.P1, Priority.P2):
                if self.max_update_gap_minutes is None:
                    errors.append("[BR-S4] max_update_gap_minutes is required for P1/P2 tickets")
                else:
                    expect(
                        "SLA-04",
                        "pass" if self.max_update_gap_minutes <= t["update"] else "fail",
                        f"update gap {self.max_update_gap_minutes} min vs cadence {t['update']} min",
                    )
            else:
                expect("SLA-04", "not_applicable", "update cadence applies to P1/P2 only")
            if triage.category == Category.SECURITY:
                ok = (
                    self.soc_assignment_minutes is not None
                    and self.soc_assignment_minutes <= SOC_ASSIGNMENT_LIMIT_MIN
                )
                expect("SLA-05", "pass" if ok else "fail", f"SOC assignment must be within {SOC_ASSIGNMENT_LIMIT_MIN} min")
            else:
                expect("SLA-05", "not_applicable", "SOC assignment rule applies to security incidents only")

        if errors:
            raise ValueError("; ".join(errors))
        return self
