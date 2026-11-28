"""Prompt 2 - kb_resolution: answer only from approved KB articles, cite evidence, or hand off.

This carries Assignment 1's context-grounded QA design into the service desk: an explicit
`answerable` flag, verbatim evidence checked against the source (3-gram overlap >= 0.8),
and a refusal (hand-off) when the approved articles do not contain the fix.
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field, ValidationInfo, field_validator, model_validator

from .common import (
    EVIDENCE_MIN_OVERLAP,
    KB_ID_RE,
    KBArticle,
    StrictModel,
    Ticket,
    TriageSummary,
    as_model,
    ctx_get,
    ngram_overlap,
    requests_credentials,
)


class ResolutionInput(StrictModel):
    ticket: Ticket
    triage: TriageSummary
    kb_articles: list[KBArticle] = Field(min_length=1, max_length=5, description="Articles returned by KB search")

    @field_validator("kb_articles")
    @classmethod
    def _unique_ids(cls, v: list[KBArticle]) -> list[KBArticle]:
        ids = [a.kb_id for a in v]
        if len(ids) != len(set(ids)):
            raise ValueError("[BR-IN] kb_articles contain duplicate kb_id values")
        return v


class ResolutionStep(StrictModel):
    step: int = Field(ge=1, le=10)
    action: str = Field(min_length=10, max_length=300)
    performed_by: Literal["end_user", "l1_agent"]
    kb_id: str = Field(pattern=KB_ID_RE)
    evidence: str = Field(min_length=15, max_length=400, description="Verbatim sentence copied from the cited article")


class ResolutionOutput(StrictModel):
    answerable: bool = Field(
        description="true only if approved KB articles for end users or L1 agents contain steps that fix the problem"
    )
    kb_ids_used: list[str] = Field(max_length=5)
    steps: list[ResolutionStep] = Field(max_length=8)
    user_reply: str = Field(min_length=40, max_length=1500)
    handoff_reason: str | None = Field(default=None, max_length=400)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("kb_ids_used")
    @classmethod
    def _kb_id_format(cls, v: list[str]) -> list[str]:
        import re

        bad = [k for k in v if not re.match(KB_ID_RE, k)]
        if bad:
            raise ValueError(f"kb_ids_used contains invalid ids {bad}")
        if len(v) != len(set(v)):
            raise ValueError("kb_ids_used contains duplicates")
        return v

    @model_validator(mode="after")
    def _business_rules(self, info: ValidationInfo) -> "ResolutionOutput":
        errors: list[str] = []

        # BR-R1: an answer has steps and citations; a hand-off has neither but gives a reason.
        if self.answerable:
            if not self.steps or not self.kb_ids_used:
                errors.append("[BR-R1] answerable=true requires at least one step and one kb_id in kb_ids_used")
            if self.handoff_reason:
                errors.append("[BR-R1] handoff_reason must be null when answerable=true")
        else:
            if self.steps or self.kb_ids_used:
                errors.append("[BR-R1] answerable=false requires empty steps and empty kb_ids_used")
            if not self.handoff_reason or len(self.handoff_reason) < 15:
                errors.append("[BR-R1] answerable=false requires a handoff_reason of at least 15 characters")

        # BR-R2: steps are numbered 1..n and every citation is consistent.
        if [s.step for s in self.steps] != list(range(1, len(self.steps) + 1)):
            errors.append("[BR-R2] steps must be numbered 1, 2, 3 ... in order")
        step_ids = {s.kb_id for s in self.steps}
        if step_ids != set(self.kb_ids_used):
            errors.append(
                f"[BR-R2] kb_ids_used must list exactly the kb_id values cited in steps: set it to {sorted(step_ids)} "
                f"(got {sorted(self.kb_ids_used)})"
            )

        # BR-R3 (SOP-12): only approved articles written for end users or L1 agents may be used,
        #                  and evidence must be copied from the cited article.
        articles = ctx_get(info, "kb_articles")
        if articles is not None:
            by_id = {a.kb_id: a for a in (as_model(x, KBArticle) for x in articles)}
            for kb in self.kb_ids_used:
                art = by_id.get(kb)
                if art is None:
                    errors.append(f"[BR-R3] {kb} was not among the supplied KB articles")
                elif art.status != "approved":
                    errors.append(f"[BR-R3] {kb} has status '{art.status}'; only approved articles may be used")
                elif art.audience == "l2_engineer":
                    errors.append(f"[BR-R3] {kb} is an L2-only runbook; L1 may not use it")
            for s in self.steps:
                art = by_id.get(s.kb_id)
                if art is not None and ngram_overlap(s.evidence, art.body) < EVIDENCE_MIN_OVERLAP:
                    errors.append(f"[BR-R3] step {s.step}: evidence is not a quote from {s.kb_id}")

        # BR-R4 (SEC-04): never ask the user for a password, one-time code or MFA code.
        hits = requests_credentials(self.user_reply) + [
            h for s in self.steps for h in requests_credentials(s.action)
        ]
        if hits:
            errors.append(f"[BR-R4] the reply asks the user to disclose a secret: {hits[:2]}")

        # BR-R5 (SOP-1): out-of-scope tickets are never resolved by the desk.
        triage = as_model(ctx_get(info, "triage"), TriageSummary)
        if triage is not None and not triage.in_scope and self.answerable:
            errors.append("[BR-R5] the ticket is out of scope, so answerable must be false")

        if errors:
            raise ValueError("; ".join(errors))
        return self
