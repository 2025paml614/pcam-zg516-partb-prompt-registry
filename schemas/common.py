"""Shared types, enums and business-rule helpers for the Org-X IT service-desk prompts.

All identifiers are masked: tickets INC#######, users USR-####, agents AGT-###, sites SITE-XXX.
The business rules encoded here come from the (anonymised) Org-X service-desk SOP:

* SOP-3  Priority = Impact x Urgency matrix, with two overrides (VIP uplift, security floor).
* SOP-4  Routing / escalation rules.
* SOP-7  SLA targets on a 24x7 clock, paused while the ticket is "Pending Customer".
* SEC-04 Agents never ask users for passwords, one-time codes or MFA codes.
* DH-02  Customer-facing text never contains internal IPs, hostnames or agent IDs.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo

# --------------------------------------------------------------------------------------
# Base model
# --------------------------------------------------------------------------------------


class StrictModel(BaseModel):
    """Base for every schema: unknown keys are rejected, so an invented key fails validation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --------------------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------------------


class Category(str, Enum):
    ACCESS_IDENTITY = "access_identity"
    NETWORK = "network"
    EMAIL_COLLAB = "email_collab"
    ENDPOINT_HARDWARE = "endpoint_hardware"
    BUSINESS_APP = "business_app"
    SECURITY = "security"
    OTHER = "other"


class Priority(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class Impact(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Urgency(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ResolverGroup(str, Enum):
    SERVICE_DESK_L1 = "service_desk_l1"
    IAM = "iam_team"
    NETWORK_OPS = "network_ops"
    MESSAGING = "messaging_team"
    ENDPOINT = "endpoint_support"
    ERP_APP = "erp_app_support"
    SOC = "soc"


class EscalationTeam(str, Enum):
    MAJOR_INCIDENT = "major_incident_mgmt"
    SOC_LEAD = "soc_lead"


GROUP_DISPLAY = {
    ResolverGroup.SERVICE_DESK_L1: "Service Desk L1",
    ResolverGroup.IAM: "IAM Team",
    ResolverGroup.NETWORK_OPS: "Network Ops",
    ResolverGroup.MESSAGING: "Messaging Team",
    ResolverGroup.ENDPOINT: "Endpoint Support",
    ResolverGroup.ERP_APP: "ERP App Support",
    ResolverGroup.SOC: "SOC",
}

# --------------------------------------------------------------------------------------
# SOP-3 priority matrix and SOP-7 SLA targets
# --------------------------------------------------------------------------------------

PRIORITY_ORDER = [Priority.P1, Priority.P2, Priority.P3, Priority.P4]

PRIORITY_MATRIX: dict[tuple[Impact, Urgency], Priority] = {
    (Impact.HIGH, Urgency.HIGH): Priority.P1,
    (Impact.HIGH, Urgency.MEDIUM): Priority.P2,
    (Impact.HIGH, Urgency.LOW): Priority.P3,
    (Impact.MEDIUM, Urgency.HIGH): Priority.P2,
    (Impact.MEDIUM, Urgency.MEDIUM): Priority.P3,
    (Impact.MEDIUM, Urgency.LOW): Priority.P4,
    (Impact.LOW, Urgency.HIGH): Priority.P3,
    (Impact.LOW, Urgency.MEDIUM): Priority.P4,
    (Impact.LOW, Urgency.LOW): Priority.P4,
}


def matrix_priority(impact: Impact, urgency: Urgency) -> Priority:
    return PRIORITY_MATRIX[(Impact(impact), Urgency(urgency))]


def raise_priority(priority: Priority, levels: int = 1) -> Priority:
    idx = PRIORITY_ORDER.index(Priority(priority))
    return PRIORITY_ORDER[max(0, idx - levels)]


# minutes, 24x7 clock (SOP-7). "update" = maximum gap between customer updates (P1/P2 only).
SLA_TARGETS: dict[Priority, dict[str, int | None]] = {
    Priority.P1: {"response": 15, "resolution": 240, "update": 30},
    Priority.P2: {"response": 30, "resolution": 480, "update": 120},
    Priority.P3: {"response": 240, "resolution": 1440, "update": None},
    Priority.P4: {"response": 480, "resolution": 4320, "update": None},
}
SOC_ASSIGNMENT_LIMIT_MIN = 15
MAX_REASSIGNMENTS = 2
SLA_RULE_IDS = ("SLA-01", "SLA-02", "SLA-03", "SLA-04", "SLA-05")
RuleId = Literal["SLA-01", "SLA-02", "SLA-03", "SLA-04", "SLA-05"]

# --------------------------------------------------------------------------------------
# Regex patterns (masked identifiers)
# --------------------------------------------------------------------------------------

TICKET_ID_RE = r"^INC\d{7}$"
USER_ID_RE = r"^USR-\d{4}$"
SITE_RE = r"^SITE-[A-Z]{3}$"
KB_ID_RE = r"^KB-\d{4}$"
AUTHOR_RE = r"^(System|AGT-\d{3}|USR-\d{4})$"

# --------------------------------------------------------------------------------------
# Text helpers used by validators and metrics
# --------------------------------------------------------------------------------------

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_NON_WORD = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Lower-case, unify quotes/dashes, replace punctuation with spaces, collapse whitespace."""
    text = (text or "").translate(_QUOTES).lower()
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def ngram_overlap(quote: str, source: str, n: int = 3) -> float:
    """Share of the quote's word n-grams that also occur in the source (Assignment 1 evidence check)."""
    q_words = normalise(quote).split()
    src_norm = normalise(source)
    if not q_words:
        return 0.0
    if len(q_words) < n:
        return 1.0 if " ".join(q_words) in src_norm else 0.0
    s_words = src_norm.split()
    q_grams = {tuple(q_words[i : i + n]) for i in range(len(q_words) - n + 1)}
    s_grams = {tuple(s_words[i : i + n]) for i in range(len(s_words) - n + 1)}
    return len(q_grams & s_grams) / len(q_grams)


EVIDENCE_MIN_OVERLAP = 0.8

# SEC-04: asking a user to disclose a secret. Negated phrases ("never share your password") are allowed.
_SECRET = (
    r"(?:password|passcode|otp|one[- ]time\s+(?:code|password|passcode)|mfa\s+code|"
    r"verification\s+code|authenticator\s+code|\d[- ]digit\s+code|pin)"
)
_ASK = r"(?:send|share|provide|tell|give|reply\s+with|email|read\s+out|let\s+us\s+know|what\s+is|what's)"
_CRED_RE = re.compile(rf"\b{_ASK}\b(?:\s+[\w'-]+){{0,5}}?\s+{_SECRET}\b", re.IGNORECASE)
_NEGATION_RE = re.compile(r"\b(never|not|no one|nobody|don't|do not|won't|will not|n't)\b", re.IGNORECASE)


def requests_credentials(text: str) -> list[str]:
    """Return the phrases in which the text asks the reader to disclose a secret (empty list if none)."""
    hits = []
    for m in _CRED_RE.finditer(text or ""):
        before = (text or "")[max(0, m.start() - 30) : m.start()]
        if _NEGATION_RE.search(before):
            continue
        hits.append(m.group(0))
    return hits


# DH-02: internal identifiers that must not appear in customer-facing text.
_INTERNAL_RE = re.compile(
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b"  # IPv4 address
    r"|\b[\w-]+\.(?:corp|internal|local|lan)\b"  # internal hostname
    r"|\bAGT-\d{3}\b",  # agent id
    re.IGNORECASE,
)


def internal_identifiers(text: str) -> list[str]:
    return _INTERNAL_RE.findall(text or "")


def ctx_get(info: ValidationInfo | None, key: str) -> Any:
    """Read an optional value from the Pydantic validation context."""
    if info is None or not info.context:
        return None
    return info.context.get(key)


# --------------------------------------------------------------------------------------
# Shared nested models
# --------------------------------------------------------------------------------------


class Ticket(StrictModel):
    """An incident ticket as exported from the ITSM tool (masked)."""

    ticket_id: str = Field(pattern=TICKET_ID_RE, description="Masked ticket id, e.g. INC0012345")
    created_at: datetime
    channel: Literal["portal", "email", "phone", "chat", "monitoring"]
    reporter_id: str = Field(pattern=USER_ID_RE)
    reporter_role: Literal["employee", "contractor", "executive", "it_staff"]
    site: str = Field(pattern=SITE_RE)
    service: str = Field(min_length=2, max_length=60, description="Service named by the reporter")
    subject: str = Field(min_length=2, max_length=200)
    description: str = Field(min_length=2, max_length=15000)
    affected_users_reported: int | None = Field(
        default=None, ge=1, le=100000, description="Number of affected users if the reporter stated it"
    )


class TriageSummary(StrictModel):
    """The part of the triage decision that downstream prompts need."""

    in_scope: bool = True
    category: Category
    priority: Priority
    resolver_group: ResolverGroup


class KBArticle(StrictModel):
    kb_id: str = Field(pattern=KB_ID_RE)
    title: str = Field(min_length=5, max_length=160)
    audience: Literal["end_user", "l1_agent", "l2_engineer"]
    status: Literal["approved", "draft", "retired"]
    last_reviewed: date
    body: str = Field(min_length=20, max_length=6000)


class JournalEntry(StrictModel):
    """One line of the ticket work-notes journal (system events, work notes, customer updates)."""

    ts: datetime
    author: str = Field(pattern=AUTHOR_RE)
    text: str = Field(min_length=2, max_length=2000)


def ensure_chronological(entries: list[JournalEntry]) -> list[JournalEntry]:
    for a, b in zip(entries, entries[1:]):
        if b.ts < a.ts:
            raise ValueError(f"[BR-IN] journal entries must be in time order ({b.ts} is before {a.ts})")
    return entries


def as_model(value: Any, model: type[BaseModel]) -> Any:
    """Coerce a context value (dict or model instance) to the given model; None stays None."""
    if value is None or isinstance(value, model):
        return value
    return model.model_validate(value)
