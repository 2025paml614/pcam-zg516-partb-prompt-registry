"""Pydantic v2 input/output contracts for every prompt in the registry."""
from typing import Any

from pydantic import BaseModel

from .common import (  # noqa: F401
    Category,
    Impact,
    JournalEntry,
    KBArticle,
    Priority,
    ResolverGroup,
    Ticket,
    TriageSummary,
    Urgency,
)
from .rca import RCAInput, RCAOutput  # noqa: F401
from .resolution import ResolutionInput, ResolutionOutput  # noqa: F401
from .sla import SLAInput, SLAOutput  # noqa: F401
from .triage import TriageInput, TriageOutput  # noqa: F401


def context_from_input(inp: BaseModel) -> dict[str, Any]:
    """Validation context for an output model = the fields of the validated input.

    Output validators read `ticket`, `triage`, `kb_articles` and `recurrence_count_30d` from here,
    which lets business rules compare the model's answer with what it was given.
    """
    return {name: getattr(inp, name) for name in type(inp).model_fields}
