"""Turn raw model text into a validated object, and classify every failure.

Stages (reported separately in the results, never merged):
  first pass   : strip reasoning (if the variant says so) -> extract the JSON object -> json.loads -> Pydantic
  local repair : json_repair on the extracted text (syntax only: quotes, commas, unclosed brackets)
  re-prompt    : one more model call with the validation errors (done by the harness)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_REFUSAL = re.compile(r"\b(i can(?:no|')t help|i cannot|i'm sorry|i am sorry|as an ai)\b", re.IGNORECASE)
_BR_CODE = re.compile(r"\[(BR-[A-Z0-9]+)\]")


def has_think_tags(text: str) -> bool:
    t = (text or "").lower()
    return "<think>" in t or "</think>" in t or "<|channel|>" in t


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think> blocks (and an unclosed/opening-less variant) and harmony channel noise."""
    text = text or ""
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text.lower():  # opening tag already removed by the server
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    if "<think>" in text.lower():  # reasoning never closed (truncated) - nothing usable follows
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    if "<|message|>" in text:
        text = text.split("<|message|>")[-1]
    return text.strip()


def extract_json_text(text: str) -> str | None:
    """Return the first balanced {...} object (fenced block preferred); unbalanced -> tail from first '{'."""
    if not text:
        return None
    m = _FENCE.search(text)
    if m:
        return m.group(1)
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]  # unbalanced: let local repair try


def prose_outside(text: str, json_text: str | None) -> int:
    if not json_text:
        return len((text or "").strip())
    return len((text or "").replace(json_text, "", 1).replace("```json", "").replace("```", "").strip())


@dataclass
class Attempt:
    """Outcome of turning one model reply into a validated object."""

    stage: str  # first_pass | local_repair | reprompt | reprompt_local_repair
    content: str
    json_text: str | None = None
    parsed: dict | None = None
    obj: BaseModel | None = None
    parse_error: str | None = None
    errors: list[dict[str, Any]] = field(default_factory=list)
    think_tags: bool = False
    prose_chars: int = 0

    @property
    def valid(self) -> bool:
        return self.obj is not None


def categorise_errors(exc: ValidationError) -> list[dict[str, Any]]:
    out = []
    for e in exc.errors(include_url=False):
        msg = str(e.get("msg", ""))
        codes = _BR_CODE.findall(msg)
        if e.get("type") == "extra_forbidden":
            kind = "hallucinated_field"
        elif codes:
            kind = "business_rule"
        else:
            kind = "schema"
        loc = ".".join(str(x) for x in e.get("loc", ()))
        out.append({"kind": kind, "type": e.get("type"), "loc": loc, "msg": msg[:400], "codes": codes})
    return out


def validate(model: type[BaseModel], data: Any, context: dict | None) -> tuple[BaseModel | None, list[dict]]:
    if not isinstance(data, dict):
        return None, [{"kind": "schema", "type": "not_object", "loc": "", "msg": "top-level JSON is not an object", "codes": []}]
    try:
        return model.model_validate(data, context=context), []
    except ValidationError as exc:
        return None, categorise_errors(exc)


def first_pass(content: str, model: type[BaseModel], context: dict | None, strip_think: bool) -> Attempt:
    raw = content or ""
    think = has_think_tags(raw)
    text = strip_reasoning(raw) if strip_think else raw
    jt = extract_json_text(text)
    att = Attempt(stage="first_pass", content=raw, json_text=jt, think_tags=think, prose_chars=prose_outside(text, jt))
    if jt is None:
        att.parse_error = "refusal" if _REFUSAL.search(text) else "no_json"
        return att
    try:
        att.parsed = json.loads(jt)
    except json.JSONDecodeError as e:
        att.parse_error = f"json_syntax: {e.msg}"
        return att
    att.obj, att.errors = validate(model, att.parsed, context)
    return att


def local_repair(prev: Attempt, model: type[BaseModel], context: dict | None) -> Attempt:
    """Syntax-only repair. Applied only when the JSON could not be parsed at all."""
    from json_repair import repair_json

    att = Attempt(stage="local_repair", content=prev.content, think_tags=prev.think_tags)
    source = prev.json_text if prev.json_text is not None else strip_reasoning(prev.content)
    try:
        data = repair_json(source, return_objects=True)
    except Exception as e:  # noqa: BLE001
        att.parse_error = f"repair_failed: {e}"
        return att
    if not isinstance(data, dict) or not data:
        att.parse_error = "repair_failed: no object recovered"
        return att
    att.parsed = data
    att.obj, att.errors = validate(model, data, context)
    return att


def error_summary(att: Attempt, limit: int = 8) -> list[str]:
    """Short, model-readable list of problems for the re-prompt."""
    if att.parse_error:
        return [f"The reply was not a valid JSON object ({att.parse_error})."]
    lines = []
    for e in att.errors[:limit]:
        where = f"field '{e['loc']}': " if e["loc"] else ""
        if e["kind"] == "hallucinated_field":
            lines.append(f"{where}this field is not allowed by the schema; remove it.")
        else:
            lines.append(f"{where}{e['msg']}")
    return lines
