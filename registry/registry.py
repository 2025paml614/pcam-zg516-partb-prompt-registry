"""File-based, versioned prompt registry.

Prompts live in registry/prompts/<id>@<semver>.yaml. Each file is validated against `PromptRecord`
on load, so the registry metadata is itself schema-checked.

    from registry import PromptRegistry
    reg = PromptRegistry()
    reg.list()                                             # ids, versions, owners
    p = reg.get("ticket_triage", version="1.1.0", model="qwen3-8b")
    rendered = p.render({"ticket": {...}})                 # -> messages + merged params
    reg.diff("ticket_triage", "1.0.0", "1.1.0")

Versioning policy
-----------------
* semver: MAJOR = output schema or contract change; MINOR = new rules, examples or variants
  (output schema unchanged); PATCH = wording fixes.
* "latest" = the highest version with status `active`. Drafts and deprecated versions are only
  returned when asked for by exact version.
* A published version is never edited in place; any change creates a new file and a changelog entry.

Model-variant resolution
------------------------
`model` may be a config key (qwen3-8b), an Ollama tag (qwen3:8b) or a hosted id (openai/gpt-oss-20b).
The name is normalised (last path segment, lower case, ':' -> '-'); an exact key wins, otherwise the
longest `model_variants` key that is a prefix of the normalised name is used (e.g. 'gpt-oss').
Parameters merge in this order: prompt default_params < variant params.
"""
from __future__ import annotations

import difflib
import importlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SEMVER_RE = r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$"

# --------------------------------------------------------------------------------------
# Registry metadata schema
# --------------------------------------------------------------------------------------


class ChangelogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(pattern=SEMVER_RE)
    date: date
    author: str = Field(min_length=3)
    change: str = Field(min_length=10)


class DefaultParams(BaseModel):
    model_config = ConfigDict(extra="allow")
    temperature: float = Field(ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(ge=16, le=32768)
    seed: int | None = 42


class ModelVariant(BaseModel):
    """Model-specific deviations, kept inside the registry entry instead of in code."""

    model_config = ConfigDict(extra="forbid")
    params: dict[str, Any] = Field(default_factory=dict)
    system_mode: Literal["system", "merge_into_user"] = "system"
    strip_think_tags: bool = False
    format_hint: str | None = None
    notes: str | None = None


class FewShot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    note: str | None = None
    input: dict[str, Any]
    output: dict[str, Any]


class PromptRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{2,40}$")
    version: str = Field(pattern=SEMVER_RE)
    status: Literal["draft", "active", "deprecated"]
    owner: str = Field(min_length=3)
    description: str = Field(min_length=20)
    task_type: Literal["classification", "extraction", "grounded_generation", "validation", "generation"]
    tags: list[str] = Field(default_factory=list)
    input_schema: str = Field(pattern=r"^[a-z_][\w.]*\.[A-Z]\w*$")
    output_schema: str = Field(pattern=r"^[a-z_][\w.]*\.[A-Z]\w*$")
    created_at: datetime
    default_params: DefaultParams
    model_variants: dict[str, ModelVariant] = Field(default_factory=dict)
    variables: dict[str, Any] = Field(default_factory=dict)
    few_shots: list[FewShot] = Field(default_factory=list)
    system_prompt: str = Field(min_length=20)
    instruction: str = Field(min_length=20)
    business_rules: str = ""
    output_contract: str = Field(min_length=20)
    input_template: str = Field(min_length=10)
    template: str = Field(min_length=20)
    changelog: list[ChangelogEntry] = Field(min_length=1)

    @field_validator("model_variants")
    @classmethod
    def _variant_keys(cls, v: dict[str, ModelVariant]) -> dict[str, ModelVariant]:
        for k in v:
            if normalise_model_name(k) != k:
                raise ValueError(f"model_variants key '{k}' must be lower-case with '-' (normalised form)")
        return v

    @model_validator(mode="after")
    def _changelog_has_version(self) -> "PromptRecord":
        if not any(c.version == self.version for c in self.changelog):
            raise ValueError(f"changelog must contain an entry for version {self.version}")
        return self

    @property
    def key(self) -> str:
        return f"{self.id}@{self.version}"


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def semver_tuple(v: str) -> tuple[int, int, int]:
    m = re.match(SEMVER_RE, v)
    if not m:
        raise ValueError(f"not a semver: {v}")
    return tuple(int(x) for x in m.groups())  # type: ignore[return-value]


def normalise_model_name(name: str) -> str:
    return name.strip().split("/")[-1].lower().replace(":", "-").replace("_", "-")


def import_object(dotted: str) -> type[BaseModel]:
    module, _, attr = dotted.rpartition(".")
    obj = getattr(importlib.import_module(module), attr)
    if not (isinstance(obj, type) and issubclass(obj, BaseModel)):
        raise TypeError(f"{dotted} is not a Pydantic model")
    return obj


def _inline_refs(schema: dict) -> dict:
    """Inline $defs/$ref and drop auto-generated titles so small models read one flat schema."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                target = defs[node["$ref"].split("/")[-1]]
                merged = {**walk(target), **{k: walk(v) for k, v in node.items() if k != "$ref"}}
                return merged
            return {k: walk(v) for k, v in node.items() if k != "$defs" and not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


def compact_json_schema(model: type[BaseModel]) -> str:
    return json.dumps(_inline_refs(model.model_json_schema()), ensure_ascii=False, separators=(",", ":"))


def _fmt_dt(value: Any) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M")
        except ValueError:
            return value
    return str(value)


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def make_env() -> Environment:
    env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, autoescape=False)
    env.filters["dt"] = _fmt_dt
    env.filters["ev"] = _enum_value
    env.filters["tojson_compact"] = lambda v: json.dumps(v, ensure_ascii=False, separators=(", ", ": "))
    return env


# --------------------------------------------------------------------------------------
# Resolved / rendered prompts
# --------------------------------------------------------------------------------------


@dataclass
class RenderedPrompt:
    prompt_id: str
    version: str
    variant_key: str | None
    messages: list[dict[str, str]]
    params: dict[str, Any]
    strip_think_tags: bool
    input_obj: BaseModel
    output_model: type[BaseModel]

    @property
    def text(self) -> str:
        return "\n\n".join(m["content"] for m in self.messages)


@dataclass
class ResolvedPrompt:
    record: PromptRecord
    variant_key: str | None
    variant: ModelVariant
    params: dict[str, Any]
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    _env: Environment = field(default_factory=make_env, repr=False)

    # -- rendering -------------------------------------------------------------------
    def _render(self, source: str, **ctx: Any) -> str:
        return self._env.from_string(source).render(**ctx).strip()

    def _examples(self) -> list[dict[str, str]]:
        from schemas import context_from_input

        out = []
        for ex in self.record.few_shots:
            ex_in = self.input_model.model_validate(ex.input)
            ex_out = self.output_model.model_validate(ex.output, context=context_from_input(ex_in))
            out.append(
                {
                    "name": ex.name,
                    "note": ex.note or "",
                    "input_block": self._render(
                        self.record.input_template, input=ex_in.model_dump(mode="json"), **self.record.variables
                    ),
                    "output_json": ex_out.model_dump_json(exclude_none=False),
                }
            )
        return out

    def sections(self, input_block: str) -> dict[str, str]:
        """Render every section. Returns the parts separately (used for token counting)."""
        base_ctx = dict(self.record.variables)
        schema_json = compact_json_schema(self.output_model)
        system = self._render(self.record.system_prompt, **base_ctx)
        instruction = self._render(self.record.instruction, **base_ctx)
        rules = self._render(self.record.business_rules, **base_ctx) if self.record.business_rules else ""
        contract = self._render(self.record.output_contract, output_json_schema=schema_json, **base_ctx)
        examples = self._examples()
        user = self._render(
            self.record.template,
            instruction=instruction,
            business_rules=rules,
            examples=examples,
            output_contract=contract,
            input_block=input_block,
            format_hint=self.variant.format_hint or "",
            **base_ctx,
        )
        examples_text = self._render(
            "{% for ex in examples %}{{ ex.input_block }}\n{{ ex.output_json }}\n{% endfor %}", examples=examples
        )
        return {
            "system": system,
            "instruction": instruction,
            "business_rules": rules,
            "few_shots": examples_text,
            "output_contract": contract,
            "user": user,
        }

    def render(self, inputs: dict[str, Any] | BaseModel) -> RenderedPrompt:
        # Typed variables: the input is validated against the prompt's Pydantic input schema first,
        # then handed to the template as JSON-mode data (enums -> values, datetimes -> ISO strings).
        input_obj = inputs if isinstance(inputs, self.input_model) else self.input_model.model_validate(inputs)
        input_block = self._render(
            self.record.input_template, input=input_obj.model_dump(mode="json"), **self.record.variables
        )
        parts = self.sections(input_block)
        if self.variant.system_mode == "merge_into_user":
            messages = [{"role": "user", "content": parts["system"] + "\n\n" + parts["user"]}]
        else:
            messages = [{"role": "system", "content": parts["system"]}, {"role": "user", "content": parts["user"]}]
        return RenderedPrompt(
            prompt_id=self.record.id,
            version=self.record.version,
            variant_key=self.variant_key,
            messages=messages,
            params=dict(self.params),
            strip_think_tags=self.variant.strip_think_tags,
            input_obj=input_obj,
            output_model=self.output_model,
        )

    def static_text(self) -> dict[str, str]:
        """The prompt without any runtime input: what is counted towards the >= 4,000-token budget."""
        parts = self.sections(input_block="")
        parts["full"] = parts["system"] + "\n\n" + parts["user"]
        return parts


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------


class PromptRegistry:
    def __init__(self, prompts_dir: str | Path = PROMPTS_DIR):
        self.prompts_dir = Path(prompts_dir)
        self._records: dict[tuple[str, str], PromptRecord] = {}
        self.load_errors: dict[str, str] = {}
        for path in sorted(self.prompts_dir.glob("*.yaml")):
            try:
                rec = PromptRecord.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
            except Exception as e:  # noqa: BLE001
                self.load_errors[path.name] = str(e)
                continue
            expected_name = f"{rec.id}@{rec.version}.yaml"
            if path.name != expected_name:
                self.load_errors[path.name] = f"file name must be {expected_name}"
                continue
            if (rec.id, rec.version) in self._records:
                self.load_errors[path.name] = f"duplicate {rec.key}"
                continue
            self._records[(rec.id, rec.version)] = rec
        if self.load_errors:
            raise ValueError("invalid registry entries:\n" + "\n".join(f"  {k}: {v}" for k, v in self.load_errors.items()))

    # -- discovery -------------------------------------------------------------------
    def ids(self) -> list[str]:
        return sorted({pid for pid, _ in self._records})

    def versions(self, prompt_id: str, include_inactive: bool = True) -> list[str]:
        vs = [
            v
            for (pid, v), rec in self._records.items()
            if pid == prompt_id and (include_inactive or rec.status == "active")
        ]
        if not vs:
            raise KeyError(f"unknown prompt id '{prompt_id}'")
        return sorted(vs, key=semver_tuple)

    def latest(self, prompt_id: str) -> str:
        active = self.versions(prompt_id, include_inactive=False)
        if not active:
            raise KeyError(f"prompt '{prompt_id}' has no active version")
        return active[-1]

    def record(self, prompt_id: str, version: str = "latest") -> PromptRecord:
        version = self.latest(prompt_id) if version == "latest" else version
        try:
            return self._records[(prompt_id, version)]
        except KeyError:
            raise KeyError(f"{prompt_id}@{version} not found; available: {self.versions(prompt_id)}") from None

    def list(self) -> list[dict[str, Any]]:
        rows = []
        for pid in self.ids():
            rec = self.record(pid)
            rows.append(
                {
                    "id": pid,
                    "versions": self.versions(pid),
                    "latest": rec.version,
                    "owner": rec.owner,
                    "task_type": rec.task_type,
                    "input_schema": rec.input_schema,
                    "output_schema": rec.output_schema,
                    "model_variants": sorted(rec.model_variants),
                }
            )
        return rows

    # -- retrieval -------------------------------------------------------------------
    @staticmethod
    def resolve_variant(variants: dict[str, ModelVariant], model: str | None) -> tuple[str | None, ModelVariant]:
        if not model:
            return None, ModelVariant()
        name = normalise_model_name(model)
        if name in variants:
            return name, variants[name]
        matches = [k for k in variants if name.startswith(k)]
        if not matches:
            return None, ModelVariant()
        best = max(matches, key=len)
        return best, variants[best]

    def get(self, prompt_id: str, version: str = "latest", model: str | None = None) -> ResolvedPrompt:
        rec = self.record(prompt_id, version)
        key, variant = self.resolve_variant(rec.model_variants, model)
        params = {**rec.default_params.model_dump(exclude_none=True), **variant.params}
        return ResolvedPrompt(
            record=rec,
            variant_key=key,
            variant=variant,
            params=params,
            input_model=import_object(rec.input_schema),
            output_model=import_object(rec.output_schema),
        )

    def render(self, prompt_id: str, inputs: dict | BaseModel, version: str = "latest", model: str | None = None) -> RenderedPrompt:
        return self.get(prompt_id, version, model).render(inputs)

    # -- governance ------------------------------------------------------------------
    def diff(self, prompt_id: str, v_old: str, v_new: str) -> str:
        a = (self.prompts_dir / f"{prompt_id}@{v_old}.yaml").read_text(encoding="utf-8").splitlines()
        b = (self.prompts_dir / f"{prompt_id}@{v_new}.yaml").read_text(encoding="utf-8").splitlines()
        return "\n".join(
            difflib.unified_diff(a, b, fromfile=f"{prompt_id}@{v_old}", tofile=f"{prompt_id}@{v_new}", lineterm="")
        )

    def lint(self) -> list[str]:
        """Deep checks: schemas import, few-shots validate, every variant renders without undefined variables."""
        problems: list[str] = []
        for (pid, ver), rec in sorted(self._records.items()):
            try:
                resolved = self.get(pid, ver)
                if not rec.few_shots:
                    resolved.static_text()
                for vkey in [None, *rec.model_variants]:
                    r = self.get(pid, ver, model=vkey)
                    sample = rec.few_shots[0].input if rec.few_shots else None
                    text = r.render(sample).text if sample is not None else r.static_text()["full"]
                    leaked = re.search(r"<(built-in|bound) method|\bobject at 0x[0-9a-fA-F]+", text)
                    if leaked:
                        problems.append(f"{pid}@{ver} [{vkey}]: rendered text contains a Python object ({leaked.group(0)}) - "
                                        "a variable name collides with a dict method; rename it")
            except Exception as e:  # noqa: BLE001
                problems.append(f"{pid}@{ver}: {type(e).__name__}: {e}")
        return problems
