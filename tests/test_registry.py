import pytest
from jinja2 import UndefinedError

from registry import PromptRegistry
from registry.registry import PromptRecord
from schemas.common import SLA_TARGETS


def test_four_distinct_prompts_with_full_metadata(registry):
    rows = registry.list()
    assert len(rows) >= 4
    assert len({r["task_type"] for r in rows}) >= 4  # distinct roles in the workflow
    required = {"id", "version", "owner", "description", "task_type", "input_schema", "output_schema",
                "template", "model_variants", "default_params", "changelog", "created_at"}
    assert required <= set(PromptRecord.model_fields)


def test_semver_versions_and_latest(registry):
    assert registry.versions("ticket_triage") == ["1.0.0", "1.1.0"]
    assert registry.latest("ticket_triage") == "1.1.0"
    assert registry.get("ticket_triage", "1.0.0").record.version == "1.0.0"
    with pytest.raises(KeyError):
        registry.get("ticket_triage", "9.9.9")


@pytest.mark.parametrize(
    "model, expected",
    [
        ("qwen3-8b", "qwen3"),
        ("qwen3:8b", "qwen3"),
        ("deepseek-r1:14b", "deepseek-r1"),
        ("deepseek-r1-14b", "deepseek-r1"),
        ("gpt-oss-20b", "gpt-oss"),
        ("openai/gpt-oss-20b", "gpt-oss"),
        ("gpt-oss-20b-openrouter", "gpt-oss"),
        ("qwen2.5-7b", None),
        (None, None),
    ],
)
def test_model_variant_resolution(registry, model, expected):
    assert registry.get("kb_resolution", model=model).variant_key == expected


def test_variant_changes_params_and_chat_template(registry, golden_by_id):
    inp = golden_by_id["TC01"]["inputs"]["ticket_triage"]
    q = registry.render("ticket_triage", inp, model="qwen3-8b")
    d = registry.render("ticket_triage", inp, model="deepseek-r1-14b")
    assert q.params["think"] is False and q.params["temperature"] == 0.0
    assert d.params["temperature"] == 0.6 and d.strip_think_tags
    assert [m["role"] for m in q.messages] == ["system", "user"]
    assert [m["role"] for m in d.messages] == ["user"]  # DeepSeek-R1: no system prompt


def test_render_uses_typed_validated_input(registry, golden_by_id):
    r = registry.render("ticket_triage", golden_by_id["TC15"]["inputs"]["ticket_triage"])
    assert "<ticket id=\"INC0010015\">" in r.text and "Category." not in r.text
    with pytest.raises(Exception):
        registry.render("ticket_triage", {"ticket": {"ticket_id": "BAD"}})


def test_strict_undefined_variables(registry):
    p = registry.get("ticket_triage")
    with pytest.raises(UndefinedError):
        p._render("{{ not_a_variable }}")


def test_lint_clean(registry):
    assert registry.lint() == []


def test_sla_prompt_targets_match_code(registry):
    table = {row["priority"]: row for row in registry.record("sla_validator").variables["sla_targets"]}
    for prio, t in SLA_TARGETS.items():
        assert table[prio.value]["response"] == t["response"]
        assert table[prio.value]["resolution"] == t["resolution"]
        assert table[prio.value]["update_cadence"] == t["update"]


def test_rendered_prompts_contain_no_python_objects(registry):
    # e.g. a dict key named 'update' renders as "<built-in method update ...>" in Jinja
    for pid in registry.ids():
        for ver in registry.versions(pid):
            for model in [None, "qwen3-8b", "deepseek-r1-14b", "gpt-oss-20b"]:
                text = registry.get(pid, ver, model=model).static_text()["full"]
                assert "<built-in method" not in text and "<bound method" not in text and " object at 0x" not in text


def test_diff_between_versions(registry):
    diff = registry.diff("ticket_triage", "1.0.0", "1.1.0")
    assert "SECURITY_FLOOR" in diff and diff.startswith("--- ticket_triage@1.0.0")


def test_registry_rejects_bad_entry(tmp_path):
    (tmp_path / "x@1.0.0.yaml").write_text("id: x\nversion: one\n", encoding="utf-8")
    with pytest.raises(ValueError):
        PromptRegistry(tmp_path)


def test_static_prompt_has_no_runtime_input(registry):
    parts = registry.get("ticket_triage").static_text()
    assert "INC0010" not in parts["full"]  # no golden ticket leaks into the counted prompt
