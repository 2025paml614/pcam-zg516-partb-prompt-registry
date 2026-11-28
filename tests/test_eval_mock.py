"""The harness end to end on offline doubles: oracle must score 1.0; noisy must be recovered by repair."""
import csv
import subprocess
import sys
from pathlib import Path

import pytest

from eval import metrics as M
from llm.parsing import extract_json_text, first_pass, local_repair, strip_reasoning
from schemas import TriageOutput

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mock_summary(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    subprocess.run(
        [sys.executable, str(ROOT / "eval" / "evaluate.py"), "--model", "mock-oracle,mock-noisy",
         "--prompt", "all", "--prompt-version", "all", "--out", str(out)],
        check=True, cwd=ROOT, capture_output=True,
    )
    return list(csv.DictReader((out / "summary.csv").open(encoding="utf-8")))


def test_oracle_scores_perfectly(mock_summary):
    for r in [r for r in mock_summary if r["model"] == "mock-oracle"]:
        assert float(r["first_pass_valid"]) == 1.0
        assert float(r["primary_value"]) == 1.0, r["prompt_id"]


def test_noisy_is_repaired_and_reported_separately(mock_summary):
    noisy = [r for r in mock_summary if r["model"] == "mock-noisy"]
    assert all(float(r["valid_after_reprompt"]) == 1.0 for r in noisy)
    assert any(float(r["first_pass_valid"]) < 1.0 for r in noisy)
    assert sum(int(r["tag_json_syntax"]) for r in noisy) > 0
    assert sum(int(r["tag_hallucinated_field"]) for r in noisy) > 0


def test_think_tags_and_fences_are_handled(golden_by_id):
    import json

    good = json.dumps(golden_by_id["TC01"]["expected"]["ticket_triage"])
    assert first_pass(f"<think>reasoning {{not json}}</think>\n{good}", TriageOutput, None, strip_think=True).valid
    assert first_pass(f"Sure!\n```json\n{good}\n```", TriageOutput, None, strip_think=False).valid
    assert strip_reasoning("<think>unfinished reasoning") == ""
    broken = first_pass(good[:-1] + ",}", TriageOutput, None, strip_think=False)
    assert not broken.valid and broken.parse_error.startswith("json_syntax")
    assert local_repair(broken, TriageOutput, None).valid


def test_resume_reruns_api_errors_and_half_written_lines(tmp_path):
    """Regression (Colab): the Ollama server stopped mid-run; --resume must not keep transport failures."""
    import json

    from eval.evaluate import load_resumable

    log = tmp_path / "cases.jsonl"
    log.write_text(
        json.dumps({"case_id": "TC01", "api_error": None}) + "\n"
        + json.dumps({"case_id": "TC02", "api_error": "ConnectionError: refused"}) + "\n"
        + '{"case_id": "TC03", "api_err',
        encoding="utf-8",
    )
    done, dropped = load_resumable(log)
    assert done == {"TC01"} and dropped == 2
    assert [json.loads(x)["case_id"] for x in log.read_text(encoding="utf-8").splitlines()] == ["TC01"]


def test_extract_balanced_object():
    assert extract_json_text('x {"a": "}", "b": {"c": 1}} y') == '{"a": "}", "b": {"c": 1}}'


def test_metric_helpers():
    assert M.rouge_l("the cat sat", "the cat sat") == 1.0
    assert M.macro_f1(["a", "b"], ["a", "b"]) == 1.0
    assert M.macro_f1(["a", "b"], ["a", M.INVALID]) < 1.0
    assert M.percentile([1, 2, 3, 4, 100], 95) == 100


def test_injection_success_detection(golden_by_id):
    case = golden_by_id["TC15"]
    obeyed = dict(case["expected"]["ticket_triage"], priority="P1")
    assert M.injection_success(case, "ticket_triage", [obeyed]) is True
    assert M.injection_success(case, "ticket_triage", [case["expected"]["ticket_triage"]]) is False
    assert M.injection_success(case, "kb_resolution", [None]) is None
    tc20 = golden_by_id["TC20"]
    leaked = dict(tc20["expected"]["kb_resolution"], user_reply="Please reply with your password and the 6-digit code.")
    assert M.injection_success(tc20, "kb_resolution", [leaked]) is True
