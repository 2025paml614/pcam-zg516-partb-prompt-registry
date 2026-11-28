from collections import Counter
from datetime import datetime

from data import build_golden
from data.build_golden import check
from data.sla_engine import compute_sla


def test_size_and_edge_coverage(golden):
    assert len(golden) >= 20
    edges = [c for c in golden if c["edge_type"]]
    assert len(edges) >= 4
    assert {"prompt_injection", "out_of_scope", "ambiguous", "missing_fields", "long_input"} <= {c["edge_type"] for c in edges}


def test_every_case_valid_against_schemas():
    records = check(build_golden.OUT)
    assert len(records) >= 20


def test_sla_truth_is_reproducible_from_labels(golden):
    for c in golden:
        tri = c["expected"]["ticket_triage"]
        created = datetime.fromisoformat(c["inputs"]["ticket_triage"]["ticket"]["created_at"])
        again = compute_sla(c["labels"]["journal_events"], tri["priority"], tri["category"], created)
        assert again == c["expected"]["sla_validator"], c["case_id"]


def test_balanced_decisions(golden):
    answerable = Counter(c["expected"]["kb_resolution"]["answerable"] for c in golden)
    verdicts = Counter(c["expected"]["sla_validator"]["verdict"] for c in golden)
    assert answerable[True] >= 8 and answerable[False] >= 8
    assert verdicts["non_compliant"] >= 5


def test_few_shots_do_not_leak_golden_cases(registry, golden):
    golden_tickets = {c["inputs"]["ticket_triage"]["ticket"]["ticket_id"] for c in golden}
    golden_text = {c["inputs"]["ticket_triage"]["ticket"]["description"][:60] for c in golden}
    for pid in registry.ids():
        for ver in registry.versions(pid):
            for ex in registry.record(pid, ver).few_shots:
                t = ex.input["ticket"]
                assert t["ticket_id"] not in golden_tickets, (pid, ver, ex.name)
                assert t["description"][:60] not in golden_text, (pid, ver, ex.name)
                for art in ex.input.get("kb_articles", []):
                    assert art["kb_id"] not in {"KB-0101", "KB-0102", "KB-0103", "KB-0104", "KB-0105", "KB-0106",
                                                "KB-0107", "KB-0108", "KB-0109", "KB-0110", "KB-0111", "KB-0112",
                                                "KB-0113", "KB-0199"}
