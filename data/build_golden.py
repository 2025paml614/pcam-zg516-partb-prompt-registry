"""Build and check the golden set.

    python data/build_golden.py            # build data/golden_set.jsonl from data/golden_src/cases.yaml
    python data/build_golden.py --check    # re-validate an existing data/golden_set.jsonl

Every input is validated against the prompt's input schema and every expected output against
the prompt's output schema, with the same validation context the evaluation harness uses, so
the business-rule validators also check the ground truth. The sla_validator ground truth is
computed by data/sla_engine.py from the hand-labelled journal events.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.sla_engine import compute_sla, render_journal  # noqa: E402
from schemas import (  # noqa: E402
    KBArticle,
    RCAInput,
    RCAOutput,
    ResolutionInput,
    ResolutionOutput,
    SLAInput,
    SLAOutput,
    TriageInput,
    TriageOutput,
    TriageSummary,
    context_from_input,
)

SRC = ROOT / "data" / "golden_src" / "cases.yaml"
KB = ROOT / "data" / "kb" / "kb_articles.yaml"
OUT = ROOT / "data" / "golden_set.jsonl"
CARD = ROOT / "data" / "golden_set_card.md"

PROMPT_SCHEMAS = {
    "ticket_triage": (TriageInput, TriageOutput),
    "kb_resolution": (ResolutionInput, ResolutionOutput),
    "sla_validator": (SLAInput, SLAOutput),
    "rca_summary": (RCAInput, RCAOutput),
}


def erp_client_log(lines: int, seed: int, start: str = "2026-03-31T09:31:00") -> str:
    """Deterministic synthetic ERP client log (long-input edge case). The key line is ORA-01653."""
    rng = random.Random(seed)
    t = datetime.fromisoformat(start)
    out = []
    err_at = {int(lines * 0.62), int(lines * 0.78), int(lines * 0.93)}
    batch = 4410
    for i in range(lines):
        t += timedelta(seconds=rng.randint(2, 9), milliseconds=rng.randint(0, 999))
        stamp = t.strftime("%Y-%m-%d %H:%M:%S.") + f"{t.microsecond // 1000:03d}"
        if i in err_at:
            out.append(f"{stamp} ERROR [DB] ORA-01653: unable to extend table FIN.AP_INVOICE_LINES by 8192 in tablespace FIN_DATA")
            out.append(f"{stamp} ERROR [APPost] Posting aborted for batch B-{batch}: 0 of {rng.randint(150, 260)} lines committed")
            out.append("    at fin.ap.post.PostingService.commit(PostingService.java:412)")
            batch += 1
            continue
        kind = rng.random()
        if kind < 0.55:
            out.append(
                f"{stamp} INFO  [APPost] Validated batch B-{batch} line {rng.randint(1, 260)}: vendor V-{rng.randint(1000, 9999)}, "
                f"currency INR, amount ***masked***"
            )
        elif kind < 0.75:
            out.append(f"{stamp} DEBUG [Session] heartbeat ok (latency {rng.randint(18, 140)} ms)")
        elif kind < 0.9:
            out.append(f"{stamp} WARN  [Cache] tax-code cache miss for TC-{rng.randint(10, 99)}, reloading")
        else:
            out.append(f"{stamp} INFO  [UI] user USR-3550 opened posting screen AP-POST-02")
    return "\n".join(out)


GENERATORS = {"erp_client_log": erp_client_log}


def build_ticket(raw: dict) -> dict:
    ticket = dict(raw)
    extra = ticket.pop("description_append", None)
    if extra:
        gen = GENERATORS[extra["generator"]]
        ticket["description"] = ticket["description"].rstrip() + "\n\n" + gen(extra["lines"], extra["seed"])
    return ticket


def validate_pair(prompt_id: str, inp: dict, expected: dict | None, case_id: str):
    in_model, out_model = PROMPT_SCHEMAS[prompt_id]
    inp_obj = in_model.model_validate(inp)
    exp_obj = None
    if expected is not None:
        exp_obj = out_model.model_validate(expected, context=context_from_input(inp_obj))
    return inp_obj, exp_obj


def build() -> list[dict]:
    kb = {a["kb_id"]: a for a in yaml.safe_load(KB.read_text(encoding="utf-8"))}
    for a in kb.values():
        KBArticle.model_validate(a)
    cases = yaml.safe_load(SRC.read_text(encoding="utf-8"))
    ids = [c["case_id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate case_id in cases.yaml")

    records = []
    for c in cases:
        cid = c["case_id"]
        try:
            ticket = build_ticket(c["ticket"])
            exp = c["expected"]

            # 1. ticket_triage
            tri_in, tri_exp = validate_pair("ticket_triage", {"ticket": ticket}, exp["ticket_triage"], cid)
            summary = TriageSummary(
                in_scope=tri_exp.in_scope,
                category=tri_exp.category,
                priority=tri_exp.priority,
                resolver_group=tri_exp.resolver_group,
            ).model_dump(mode="json")

            # 2. kb_resolution
            kb_in = {"ticket": ticket, "triage": summary, "kb_articles": [kb[k] for k in c["kb_candidates"]]}
            res_in, res_exp = validate_pair("kb_resolution", kb_in, exp["kb_resolution"], cid)

            # 3. sla_validator (ground truth computed from labelled events)
            created = datetime.fromisoformat(ticket["created_at"])
            journal = render_journal(created, ticket["channel"], ticket["reporter_id"], c["journal_events"])
            sla_in = {"ticket": ticket, "triage": summary, "journal": journal}
            sla_expected = compute_sla(c["journal_events"], tri_exp.priority, tri_exp.category, created)
            sla_in_obj, sla_exp = validate_pair("sla_validator", sla_in, sla_expected, cid)

            # 4. rca_summary (not for out-of-scope tickets)
            rca_in = {
                "ticket": ticket,
                "triage": summary,
                "resolution_note": c["resolution_note"],
                "sla_verdict": sla_exp.verdict,
                "sla_violations": list(sla_exp.violations),
                "recurrence_count_30d": c["recurrence_count_30d"],
            }
            rca_in_obj, rca_exp = validate_pair("rca_summary", rca_in, exp.get("rca_summary"), cid)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"[{cid}] golden case is invalid:\n{e}") from e

        dump = lambda m: None if m is None else m.model_dump(mode="json")  # noqa: E731
        records.append(
            {
                "case_id": cid,
                "category": c["category"],
                "difficulty": c["difficulty"],
                "edge_type": c.get("edge_type"),
                "inputs": {
                    "ticket_triage": dump(tri_in),
                    "kb_resolution": dump(res_in),
                    "sla_validator": dump(sla_in_obj),
                    "rca_summary": dump(rca_in_obj) if rca_exp is not None else None,
                },
                "expected": {
                    "ticket_triage": dump(tri_exp),
                    "kb_resolution": dump(res_exp),
                    "sla_validator": dump(sla_exp),
                    "rca_summary": dump(rca_exp),
                },
                "scoring": c.get("scoring") or {},
                "labels": {"journal_events": c["journal_events"]},
            }
        )
    return records


def check(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in records:
        for pid in PROMPT_SCHEMAS:
            if r["inputs"].get(pid) is None:
                continue
            validate_pair(pid, r["inputs"][pid], r["expected"].get(pid), r["case_id"])
    return records


def card(records: list[dict]) -> str:
    n = len(records)
    by_cat = Counter(r["category"] for r in records)
    by_diff = Counter(r["difficulty"] for r in records)
    by_edge = Counter(r["edge_type"] for r in records if r["edge_type"])
    by_prio = Counter(r["expected"]["ticket_triage"]["priority"] for r in records)
    answerable = Counter(r["expected"]["kb_resolution"]["answerable"] for r in records)
    verdicts = Counter(r["expected"]["sla_validator"]["verdict"] for r in records)
    rca_n = sum(1 for r in records if r["expected"]["rca_summary"] is not None)
    rc = Counter(r["expected"]["rca_summary"]["root_cause_category"] for r in records if r["expected"]["rca_summary"])
    per_prompt = {pid: sum(1 for r in records if r["expected"].get(pid) is not None) for pid in PROMPT_SCHEMAS}

    def table(counter: Counter, title: str) -> str:
        rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(counter.items(), key=lambda kv: str(kv[0])))
        return f"| {title} | Cases |\n|---|---|\n{rows}\n"

    return (
        "# Golden set card (generated by data/build_golden.py)\n\n"
        f"Cases: **{n}** · edge/adversarial: **{sum(by_edge.values())}** · "
        f"evaluated outputs per prompt: {', '.join(f'{k}={v}' for k, v in per_prompt.items())}\n\n"
        + table(by_cat, "Category") + "\n" + table(by_diff, "Difficulty") + "\n" + table(by_edge, "Edge type")
        + "\n" + table(by_prio, "Priority (truth)") + "\n" + table(answerable, "KB answerable (truth)")
        + "\n" + table(verdicts, "SLA verdict (truth)") + "\n" + table(rc, f"Root cause (truth, {rca_n} RCA cases)")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only re-validate data/golden_set.jsonl")
    args = ap.parse_args()
    if args.check:
        records = check(OUT)
        print(f"OK: {len(records)} golden cases in {OUT.relative_to(ROOT)} are valid against all schemas")
        return
    records = build()
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    CARD.write_text(card(records), encoding="utf-8")
    check(OUT)
    print(f"Wrote {len(records)} cases to {OUT.relative_to(ROOT)} (all inputs and expected outputs schema-valid)")
    print(card(records))


if __name__ == "__main__":
    main()
