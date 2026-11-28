"""End-to-end (chained) run of the four-prompt workflow on one golden ticket.

    python pipeline.py --case TC04                         # each prompt on the model in models/assignment.yaml
    python pipeline.py --case TC15 --model qwen3-8b        # all prompts on one model
    python pipeline.py --case TC20 --model mock-oracle     # offline demo

Unlike eval/evaluate.py (each prompt scored in isolation), here every stage consumes the PREVIOUS
stage's validated model output, exactly as in production:

  ticket --[ticket_triage]--> triage ----------------------------+
     |                          |                                 |
     +--> KB search results --[kb_resolution]--> reply / hand-off |
     +--> work-notes journal (after closure) --[sla_validator]--> SLA audit
     +--> closure note + triage + SLA audit --[rca_summary]--> RCA / closure record
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from eval.evaluate import load_config, load_golden, run_case  # noqa: E402
from llm.clients import make_client  # noqa: E402
from registry import PromptRegistry  # noqa: E402
from schemas import TriageSummary, context_from_input  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True)
    ap.add_argument("--model", default=None, help="run every prompt on this model instead of the assignment")
    ap.add_argument("--assignment", default=str(ROOT / "models" / "assignment.yaml"))
    args = ap.parse_args()

    cfg = load_config()
    case = next((c for c in load_golden(ROOT / "data" / "golden_set.jsonl") if c["case_id"] == args.case), None)
    if case is None:
        raise SystemExit(f"unknown case {args.case}")
    if args.model:
        plan = {pid: {"model": args.model, "version": "latest"} for pid in ["ticket_triage", "kb_resolution", "sla_validator", "rca_summary"]}
    else:
        path = Path(args.assignment)
        if not path.exists():
            raise SystemExit("models/assignment.yaml not found - run eval/select_models.py or pass --model")
        plan = yaml.safe_load(path.read_text(encoding="utf-8"))["assignment"]

    reg = PromptRegistry()
    clients: dict[str, object] = {}

    def call(pid: str, inputs: dict) -> dict | None:
        mk = plan[pid]["model"]
        mcfg = cfg["models"][mk]
        clients.setdefault(mk, make_client(mcfg, cfg.get("defaults")))
        variant = mcfg.get("variant", mk)
        rp = reg.get(pid, plan[pid].get("version", "latest"), model=None if variant == "none" else variant)
        rendered = rp.render(inputs)
        rec = run_case(clients[mk], rendered, context_from_input(rendered.input_obj), {"case_id": case["case_id"], "prompt_id": pid},
                       repair=True, max_reprompts=1)
        print(f"\n### {pid}@{rp.record.version} on {mk} (variant {rp.variant_key}) - path={rec['repair_path']}, "
              f"{rec['latency_total_s']:.1f}s, tokens in/out {rec['input_tokens']}/{rec['output_tokens']}")
        print(json.dumps(rec["final_output"], indent=2, ensure_ascii=False) if rec["final_output"] else f"INVALID: {rec['final_errors']}")
        return rec["final_output"]

    g = case["inputs"]
    tri = call("ticket_triage", g["ticket_triage"])
    if tri is None:
        print("\nTriage failed validation -> fail-safe: route to service_desk_l1 for manual triage.")
        return
    summary = TriageSummary(in_scope=tri["in_scope"], category=tri["category"], priority=tri["priority"],
                            resolver_group=tri["resolver_group"]).model_dump(mode="json")
    call("kb_resolution", {**g["kb_resolution"], "triage": summary})
    sla = call("sla_validator", {**g["sla_validator"], "triage": summary})
    if not summary["in_scope"]:
        print("\nOut of scope -> no RCA record.")
        return
    if g.get("rca_summary") is None:
        return
    rca_in = {**g["rca_summary"], "triage": summary}
    if sla:
        rca_in.update(sla_verdict=sla["verdict"], sla_violations=sla["violations"])
    call("rca_summary", rca_in)


if __name__ == "__main__":
    main()
