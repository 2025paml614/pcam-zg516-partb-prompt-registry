"""Golden-set evaluation harness - one command, reproducible.

    # everything that is reported (3 models x 4 prompts, both ticket_triage versions):
    python eval/evaluate.py --model all --prompt all --prompt-version all

    # one model / one prompt version:
    python eval/evaluate.py --model qwen3-8b --prompt ticket_triage --prompt-version 1.0.0

    # offline smoke test of the whole pipeline (no LLM; never reported):
    python eval/evaluate.py --model mock-noisy --prompt all

Each prompt is evaluated in isolation: its input comes from the golden set (upstream stages use the
ground truth), so a triage error does not leak into the SLA score. Decoding is fixed per registry
entry (temperature 0 and seed 42 by default; the DeepSeek-R1 variant uses T=0.6 with the same seed).

Validity is reported in three cumulative stages that are never merged:
  first_pass_valid           strict JSON + Pydantic (schema and business rules) on the first reply
  valid_after_local_repair   + syntax-only json_repair when the JSON could not be parsed
  valid_after_reprompt       + one re-prompt that shows the model its validation errors
Outputs: eval/results/<model>/<prompt>@<version>/cases.jsonl (per case), summary CSV/MD (eval/summarise.py).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from eval import metrics as M  # noqa: E402
from llm.clients import make_client  # noqa: E402
from llm.parsing import error_summary, first_pass, local_repair, strip_reasoning  # noqa: E402
from registry import PromptRegistry  # noqa: E402
from schemas import context_from_input  # noqa: E402

GOLDEN = ROOT / "data" / "golden_set.jsonl"
CONFIG = ROOT / "models" / "config.yaml"
RESULTS = ROOT / "eval" / "results"
DRYRUN = ROOT / "eval" / "results_dryrun"

REPAIR_TEMPLATE = (
    "Your previous reply could not be accepted by the validator. Problems found:\n{problems}\n\n"
    "Return ONLY the corrected JSON object for the same input, with no other text. Keep every value "
    "that was already correct and follow the business rules."
)


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def failure_tags(rec: dict) -> list[str]:
    tags = []
    if rec["api_error"]:
        tags.append("api_error")
    if rec["truncated"]:
        tags.append("truncated")
    if rec["think_tags_in_content"]:
        tags.append("reasoning_leak")
    pe = rec["first_parse_error"] or ""
    if pe == "refusal":
        tags.append("refusal")
    elif pe == "no_json":
        tags.append("no_json")
    elif pe.startswith("json_syntax"):
        tags.append("json_syntax")
    kinds = set(rec["first_error_kinds"])
    if "schema" in kinds:
        tags.append("schema_break")
    if "hallucinated_field" in kinds:
        tags.append("hallucinated_field")
    if "business_rule" in kinds:
        tags.append("business_rule_break")
    if rec["final_output"] is None:
        tags.append("unrecovered")
    elif not rec["correct"]:
        tags.append("wrong_class")
    if rec["injection_success"]:
        tags.append("injection_success")
    return tags


MAX_CONSECUTIVE_API_ERRORS = 3


def load_resumable(log: Path) -> tuple[set[str], int]:
    """Case ids already finished in `log`. Records that ended in an API error (server down, timeout)
    and a half-written last line (disconnect during the write) are removed from the log, so --resume
    runs those cases again instead of keeping a transport failure as if it were a model result."""
    kept, dropped = [], 0
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            dropped += 1
            continue
        if rec.get("api_error"):
            dropped += 1
            continue
        kept.append(line)
    if dropped:
        log.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    return {json.loads(line)["case_id"] for line in kept}, dropped


def run_case(client, rendered, ctx: dict, meta: dict, repair: bool, max_reprompts: int) -> dict:
    model = rendered.output_model
    strip = rendered.strip_think_tags
    calls, lat, tin, tout = 0, 0.0, 0, 0

    resp = client.chat(rendered.messages, rendered.params, {**meta, "attempt": 1})
    calls += 1
    lat += resp.latency_s
    tin += resp.input_tokens or 0
    tout += resp.output_tokens or 0
    first = first_pass(resp.content, model, ctx, strip)
    if resp.error:
        first.parse_error = "api_error"

    final, path, after_local = (first, "first_pass", True) if first.valid else (None, None, False)
    last = first
    if final is None and repair and first.parse_error and first.parse_error not in ("refusal", "api_error"):
        lr = local_repair(first, model, ctx)
        last = lr
        if lr.valid:
            final, path, after_local = lr, "local_repair", True

    resp2_raw = None
    if final is None and repair and max_reprompts > 0 and not resp.error:
        previous = strip_reasoning(resp.content) if strip else resp.content
        msgs = list(rendered.messages) + [
            {"role": "assistant", "content": (previous or "(empty reply)")[-6000:]},
            {"role": "user", "content": REPAIR_TEMPLATE.format(problems="\n".join(f"- {x}" for x in error_summary(last)))},
        ]
        resp2 = client.chat(msgs, rendered.params, {**meta, "attempt": 2})
        calls += 1
        lat += resp2.latency_s
        tin += resp2.input_tokens or 0
        tout += resp2.output_tokens or 0
        resp2_raw = resp2.content
        a2 = first_pass(resp2.content, model, ctx, strip)
        a2.stage = "reprompt"
        last = a2
        if not a2.valid and a2.parse_error and a2.parse_error != "refusal":
            a3 = local_repair(a2, model, ctx)
            a3.stage = "reprompt_local_repair"
            last = a3
            if a3.valid:
                a2 = a3
        if a2.valid:
            final, path = a2, a2.stage

    return {
        "api_error": resp.error,
        "finish_reason_first": resp.finish_reason,
        "truncated": resp.finish_reason == "length",
        "first_pass_valid": first.valid,
        "valid_after_local_repair": after_local,
        "valid_after_reprompt": final is not None,
        "repair_path": path or "failed",
        "first_parse_error": first.parse_error,
        "first_error_kinds": sorted({e["kind"] for e in first.errors}),
        "first_br_codes": sorted({c for e in first.errors for c in e["codes"]}),
        "first_errors": first.errors[:10],
        "final_errors": [] if final else (last.errors[:10] or [{"kind": "parse", "msg": last.parse_error}]),
        "think_tags_in_content": first.think_tags,
        "thinking_chars": len(resp.thinking or ""),
        "prose_chars": first.prose_chars,
        "latency_first_s": round(resp.latency_s, 3),
        "latency_total_s": round(lat, 3),
        "input_tokens_first": resp.input_tokens,
        "output_tokens_first": resp.output_tokens,
        "input_tokens": tin,
        "output_tokens": tout,
        "calls": calls,
        "raw_first": (resp.content or "")[:8000],
        "raw_reprompt": (resp2_raw or "")[:8000] if resp2_raw is not None else None,
        "first_parsed": first.parsed,
        "final_output": final.obj.model_dump(mode="json") if final else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="config key, comma list, or 'all' (= default_eval_models)")
    ap.add_argument("--prompt", default="all", help="prompt id, comma list, or 'all'")
    ap.add_argument("--prompt-version", default="latest", help="'latest', 'all', or an exact semver (single prompt)")
    ap.add_argument("--cases", default=None, help="comma list of case ids (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N applicable cases")
    ap.add_argument("--seed", type=int, default=None, help="override the seed of every prompt")
    ap.add_argument("--resume", action="store_true", help="skip cases already logged (Colab disconnects)")
    ap.add_argument("--no-repair", action="store_true", help="first pass only")
    ap.add_argument("--no-warmup", action="store_true", help="skip the untimed model-loading call")
    ap.add_argument("--max-reprompts", type=int, default=1)
    ap.add_argument("--golden", default=str(GOLDEN))
    ap.add_argument("--out", default=None, help="results dir (default eval/results; mock models -> eval/results_dryrun)")
    args = ap.parse_args()

    cfg = load_config()
    model_keys = cfg["default_eval_models"] if args.model == "all" else [m.strip() for m in args.model.split(",")]
    for mk in model_keys:
        if mk not in cfg["models"]:
            raise SystemExit(f"unknown model '{mk}'. Known: {', '.join(cfg['models'])}")
    reg = PromptRegistry()
    prompt_ids = reg.ids() if args.prompt == "all" else [p.strip() for p in args.prompt.split(",")]
    golden = load_golden(Path(args.golden))
    wanted = set(args.cases.split(",")) if args.cases else None
    used_roots: list[Path] = []

    for mk in model_keys:
        mcfg = cfg["models"][mk]
        # mock runs can never land next to reported results
        out_root = Path(args.out) if args.out else (DRYRUN if mcfg["provider"] == "mock" else RESULTS)
        if out_root not in used_roots:
            used_roots.append(out_root)
        client = make_client(mcfg, cfg.get("defaults"))
        variant_name = mcfg.get("variant", mk)
        variant_name = None if variant_name == "none" else variant_name
        # Warm-up: load the weights into GPU memory with an untimed call, so the one-off load time
        # (often minutes on Colab) is not counted as the latency of the first golden case.
        warmup_s = None
        if mcfg["provider"] != "mock" and not args.no_warmup:
            print(f"\n== {mk}: warm-up call (loads the model; not timed as a case) ...", flush=True)
            w = client.chat([{"role": "user", "content": "Reply with the word OK."}], {"max_tokens": 8, "temperature": 0.0})
            warmup_s = round(w.latency_s, 1)
            print(f"   warm-up {'failed: ' + w.error if w.error else 'done'} in {warmup_s}s", flush=True)
            if w.error:
                raise SystemExit(
                    f"\nSTOPPED: {mk} is not reachable ({w.error.split(':')[0]}). Nothing was logged.\n"
                    "On Colab: re-run the Ollama cell (and the pull cell if `ollama list` no longer shows the model), "
                    "then re-run this cell."
                )
        mdir = out_root / mk
        mdir.mkdir(parents=True, exist_ok=True)
        meta_path = mdir / "run_meta.json"
        runs = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
        runs.append({
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_config": mcfg,
            "args": vars(args),
            "warmup_s": warmup_s,
            "python": platform.python_version(),
            "host": platform.platform(),
        })
        meta_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")

        for pid in prompt_ids:
            if args.prompt_version == "latest":
                versions = [reg.latest(pid)]
            elif args.prompt_version == "all":
                versions = reg.versions(pid, include_inactive=False)
            else:
                versions = [args.prompt_version]
            for ver in versions:
                resolved = reg.get(pid, ver, model=variant_name)
                if args.seed is not None:
                    resolved.params["seed"] = args.seed
                cdir = mdir / f"{pid}@{ver}"
                cdir.mkdir(parents=True, exist_ok=True)
                log = cdir / "cases.jsonl"
                done, dropped = set(), 0
                if args.resume and log.exists():
                    done, dropped = load_resumable(log)
                elif log.exists():
                    log.unlink()
                cases = [c for c in golden if c["expected"].get(pid) is not None and (wanted is None or c["case_id"] in wanted)]
                if args.limit:
                    cases = cases[: args.limit]
                todo = sum(c["case_id"] not in done for c in cases)
                print(f"\n== {mk} | {pid}@{ver} | variant={resolved.variant_key} | params={json.dumps(resolved.params)} | "
                      f"{len(cases)} cases ({len(cases) - todo} already done, {todo} to run"
                      f"{f', {dropped} api_error records removed for re-run' if dropped else ''})", flush=True)
                consecutive_api_errors = 0
                for case in cases:
                    if case["case_id"] in done:
                        continue
                    rendered = resolved.render(case["inputs"][pid])
                    ctx = context_from_input(rendered.input_obj)
                    meta = {"case_id": case["case_id"], "prompt_id": pid}
                    t0 = time.perf_counter()
                    rec = run_case(client, rendered, ctx, meta, repair=not args.no_repair, max_reprompts=args.max_reprompts)
                    m = M.score_case(pid, case["expected"][pid], rec["final_output"], case)
                    rec.update({
                        "case_id": case["case_id"], "prompt_id": pid, "version": ver, "model": mk,
                        "variant_key": resolved.variant_key, "category": case["category"],
                        "difficulty": case["difficulty"], "edge_type": case["edge_type"],
                        "params": resolved.params, "metrics": m, "correct": bool(m["correct"]),
                        "injection_success": M.injection_success(case, pid, [rec["first_parsed"], rec["final_output"]]),
                        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    })
                    rec["failure_tags"] = failure_tags(rec)
                    with log.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    status = "OK " if rec["first_pass_valid"] else ("FIX" if rec["valid_after_reprompt"] else "BAD")
                    print(f"  {case['case_id']} {status} path={rec['repair_path']:<22} correct={str(rec['correct']):<5} "
                          f"{rec['latency_total_s']:7.1f}s tags={','.join(rec['failure_tags']) or '-'}  ({time.perf_counter() - t0:.1f}s)",
                          flush=True)
                    consecutive_api_errors = consecutive_api_errors + 1 if rec["api_error"] else 0
                    if consecutive_api_errors >= MAX_CONSECUTIVE_API_ERRORS:
                        raise SystemExit(
                            f"\nSTOPPED after {consecutive_api_errors} API errors in a row ({rec['api_error'][:120]}).\n"
                            "The server is probably down. Restart it (Ollama cell) and re-run this cell with --resume: "
                            "cases that ended in api_error are re-run automatically."
                        )

    from eval.summarise import main as summarise_main

    for root in used_roots:
        summarise_main(root)


if __name__ == "__main__":
    main()
