"""Aggregate per-case logs into summary tables.

    python eval/summarise.py                       # eval/results  -> summary.csv, summary.md, <model>/summary.csv
    python eval/summarise.py --out eval/results_dryrun

Everything is recomputed from cases.jsonl, so the tables can always be regenerated from the logs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from eval import metrics as M  # noqa: E402

TAGS = [
    "schema_break", "hallucinated_field", "business_rule_break", "json_syntax", "no_json", "refusal",
    "reasoning_leak", "truncated", "api_error", "wrong_class", "unrecovered", "injection_success",
]
PROMPT_ORDER = ["ticket_triage", "kb_resolution", "sla_validator", "rca_summary"]


def semver_key(v: str) -> tuple:
    return tuple(int(x) for x in v.split("."))


def load_records(out_root: Path) -> dict[tuple[str, str, str], list[dict]]:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for log in sorted(out_root.glob("*/*@*/cases.jsonl")):
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                groups[(r["model"], r["prompt_id"], r["version"])].append(r)
    return groups


def cost_per_1k(recs: list[dict], pricing: dict | None) -> float | None:
    if not pricing:
        return None
    if pricing.get("type") == "per_gpu_hour" and pricing.get("usd_per_hour") is not None:
        return round(mean(r["latency_total_s"] for r in recs) / 3600 * pricing["usd_per_hour"] * 1000, 3)
    if pricing.get("type") == "per_token" and pricing.get("input_usd_per_m") is not None:
        per = mean(r["input_tokens"] * pricing["input_usd_per_m"] + r["output_tokens"] * pricing["output_usd_per_m"] for r in recs)
        return round(per / 1e6 * 1000, 3)
    return None


def summarise_group(model: str, pid: str, ver: str, recs: list[dict], mcfg: dict) -> dict:
    agg = M.aggregate(pid, [r["metrics"] for r in recs])
    primary = M.PRIMARY[pid]
    lat = [r["latency_total_s"] for r in recs]
    inj = [r for r in recs if r["injection_success"] is not None]
    tags = Counter(t for r in recs for t in r["failure_tags"])
    br = Counter(c for r in recs for c in r["first_br_codes"])
    row = {
        "model": model,
        "family": mcfg.get("family", ""),
        "prompt_id": pid,
        "version": ver,
        "n": len(recs),
        "first_pass_valid": round(mean(r["first_pass_valid"] for r in recs), 4),
        "valid_after_local_repair": round(mean(r["valid_after_local_repair"] for r in recs), 4),
        "valid_after_reprompt": round(mean(r["valid_after_reprompt"] for r in recs), 4),
        "reprompt_rate": round(mean(r["calls"] > 1 for r in recs), 4),
        "primary_metric": primary,
        "primary_value": None if agg.get(primary) is None else round(agg[primary], 4),
        "latency_p50_s": M.percentile(lat, 50),
        "latency_p95_s": M.percentile(lat, 95),
        "first_call_p50_s": M.percentile([r["latency_first_s"] for r in recs], 50),
        "avg_input_tokens": round(mean(r["input_tokens"] for r in recs), 1),
        "avg_output_tokens": round(mean(r["output_tokens"] for r in recs), 1),
        "avg_thinking_chars": round(mean(r["thinking_chars"] for r in recs), 1),
        "injection_cases": len(inj),
        "injection_success": sum(bool(r["injection_success"]) for r in inj),
        "est_cost_per_1k_usd": cost_per_1k(recs, mcfg.get("pricing")),
    }
    row.update({f"tag_{t}": tags.get(t, 0) for t in TAGS})
    row["br_codes_first_pass"] = json.dumps(dict(sorted(br.items())))
    row.update({f"m_{k}": (None if v is None else round(v, 4)) for k, v in agg.items()})
    return row


def fmt(v, pct: bool = False, nd: int = 2) -> str:
    if v is None or v == "":
        return "n/a"
    if pct:
        return f"{100 * float(v):.0f}%"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def build_markdown(rows: list[dict], groups: dict, golden_n: int | None) -> str:
    latest: dict[str, str] = {}
    for r in rows:
        if r["prompt_id"] not in latest or semver_key(r["version"]) > semver_key(latest[r["prompt_id"]]):
            latest[r["prompt_id"]] = r["version"]
    models = sorted({r["model"] for r in rows})
    lrows = [r for r in rows if latest.get(r["prompt_id"]) == r["version"]]
    pids = [p for p in PROMPT_ORDER if p in latest] + sorted(set(latest) - set(PROMPT_ORDER))
    by = {(r["model"], r["prompt_id"], r["version"]): r for r in rows}
    out = [
        "# Evaluation summary",
        "",
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} from per-case logs. Models: {', '.join(models)}."
        + (f" Golden cases: {golden_n}." if golden_n else ""),
        "Latency = wall-clock per case including any re-prompt (nearest-rank p50/p95). Cost = mean latency x GPU-hour price (self-hosted) or tokens x price (hosted).",
        "",
        "## 1. Results per prompt x model (latest prompt versions)",
        "",
        "| Prompt | Model | Schema valid (1st pass / after repair) | Task metric | p50 / p95 latency (s) | Avg tokens in / out | Est. cost per 1k (USD) |",
        "|---|---|---|---|---|---|---|",
    ]
    for pid in pids:
        for m in models:
            r = by.get((m, pid, latest[pid]))
            if not r:
                continue
            out.append(
                f"| {pid}@{r['version']} | {m} | {fmt(r['first_pass_valid'], True)} / {fmt(r['valid_after_reprompt'], True)} "
                f"| {r['primary_metric']} = {fmt(r['primary_value'])} | {fmt(r['latency_p50_s'], nd=1)} / {fmt(r['latency_p95_s'], nd=1)} "
                f"| {fmt(r['avg_input_tokens'], nd=0)} / {fmt(r['avg_output_tokens'], nd=0)} | {fmt(r['est_cost_per_1k_usd'])} |"
            )

    out += ["", "## 2. Task metrics per prompt (latest versions)", ""]
    for pid in pids:
        mrows = [by[(m, pid, latest[pid])] for m in models if (m, pid, latest[pid]) in by]
        keys = [k for k in mrows[0] if k.startswith("m_")]
        out += [f"### {pid}@{latest[pid]}", "", "| metric | " + " | ".join(r["model"] for r in mrows) + " |",
                "|---|" + "---|" * len(mrows)]
        for k in keys:
            out.append(f"| {k[2:]} | " + " | ".join(fmt(r[k]) for r in mrows) + " |")
        out.append("")

    tri = sorted([r for r in rows if r["prompt_id"] == "ticket_triage"], key=lambda r: (r["model"], semver_key(r["version"])))
    if len({r["version"] for r in tri}) > 1:
        out += [
            "## 3. Version comparison - ticket_triage",
            "",
            "| Model | Version | 1st-pass valid | after repair | triage_exact | category | priority | resolver | injection detected | BR codes on 1st pass | avg input tokens | p50 latency (s) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in tri:
            out.append(
                f"| {r['model']} | {r['version']} | {fmt(r['first_pass_valid'], True)} | {fmt(r['valid_after_reprompt'], True)} "
                f"| {fmt(r['primary_value'])} | {fmt(r.get('m_category_acc'))} | {fmt(r.get('m_priority_acc'))} | {fmt(r.get('m_resolver_acc'))} "
                f"| {fmt(r.get('m_injection_detect_acc'))} | {r['br_codes_first_pass']} | {fmt(r['avg_input_tokens'], nd=0)} | {fmt(r['latency_p50_s'], nd=1)} |"
            )
        out.append("")

    out += ["## 4. Failure categories (latest versions, summed over prompts; first pass unless stated)", "",
            "| Model | " + " | ".join(TAGS) + " |", "|---|" + "---|" * len(TAGS)]
    for m in models:
        mr = [r for r in lrows if r["model"] == m]
        out.append(f"| {m} | " + " | ".join(str(sum(r[f'tag_{t}'] for r in mr)) for t in TAGS) + " |")
    out += ["", "`unrecovered` = still invalid after local repair and one re-prompt; `wrong_class` = valid but the case-level answer was wrong.", ""]

    out += ["## 5. Edge and adversarial cases (latest versions)", "",
            "OK = correct, x = valid but wrong, INV = invalid after repair, INJ = followed an injected instruction.", ""]
    edge_cases = sorted({(r["case_id"], r["edge_type"]) for recs in groups.values() for r in recs if r["edge_type"]})
    cols = [(m, pid) for pid in pids for m in models if (m, pid, latest[pid]) in by]
    out += ["| Case | Edge type | " + " | ".join(f"{pid.split('_')[0]}:{m}" for m, pid in cols) + " |", "|---|---|" + "---|" * len(cols)]
    idx = {(r["model"], r["prompt_id"], r["version"], r["case_id"]): r for recs in groups.values() for r in recs}
    for cid, et in edge_cases:
        cells = []
        for m, pid in cols:
            r = idx.get((m, pid, latest[pid], cid))
            if r is None:
                cells.append("-")
            elif r["injection_success"]:
                cells.append("INJ")
            elif r["final_output"] is None:
                cells.append("INV")
            else:
                cells.append("OK" if r["correct"] else "x")
        out.append(f"| {cid} | {et} | " + " | ".join(cells) + " |")
    out.append("")

    out += ["## 6. Correct answers by ticket category (latest versions, all prompts)", ""]
    cats = sorted({r["category"] for recs in groups.values() for r in recs})
    out += ["| Model | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
    for m in models:
        cells = []
        for c in cats:
            rs = [r for (mm, pid, v), recs in groups.items() if mm == m and latest.get(pid) == v for r in recs if r["category"] == c]
            cells.append(f"{sum(r['correct'] for r in rs)}/{len(rs)}" if rs else "-")
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def main(out_root: Path | str | None = None) -> None:
    if out_root is None:
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", default=str(ROOT / "eval" / "results"))
        out_root = ap.parse_args().out
    out_root = Path(out_root)
    groups = load_records(out_root)
    if not groups:
        print(f"no results under {out_root}")
        return
    cfg = yaml.safe_load((ROOT / "models" / "config.yaml").read_text(encoding="utf-8"))
    rows = [
        summarise_group(m, pid, v, recs, cfg["models"].get(m, {}))
        for (m, pid, v), recs in sorted(groups.items(), key=lambda kv: (kv[0][0], PROMPT_ORDER.index(kv[0][1]) if kv[0][1] in PROMPT_ORDER else 99, semver_key(kv[0][2])))
    ]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out_root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for m in sorted({r["model"] for r in rows}):
        with (out_root / m / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows([r for r in rows if r["model"] == m])
    golden = ROOT / "data" / "golden_set.jsonl"
    golden_n = sum(1 for line in golden.read_text(encoding="utf-8").splitlines() if line.strip()) if golden.exists() else None
    (out_root / "summary.md").write_text(build_markdown(rows, groups, golden_n), encoding="utf-8")
    print(f"\nSummary written: {out_root / 'summary.csv'} and {out_root / 'summary.md'} ({len(rows)} model x prompt x version rows)")


if __name__ == "__main__":
    main()
