"""Build report.pdf (<= 8 pages) from report/report.md plus the evaluation outputs.

    python report/build_report.py            # -> report/report_filled.md, report/report.html, report.pdf

<!-- AUTO:... --> markers are replaced with tables generated from token_counts.csv, data/golden_set.jsonl,
models/config.yaml, eval/results/summary.{csv,md} and models/assignment.yaml. Before results exist the
markers become "results pending" notes, so the draft can be built at any time. The PDF is printed with
headless Microsoft Edge or Google Chrome; the script then checks the page count and lists any remaining
[TO WRITE] placeholders.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import markdown  # noqa: E402
import yaml  # noqa: E402

RESULTS = ROOT / "eval" / "results"
ASSIGNMENT = ROOT / "models" / "assignment.yaml"
PENDING = "_Results pending - run the evaluation (README, step 3) and rebuild this report._"
KEY_METRICS = {
    "ticket_triage": ["triage_exact", "category_macro_f1", "priority_macro_f1", "resolver_macro_f1", "injection_detect_acc"],
    "kb_resolution": ["kb_exact", "correct_refusal_rate", "wrong_refusal_rate", "refusal_gap", "citation_f1_answerable"],
    "sla_validator": ["rule_status_acc", "verdict_acc", "violation_recall", "violation_precision", "resolution_within_5min"],
    "rca_summary": ["rca_rubric", "root_cause_acc", "problem_record_acc", "fact_recall", "rouge_l"],
}


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join("" if c is None else str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def summary_sections() -> dict[str, str]:
    path = RESULTS / "summary.md"
    if not path.exists():
        return {}
    secs, cur, buf = {}, None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if cur:
                secs[cur] = "\n".join(buf).strip()
            cur, buf = line[3:5].strip(" ."), []
        elif cur:
            buf.append(line)
    if cur:
        secs[cur] = "\n".join(buf).strip()
    return secs


def token_table() -> str:
    path = ROOT / "token_counts.csv"
    if not path.exists():
        return "_Run `python token_count.py` first._"
    from registry import PromptRegistry

    reg = PromptRegistry()
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    tcols = [c for c in rows[0] if c.startswith("total[")]
    body, totals = [], [0] * len(tcols)
    for r in rows:
        if r["counted"] != "True":
            continue
        rec = reg.record(r["prompt_id"])
        body.append([f"`{r['prompt_id']}`", rec.task_type, ", ".join(reg.versions(r["prompt_id"])),
                     *[r[c] for c in tcols], r["input_schema"], r["output_schema"]])
        totals = [t + int(r[c]) for t, c in zip(totals, tcols)]
    body.append(["**Total**", "", "", *[f"**{t:,}**" for t in totals], "", ""])
    sup = [r for r in rows if r["counted"] != "True"]
    note = ""
    if sup:
        note = " Superseded versions (not in the total): " + ", ".join(f"{r['prompt_id']}@{r['version']} = {r[tcols[0]]}" for r in sup) + "."
    names = [c[6:-1].split("/")[-1] for c in tcols]
    return md_table(["Prompt ID", "Role", "Versions", *[f"Tokens ({n})" for n in names], "Input schema", "Output schema"], body) + (
        f"\n\nStatic prompt tokens (system + instruction + rules + examples + contract, no runtime input), counted by `token_count.py`.{note}")


def golden_card() -> str:
    recs = [json.loads(line) for line in (ROOT / "data" / "golden_set.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    c = lambda key: ", ".join(f"{k} {v}" for k, v in sorted(Counter(key(r) for r in recs if key(r) is not None).items()))  # noqa: E731
    rows = [
        ["Ticket category", c(lambda r: r["category"])],
        ["Difficulty", c(lambda r: r["difficulty"])],
        ["Edge / adversarial", c(lambda r: r["edge_type"])],
        ["Priority (truth)", c(lambda r: r["expected"]["ticket_triage"]["priority"])],
        ["KB answerable (truth)", c(lambda r: str(r["expected"]["kb_resolution"]["answerable"]).lower())],
        ["SLA verdict (truth)", c(lambda r: r["expected"]["sla_validator"]["verdict"])],
        ["SLA rules breached", c(lambda r: None) or ", ".join(f"{k} {v}" for k, v in sorted(Counter(v for r in recs for v in r["expected"]["sla_validator"]["violations"]).items()))],
        ["Root cause (truth)", c(lambda r: r["expected"]["rca_summary"]["root_cause_category"] if r["expected"]["rca_summary"] else None)],
    ]
    return md_table(["Dimension", f"Composition (n = {len(recs)})"], rows)


def eval_setup() -> str:
    cfg = yaml.safe_load((ROOT / "models" / "config.yaml").read_text(encoding="utf-8"))
    from registry import PromptRegistry

    reg = PromptRegistry()
    rows = []
    used = cfg["default_eval_models"]
    res = RESULTS
    if res.exists():
        used = sorted({p.parent.name for p in res.glob("*/run_meta.json")}) or used
    for mk in used:
        m = cfg["models"].get(mk, {})
        rp = reg.get("ticket_triage", model=m.get("variant", mk))
        dec = f"T={rp.params.get('temperature')}, seed {rp.params.get('seed')}, think={rp.params.get('think', 'n/a')}"
        rows.append([mk, m.get("family"), m.get("size"), m.get("quantisation"), f"{m.get('provider')} / {m.get('hardware')}", m.get("licence"), dec])
    note = ("Context window num_ctx 8,192 (12,288 for DeepSeek-R1); temperature 0 except the DeepSeek-R1 variant; "
            "fixed seed 42; one re-prompt maximum; per-case logs in `eval/results/<model>/<prompt>@<version>/cases.jsonl`.")
    return md_table(["Model (config key)", "Family", "Size", "Quantisation", "Provider / hardware", "Licence", "Decoding (triage)"], rows) + "\n\n" + note


def task_metrics() -> str:
    path = RESULTS / "summary.csv"
    if not path.exists():
        return ""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    latest = {}
    for r in rows:
        v = tuple(int(x) for x in r["version"].split("."))
        if r["prompt_id"] not in latest or v > latest[r["prompt_id"]]:
            latest[r["prompt_id"]] = v
    rows = [r for r in rows if tuple(int(x) for x in r["version"].split(".")) == latest[r["prompt_id"]]]
    models = sorted({r["model"] for r in rows})
    body = []
    for pid, keys in KEY_METRICS.items():
        for k in keys:
            cells = []
            for m in models:
                r = next((r for r in rows if r["model"] == m and r["prompt_id"] == pid), None)
                v = r.get(f"m_{k}") if r else None
                cells.append(f"{float(v):.2f}" if v not in (None, "") else "n/a")
            body.append([pid if k == keys[0] else "", k, *cells])
    return "**Task metrics (secondary).**\n\n" + md_table(["Prompt", "Metric", *models], body)


def selection() -> str:
    path = ASSIGNMENT
    if not path.exists():
        return PENDING
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    rows = []
    for pid, a in doc["assignment"].items():
        rows.append([f"`{pid}`@{a['version']}", f"**{a['model']}**", f"{a['primary_metric']} {a['primary_value']:.2f}",
                     f"{a['first_pass_valid']:.0%} / {a['valid_after_repair']:.0%}", a["latency_p95_s"],
                     "yes" if a["passed_all_gates"] else "**no**", a.get("runner_up") or "-"])
    return md_table(["Prompt", "Assigned model", "Primary metric", "Valid 1st / repaired", "p95 (s)", "All gates", "Runner-up"], rows) + \
        "\n\nFull per-model gate results: `eval/results/model_selection.md`."


def fill(text: str) -> str:
    secs = summary_sections()
    fig = REPORT / "figures" / "quality_vs_latency.png"
    repl = {
        "token_table": token_table(),
        "golden_card": golden_card(),
        "eval_setup": eval_setup(),
        "results_table": secs.get("1", PENDING),
        "task_metrics": task_metrics(),
        "figure_quality_latency": "![Quality vs latency](figures/quality_vs_latency.png)" if fig.exists() and secs else "",
        "failure_table": secs.get("4", ""),
        "edge_table": secs.get("5", ""),
        "version_table": secs.get("3", PENDING),
        "selection": selection(),
    }
    for key, val in repl.items():
        text = text.replace(f"<!-- AUTO:{key} -->", val)
    return text


CSS = """
@page { size: A4; margin: 13mm 13mm 14mm 13mm; }
body { font-family: 'Segoe UI', Calibri, Arial, sans-serif; font-size: 9.2pt; line-height: 1.32; color: #111827; }
h1 { font-size: 14pt; margin: 0 0 4px; } h2 { font-size: 11.5pt; margin: 10px 0 4px; border-bottom: 1px solid #d1d5db; }
p { margin: 3px 0 5px; text-align: justify; } ul { margin: 2px 0 4px 16px; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 4px 0 6px; font-size: 7.4pt; page-break-inside: avoid; }
th, td { border: 1px solid #d1d5db; padding: 1.5px 4px; vertical-align: top; } th { background: #f3f4f6; text-align: left; }
td:first-child { white-space: nowrap; }
code { font-family: Consolas, monospace; font-size: 8pt; background: #f3f4f6; padding: 0 2px; }
img { display: block; max-width: 100%; margin: 4px auto; } img[alt='Quality vs latency'] { max-width: 62%; }
em { color: #374151; }
"""


def find_browser() -> str | None:
    cands = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in cands:
        if Path(c).exists():
            return c
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        if shutil.which(name):
            return shutil.which(name)
    return None


def main() -> None:
    global RESULTS, ASSIGNMENT
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview-dryrun", action="store_true",
                    help="layout check with mock results -> report/preview_dryrun.pdf (never the submission)")
    args = ap.parse_args()
    preview = args.preview_dryrun
    if preview:
        RESULTS = ROOT / "eval" / "results_dryrun"
        ASSIGNMENT = RESULTS / "assignment_preview.yaml"
        subprocess.run([sys.executable, str(ROOT / "eval" / "select_models.py"), "--results", str(RESULTS),
                        "--out", str(ASSIGNMENT)], check=True, capture_output=True)
    stale = REPORT / "figures" / "quality_vs_latency.png"
    if stale.exists():
        stale.unlink()  # never reuse a chart from another run (e.g. a dry-run preview)
    subprocess.run([sys.executable, str(REPORT / "make_figures.py"), str(RESULTS)], check=True, capture_output=True)
    filled = fill((REPORT / "report.md").read_text(encoding="utf-8"))
    if preview:
        filled = "**DRY-RUN LAYOUT PREVIEW - tables contain MOCK data and must not be submitted.**\n\n" + filled
    stem = "preview_dryrun" if preview else "report"
    (REPORT / f"{stem}_filled.md").write_text(filled, encoding="utf-8")
    body = markdown.markdown(filled, extensions=["tables", "attr_list", "sane_lists"])
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>Part B report</title><style>{CSS}</style></head><body>{body}</body></html>"
    html_path = REPORT / f"{stem}.html"
    html_path.write_text(html, encoding="utf-8")
    pdf = REPORT / "preview_dryrun.pdf" if preview else ROOT / "report.pdf"
    browser = find_browser()
    if browser is None:
        print(f"No Edge/Chrome found: open {html_path} in a browser and print to PDF (A4).")
    else:
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf-no-header",
                        f"--print-to-pdf={pdf}", html_path.as_uri()], check=False, capture_output=True, timeout=120)
        if pdf.exists():
            from pypdf import PdfReader

            pages = len(PdfReader(str(pdf)).pages)
            print(f"{pdf.name}: {pages} page(s) {'OK (<= 8)' if pages <= 8 else 'TOO LONG - the limit is 8 pages'}")
        else:
            print("PDF printing failed; open report/report.html and print to PDF.")
    todo = re.findall(r"\[TO WRITE[^\]]*\]", filled)
    pend = filled.count("Results pending")
    print(f"Placeholders left: {len(todo)} [TO WRITE] and {pend} 'results pending' - fill them before submission.")


if __name__ == "__main__":
    main()
