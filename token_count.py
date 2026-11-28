"""Prove the registry size constraint: >= 4 prompts, >= 4,000 tokens in total, no prompt below 500.

    python token_count.py                       # Qwen3 tokenizer (primary) + gpt-oss tokenizer
    python token_count.py --all-versions        # also list superseded versions (not counted in the total)
    python token_count.py --tokenizer Qwen/Qwen3-8B

What is counted: the static prompt as the model receives it (system prompt + task instruction +
business rules + worked examples + output contract with the JSON Schema), rendered from the registry
with NO runtime input. Runtime input (the ticket, KB articles, journal) is reported separately by the
evaluation harness as input tokens per call. Chat-template special tokens are not included.
The total uses the latest active version of each prompt, so a prompt is never counted twice.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from registry import PromptRegistry  # noqa: E402

MIN_TOTAL = 4000
MIN_PER_PROMPT = 500
SECTIONS = ["system", "instruction", "business_rules", "few_shots", "output_contract"]


def load_tokenizer(name: str):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained(name)
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", action="append", help="HF tokenizer repo id (repeatable); first one is primary")
    ap.add_argument("--all-versions", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "token_counts.csv"))
    args = ap.parse_args()
    names = args.tokenizer or ["Qwen/Qwen3-8B", "openai/gpt-oss-20b"]

    counters = {}
    for n in names:
        try:
            counters[n] = load_tokenizer(n)
        except Exception as e:  # noqa: BLE001
            if not counters:
                raise SystemExit(f"Could not load primary tokenizer {n}: {e}")
            print(f"[warn] secondary tokenizer {n} unavailable ({e}); skipped")
    primary = names[0]

    reg = PromptRegistry()
    rows = []
    for pid in reg.ids():
        latest = reg.latest(pid)
        versions = reg.versions(pid) if args.all_versions else [latest]
        for ver in versions:
            rec = reg.record(pid, ver)
            parts = reg.get(pid, ver).static_text()
            row = {
                "prompt_id": pid,
                "version": ver,
                "counted": ver == latest,
                "role": rec.task_type,
                "input_schema": rec.input_schema.split(".")[-1],
                "output_schema": rec.output_schema.split(".")[-1],
                "few_shots": len(rec.few_shots),
            }
            for sec in SECTIONS:
                row[f"{sec}_tokens"] = counters[primary](parts[sec]) if parts[sec] else 0
            for n, count in counters.items():
                row[f"total[{n}]"] = count(parts["full"])
            rows.append(row)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    tot_cols = [f"total[{n}]" for n in counters]
    print(f"Static prompt tokens per registry entry (primary tokenizer: {primary})\n")
    header = "| prompt_id | version | role | " + " | ".join(s.replace("_", " ") for s in SECTIONS) + " | " + " | ".join(tot_cols) + " |"
    print(header)
    print("|" + "---|" * (3 + len(SECTIONS) + len(tot_cols)))
    for r in rows:
        mark = "" if r["counted"] else " (superseded)"
        print(
            f"| {r['prompt_id']} | {r['version']}{mark} | {r['role']} | "
            + " | ".join(str(r[f"{s}_tokens"]) for s in SECTIONS)
            + " | "
            + " | ".join(str(r[c]) for c in tot_cols)
            + " |"
        )
    counted = [r for r in rows if r["counted"]]
    ok = True
    for n in counters:
        total = sum(r[f"total[{n}]"] for r in counted)
        smallest = min(counted, key=lambda r: r[f"total[{n}]"])
        print(
            f"\nTotal ({n}, latest versions of {len(counted)} prompts): {total} tokens; "
            f"smallest prompt {smallest['prompt_id']} = {smallest[f'total[{n}]']} tokens"
        )
        if n == primary:
            ok = total >= MIN_TOTAL and smallest[f"total[{n}]"] >= MIN_PER_PROMPT and len(counted) >= 4
    print(f"\nConstraint (>= 4 prompts, >= {MIN_TOTAL} total, each >= {MIN_PER_PROMPT}): {'PASS' if ok else 'FAIL'}")
    print(f"CSV written to {Path(args.out).name}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
