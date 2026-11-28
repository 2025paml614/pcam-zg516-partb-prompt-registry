"""Registry command line.

    python -m registry list
    python -m registry show ticket_triage --version 1.1.0 --model qwen3-8b [--case TC15]
    python -m registry diff ticket_triage 1.0.0 1.1.0
    python -m registry lint
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from registry import PromptRegistry  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m registry")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    show = sub.add_parser("show", help="render a prompt (static, or for a golden case)")
    show.add_argument("prompt_id")
    show.add_argument("--version", default="latest")
    show.add_argument("--model", default=None)
    show.add_argument("--case", default=None, help="golden case id to render with, e.g. TC04")
    d = sub.add_parser("diff")
    d.add_argument("prompt_id")
    d.add_argument("v_old")
    d.add_argument("v_new")
    sub.add_parser("lint")
    args = ap.parse_args()

    reg = PromptRegistry()
    if args.cmd == "list":
        for row in reg.list():
            print(json.dumps(row))
    elif args.cmd == "show":
        p = reg.get(args.prompt_id, args.version, args.model)
        print(f"# {p.record.key}  variant={p.variant_key}  params={json.dumps(p.params)}")
        if args.case:
            golden = ROOT / "data" / "golden_set.jsonl"
            case = next(json.loads(line) for line in golden.open(encoding="utf-8") if f'"{args.case}"' in line)
            for m in p.render(case["inputs"][args.prompt_id]).messages:
                print(f"\n===== {m['role'].upper()} =====\n{m['content']}")
        else:
            parts = p.static_text()
            print(f"\n===== SYSTEM =====\n{parts['system']}\n\n===== USER (no input) =====\n{parts['user']}")
    elif args.cmd == "diff":
        print(reg.diff(args.prompt_id, args.v_old, args.v_new))
    elif args.cmd == "lint":
        problems = reg.lint()
        for p in problems:
            print("FAIL", p)
        print(f"{len(reg.ids())} prompts, {sum(len(reg.versions(i)) for i in reg.ids())} versions, {len(problems)} problems")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
