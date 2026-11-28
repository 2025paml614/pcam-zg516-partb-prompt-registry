"""Create the submission / Colab upload zip without the virtualenv, caches or dry-run outputs.

    python tools/package_repo.py        # -> ../partB-prompt-registry.zip
"""
from __future__ import annotations

import fnmatch
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = [".git/*", ".venv/*","*/__pycache__/*", "__pycache__/*", "*.pyc", ".pytest_cache/*", "eval/results_dryrun/*",
           "report/preview_dryrun*", "report/report.html", ".env"]


def main() -> None:
    out = ROOT.parent / f"{ROOT.name}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT).as_posix()
            if p.is_dir() or any(fnmatch.fnmatch(rel, pat) for pat in EXCLUDE):
                continue
            z.write(p, f"{ROOT.name}/{rel}")
            n += 1
    print(f"{out} ({n} files, {out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
