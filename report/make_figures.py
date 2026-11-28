"""Figures for the report.  python report/make_figures.py  -> report/figures/*.png"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = Path(__file__).resolve().parent / "figures"

INK, MUTED, ACCENT, FILL, RULE = "#1f2937", "#6b7280", "#1d4ed8", "#eef2ff", "#c7d2fe"


def box(ax, x, y, w, h, title, sub="", fill=FILL, edge=ACCENT, size=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=edge, lw=1.1))
    ax.text(x + w / 2, y + h * (0.62 if sub else 0.5), title, ha="center", va="center", fontsize=size, color=INK, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=6.6, color=MUTED)


def arrow(ax, x1, y1, x2, y2, label="", color=INK, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.09, label, ha="center", va="bottom", fontsize=6.4, color=MUTED)


def prompt_flow() -> Path:
    fig, ax = plt.subplots(figsize=(10.2, 4.1), dpi=200)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.1)
    ax.axis("off")
    xs = [0.2, 2.75, 5.3, 7.85]
    w, h = 2.15, 0.82
    names = [
        ("1  ticket_triage", "classification  v1.0.0 / v1.1.0"),
        ("2  kb_resolution", "grounded answer or hand-off"),
        ("3  sla_validator", "SOP-7 audit after closure"),
        ("4  rca_summary", "RCA / closure record"),
    ]
    inputs = [
        "New ticket\n(portal, email, phone, monitoring)",
        "Ticket + KB search results\n(approved articles only)",
        "Work-notes journal\n(free text, after closure)",
        "Closure note + recurrence\n+ SLA audit",
    ]
    outputs = [
        "category, impact, urgency, priority,\nresolver group, escalation, flags",
        "steps + verbatim evidence, reply\nOR hand-off reason (refusal)",
        "times, 5 rule checks,\nviolations, verdict",
        "root cause, actions, problem record,\ncustomer message",
    ]
    validators = ["BR-T1..T5", "BR-R1..R5", "BR-S1..S4", "BR-C1..C4"]
    w = 2.2
    xs = [0.2, 2.75, 5.3, 7.85]
    by, bh = 1.5, 0.8  # prompt boxes
    # registry bar
    box(ax, 0.2, 3.55, 9.85, 0.45, "Prompt registry  -  registry/prompts/<id>@<semver>.yaml",
        "owner, task_type, I/O schemas, template, few-shots, model_variants (qwen3 / deepseek-r1 / gpt-oss), params, changelog",
        fill="#f8fafc", edge="#94a3b8", size=8)
    for i, x in enumerate(xs):
        ax.text(x + w / 2, 3.2, inputs[i], ha="center", va="center", fontsize=6.8, color=INK)
        arrow(ax, x + w * 0.3, 2.98, x + w * 0.3, by + bh + 0.02)
        box(ax, x, by, w, bh, *names[i])
        ax.add_patch(FancyBboxPatch((x, 1.06), w, 0.3, boxstyle="round,pad=0.01,rounding_size=0.05", fc="#fef3c7", ec="#d97706", lw=0.9))
        ax.text(x + w / 2, 1.21, f"validate {validators[i]} + repair", ha="center", va="center", fontsize=6.3, color="#92400e")
        arrow(ax, x + w / 2, 1.04, x + w / 2, 0.8)
        ax.text(x + w / 2, 0.52, outputs[i], ha="center", va="center", fontsize=6.6, color=INK)
    # data bus: validated triage summary feeds prompts 2-4
    bus_y = 2.6
    ax.plot([xs[0] + w * 0.78, xs[0] + w * 0.78], [by + bh, bus_y], color=ACCENT, lw=1.0)
    ax.plot([xs[0] + w * 0.78, xs[3] + w * 0.78], [bus_y, bus_y], color=ACCENT, lw=1.0)
    for x in xs[1:]:
        arrow(ax, x + w * 0.78, bus_y, x + w * 0.78, by + bh + 0.02, color=ACCENT)
    ax.text((xs[0] + w * 0.78 + xs[1] + w * 0.3) / 2, bus_y + 0.05, "triage summary", ha="center", va="bottom", fontsize=6.4, color=ACCENT)
    arrow(ax, xs[2] + w, by + bh / 2, xs[3], by + bh / 2, color=ACCENT)
    ax.text(5.1, 0.08, "Blue = validated output passed downstream (triage summary to prompts 2-4; SLA verdict to prompt 4). "
            "Invalid after one re-prompt -> fail safe to Service Desk L1.", ha="center", fontsize=6.5, color=MUTED, style="italic")
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "prompt_flow.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def quality_latency(results: Path | None = None) -> Path | None:
    """Scatter of primary metric vs p95 latency per prompt x model (only when results exist)."""
    path = (results or ROOT / "eval" / "results") / "summary.csv"
    if not path.exists():
        return None
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    latest = {}
    for r in rows:
        v = tuple(int(x) for x in r["version"].split("."))
        if r["prompt_id"] not in latest or v > latest[r["prompt_id"]]:
            latest[r["prompt_id"]] = v
    rows = [r for r in rows if tuple(int(x) for x in r["version"].split(".")) == latest[r["prompt_id"]]]
    models = sorted({r["model"] for r in rows})
    prompts = ["ticket_triage", "kb_resolution", "sla_validator", "rca_summary"]
    colors = ["#1d4ed8", "#b45309", "#047857", "#7c3aed"]
    markers = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    for mi, m in enumerate(models):
        for pi, p in enumerate(prompts):
            r = next((r for r in rows if r["model"] == m and r["prompt_id"] == p), None)
            if not r or not r["latency_p95_s"] or not r["primary_value"]:
                continue
            ax.scatter(float(r["latency_p95_s"]), float(r["primary_value"]), color=colors[mi % 4], marker=markers[pi], s=34)
    for mi, m in enumerate(models):
        ax.scatter([], [], color=colors[mi % 4], marker="o", label=m)
    for pi, p in enumerate(prompts):
        ax.scatter([], [], color="#9ca3af", marker=markers[pi], label=p)
    ax.set_xlabel("p95 latency per case (s, Colab T4)", fontsize=8)
    ax.set_ylabel("primary task metric", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=6.3, frameon=False, ncol=2, loc="lower right")
    out = FIG / "quality_vs_latency.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    import sys

    print(prompt_flow())
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    print(quality_latency(res) or "quality_vs_latency.png skipped (no eval/results/summary.csv yet)")
