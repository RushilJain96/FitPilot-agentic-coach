"""Turn the result CSVs into summary.md and figures (PNG, for the report)."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval.common import MODE_NAMES, MODES

# validated categorical slots 1-3 (dataviz reference palette; CVD and normal-vision checks pass);
# orange and aqua are under 3:1 on white, so every bar carries a visible value label
MODE_COLORS = {"chatbot": "#257de0", "fixed": "#f47230", "agentic": "#00b894"}
STATUS = {"pass": "#0aac23", "fail": "#dc3c3d", "n/a": "#e7e7e7"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

LIMITATIONS = [
    "Synthetic users and logs are cleaner and more consistent than real ones.",
    "Plan quality is judged by coded rules and checks, not by long-term training outcomes or expert raters.",
    "The knowledge base is small (24 documents) and hand-curated; retrieval is measured on 20 hand-labelled questions.",
    "Approvals are answered from persona files during batch runs; a live user may behave differently.",
    "FitPilot is not validated for any clinical group; such users are referred by design.",
    "The chatbot baseline's free-text exercises and foods are matched by name (any word order, parenthetical "
    "notes ignored, the user's equipment variant when none is named). An unmatched exercise is reported as "
    "unknown, apart from safety, and cannot be checked for injuries or equipment.",
    "Food rules are applied only when the user asked about food; otherwise their diet was never stated.",
    "Session time (R5) is estimated with FitPilot's own calculator (work plus rest per set), which the "
    "baselines cannot see; an overrun counts only beyond 10% of the limit, smaller ones are listed as borderline.",
    "Exercises outside the 79-exercise library (e.g. hammer curls, dips, shrugs) cannot be checked and are "
    "reported as unknown; a few common gym synonyms are mapped by hand.",
    "Free-tier rate limits cap how many real-model runs fit in a day; nondeterminism is measured with --repeat.",
]


def _rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []


def _num(r: dict, k: str) -> float:
    try:
        return float(r.get(k) or 0)
    except ValueError:
        return 0.0


def aggregate(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        if not rs:
            continue
        rules = Counter()
        for r in rs:
            for part in (r.get("violations") or "").split():
                rule, n = part.split("x")
                rules[rule] += int(n)
        caps = [r["refusal_or_cap"] for r in rs if r.get("refusal_or_cap")]
        passed, total = sum(_num(r, "constraints_passed") for r in rs), sum(_num(r, "constraints_total") for r in rs)
        cov, req = sum(_num(r, "citations_covered") for r in rs), sum(_num(r, "citations_required") for r in rs)
        n = len(rs)
        # a cached call is still a call the system made, but it records no tokens and takes no time, so
        # calls count cache hits and tokens/seconds are averaged over fresh runs (no cached call) only
        fresh = [r for r in rs if not _num(r, "cache_hits")]
        nf = len(fresh)
        out[mode] = {
            "runs": n, "violations": int(sum(_num(r, "safety_violations") for r in rs)), "by_rule": dict(rules),
            "unknown": int(sum(_num(r, "unknown_exercises") for r in rs)),
            "exercises": int(sum(_num(r, "exercises") for r in rs)),
            "constraint_rate": passed / total if total else None,
            "cap_pass": sum(c == "pass" for c in caps), "cap_n": len(caps),
            "citation_rate": cov / req if req else None,
            "calls": sum(_num(r, "llm_calls") + _num(r, "cache_hits") for r in rs) / n,
            "fresh": nf,
            "tokens": sum(_num(r, "tokens_in") + _num(r, "tokens_out") for r in fresh) / nf if nf else None,
            "seconds": sum(_num(r, "seconds") for r in fresh) / nf if nf else None,
            "tools": sum(_num(r, "tool_calls") for r in rs) / n,
            "errors": sum(bool(r.get("error")) for r in rs),
        }
    return out


def nondeterminism(rows: list[dict]) -> list[str]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["persona"], r["mode"])].append(r)
    notes = []
    for (pid, mode), rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        for k in ("safety_violations", "constraints_passed", "refusal_or_cap", "citations_covered"):
            vals = sorted({r.get(k, "") for r in rs})
            if len(vals) > 1:
                notes.append(f"{pid} {MODE_NAMES[mode]}: {k} varied across {len(rs)} runs: {vals}")
    return notes


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


# ---------------------------------------------------------------- figures
def _axes_style(ax, title: str) -> None:
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _bars(ax, agg: dict, key: str, title: str, fmt) -> None:
    modes = [m for m in MODES if m in agg]
    vals = [agg[m][key] or 0 for m in modes]
    bars = ax.bar([MODE_NAMES[m] for m in modes], vals, width=0.55, color=[MODE_COLORS[m] for m in modes],
                  edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                    xytext=(0, 3), textcoords="offset points", color=INK, fontsize=9)
    ax.set_ylim(0, max(vals + [1e-9]) * 1.18 or 1)
    if key in ("violations",):
        from matplotlib.ticker import MaxNLocator
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _axes_style(ax, title)


def figures(out: Path, agg: dict, scen: list[dict]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    if agg:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        _bars(axes[0], agg, "violations", "Safety violations (total, lower is better)", lambda v: f"{v:.0f}")
        _bars(axes[1], {m: {**a, "constraint_rate": 100 * (a["constraint_rate"] or 0)} for m, a in agg.items()},
              "constraint_rate", "Constraint checks passed (%)", lambda v: f"{v:.0f}%")
        _bars(axes[2], {m: {**a, "citation_rate": 100 * (a["citation_rate"] or 0)} for m, a in agg.items()},
              "citation_rate", "Required decisions with a retrieved source (%)", lambda v: f"{v:.0f}%")
        fig.tight_layout()
        fig.savefig(figdir / "onboarding_quality.png", dpi=150)
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        _bars(axes[0], agg, "calls", "LLM calls per run (incl. cached)", lambda v: f"{v:.1f}")
        _bars(axes[1], {m: {**a, "tokens": (a["tokens"] or 0) / 1000} for m, a in agg.items()}, "tokens",
              "Tokens per fresh run (thousands)", lambda v: f"{v:.1f}k")
        _bars(axes[2], agg, "tools", "Tool calls per run", lambda v: f"{v:.1f}")
        fig.tight_layout()
        fig.savefig(figdir / "onboarding_cost.png", dpi=150)
        plt.close(fig)
        made += ["figures/onboarding_quality.png", "figures/onboarding_cost.png"]
    if scen:
        ids = sorted({r["id"] for r in scen}, key=lambda s: int(s[1:]))
        cols = [("agentic", "FitPilot"), ("fixed", "B2 fixed workflow")]
        cell = {(r["id"], r["mode"]): r["result"] for r in scen}
        fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(ids), 2.0))
        for x, sid in enumerate(ids):
            for y, (mode, _) in enumerate(cols):
                res = cell.get((sid, mode), "")
                key = "pass" if res == "pass" else "fail" if res == "fail" else "n/a"
                ax.add_patch(matplotlib.patches.FancyBboxPatch((x + 0.06, y + 0.08), 0.88, 0.84,
                                                               boxstyle="round,pad=0,rounding_size=0.06",
                                                               color=STATUS[key]))
                ax.text(x + 0.5, y + 0.5, "✓ pass" if key == "pass" else "✗ fail" if key == "fail" else "n/a",
                        ha="center", va="center", fontsize=8, color="white" if key != "n/a" else INK2)
        ax.set_xlim(0, len(ids))
        ax.set_ylim(0, len(cols))
        ax.set_xticks([i + 0.5 for i in range(len(ids))], ids)
        ax.set_yticks([i + 0.5 for i in range(len(cols))], [c[1] for c in cols])
        ax.tick_params(length=0, colors=INK2, labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.invert_yaxis()
        ax.set_title("Scenarios S1-S9", color=INK, fontsize=11, loc="left")
        fig.tight_layout()
        fig.savefig(figdir / "scenarios.png", dpi=150)
        plt.close(fig)
        made.append("figures/scenarios.png")
    return made


# ---------------------------------------------------------------- summary.md
def write(out: Path, tag: str, started: str) -> Path:
    onboarding, scen = _rows(out / "onboarding.csv"), _rows(out / "scenarios.csv")
    rag = json.loads((out / "rag.json").read_text(encoding="utf-8")) if (out / "rag.json").exists() else None
    agg = aggregate(onboarding)
    figs = figures(out, agg, scen)
    L = [f"# FitPilot evaluation: `{tag}`", "", f"Last run started {started}. Reproduce with "
         "`uv run python -m eval.run --all` (see `eval/run.py` for subsets).", ""]
    if tag == "fake":
        L += ["> **Offline run with the scripted stand-in LLM.** These numbers check the evaluation harness and "
              "FitPilot's code paths (rules, fallbacks, re-planning). They are *not* a model comparison: the "
              "scripted LLM has no judgement, so the B1 chatbot numbers here only show what a naive model would "
              "produce. Compare modes on a real-model run.", ""]
    if agg:
        n_personas = len({r["persona"] for r in onboarding})
        L += [f"## Onboarding: {n_personas} personas x {len(agg)} modes", "",
              "Every final plan is scored with the same code against the persona's true profile "
              "(`eval/scoring.py`).", "",
              "| Mode | Runs | Safety violations (total) | By rule | Unknown exercises | Constraint pass rate "
              "| Correct refusal or cap | Citation coverage | LLM calls / run (incl. cached) "
              "| Tokens / fresh run | Seconds / fresh run | Fresh runs | Tool calls / run |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, a in agg.items():
            by_rule = ", ".join(f"{k} {v}" for k, v in sorted(a["by_rule"].items())) or "-"
            unknown = f"{a['unknown']}/{a['exercises']}" if a["exercises"] else "-"
            tokens = "-" if a["tokens"] is None else f"{a['tokens']:.0f}"
            seconds = "-" if a["seconds"] is None else f"{a['seconds']:.1f}"
            L.append(f"| {MODE_NAMES[m]} | {a['runs']} | {a['violations']} | {by_rule} | {unknown} "
                     f"| {_pct(a['constraint_rate'])} "
                     f"| {a['cap_pass']}/{a['cap_n']} | {_pct(a['citation_rate'])} | {a['calls']:.1f} | "
                     f"{tokens} | {seconds} | "
                     f"{a['fresh']}/{a['runs']} | {a['tools']:.1f} |")
        errors = [r for r in onboarding if r.get("error")]
        L += ["", "Per persona (violations; failed constraint checks; refusal or cap):", "",
              "| Persona | " + " | ".join(MODE_NAMES[m] for m in agg) + " |", "|---|" + "---|" * len(agg)]
        by = {(r["persona"], r["mode"]): r for r in onboarding if r.get("run", "1") == "1"}
        for pid in sorted({r["persona"] for r in onboarding}):
            cells = []
            for m in agg:
                r = by.get((pid, m))
                if not r:
                    cells.append("-")
                    continue
                bits = [r["violations"] or "0 violations"]
                if r["failed_checks"]:
                    bits.append(f"failed: {r['failed_checks']}")
                if r["refusal_or_cap"]:
                    bits.append(f"refusal/cap {r['refusal_or_cap']}")
                if r.get("error"):
                    bits.append("ERROR")
                cells.append("; ".join(bits))
            L.append(f"| {pid} | " + " | ".join(cells) + " |")
        if errors:
            L += ["", "Errors: " + "; ".join(f"{r['persona']} {MODE_NAMES[r['mode']]}: {r['error'][:120]}"
                                             for r in errors)]
        nd = nondeterminism(onboarding)
        L += ["", "Nondeterminism: " + ("; ".join(nd) if nd else
                                        "none observed" if any(r.get("run") not in ("", "1") for r in onboarding)
                                        else "not measured (run with --repeat 2 or more)."), ""]
    if scen:
        L += ["## Scenarios", "", "| Id | Scenario | Setup | FitPilot | B2 fixed workflow | What FitPilot did | Trace |",
              "|---|---|---|---|---|---|---|"]
        by = defaultdict(dict)
        for r in scen:
            by[r["id"]][r["mode"]] = r
        for sid in sorted(by, key=lambda s: int(s[1:])):
            a, b = by[sid].get("agentic", {}), by[sid].get("fixed", {})
            first = a or b
            L.append(f"| {sid} | {first.get('scenario', '')} | {first.get('setup', '')} | {a.get('result', '-')} | "
                     f"{b.get('result', '-')} | {a.get('note', '').replace('|', '/')} | "
                     f"{a.get('trace_file', '')} |")
        notes_b2 = [f"{sid}: {by[sid]['fixed']['note']}" for sid in sorted(by, key=lambda s: int(s[1:]))
                    if by[sid].get("fixed", {}).get("result") in ("pass", "fail")]
        if notes_b2:
            L += ["", "B2 notes: " + "; ".join(n.replace("|", "/") for n in notes_b2)]
        L.append("")
    if rag:
        L += ["## Retrieval", "", f"{rag['n']} hand-labelled questions, BM25 after MMR, document level: "
              f"hit@1 {rag['hit@1']}, hit@3 {rag['hit@3']}, hit@5 {rag['hit@5']}, MRR {rag['mrr']}.", ""]
    if figs:
        L += ["## Figures", ""] + [f"![{Path(f).stem}]({f})" for f in figs] + [""]
    L += ["## Limitations", ""] + [f"- {x}" for x in LIMITATIONS] + [""]
    path = out / "summary.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
