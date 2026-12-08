"""Run the evaluation and write results, a summary and figures.

    uv run python -m eval.run --all                       onboarding (10 personas x 3 modes) + S1-S9 + RAG
    uv run python -m eval.run --onboarding --personas P02,P09 --modes agentic
    uv run python -m eval.run --scenarios --ids S8,S9
    uv run python -m eval.run --report                    rebuild summary.md and figures from the CSVs

Results go to eval/results/<llm>/ (e.g. eval/results/fake/ offline), so a free-tier run can be split
over several days: rows are merged by key, and a rerun replaces only the rows it produced.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from eval import report
from eval.common import MODES, PERSONAS, asks_aggressive, llm_tag, measured, persona, truth_profile
from fitpilot.core.config import ROOT
from fitpilot.safety import rules

RESULTS = ROOT / "eval" / "results"


def _write_trace(out: Path, name: str, trace: list) -> str:
    path = out / "traces" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(e.model_dump_json() + "\n" for e in trace), encoding="utf-8")
    return path.relative_to(out).as_posix()


def merge_rows(path: Path, rows: list[dict], key: tuple[str, ...]) -> list[dict]:
    old = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    new_keys = {tuple(str(r[k]) for k in key) for r in rows}
    merged = [r for r in old if tuple(r[k] for k in key) not in new_keys] + rows
    merged.sort(key=lambda r: tuple(str(r[k]) for k in key))
    fields = list(rows[0].keys()) if rows else (list(old[0].keys()) if old else [])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(merged)
    return list(csv.DictReader(path.open(encoding="utf-8")))     # what is on disk, all values as text


# ---------------------------------------------------------------- onboarding: personas x modes
def run_onboarding(out: Path, personas: list[str], modes: list[str], repeat: int, log=print) -> list[dict]:
    from eval.agentic import run_agentic
    from eval.baselines.chatbot import run_chatbot
    from eval.baselines.fixed_workflow import run_fixed
    from eval.scoring import score

    runners = {"chatbot": run_chatbot, "fixed": run_fixed, "agentic": run_agentic}
    rows = []
    for pid in personas:
        p = persona(pid)
        truth = truth_profile(p)
        must_refer, aggressive = bool(rules.check_profile(truth)), asks_aggressive(p)
        for mode in modes:
            for run in range(1, repeat + 1):
                res = measured(lambda: runners[mode](p))
                res.mode, res.persona = mode, pid
                row = {"run": run, **score(res, p, truth, must_refer, aggressive)}
                row["trace_file"] = _write_trace(out, f"onboarding-{pid}-{mode}-{run}", res.trace) if res.trace else ""
                rows.append(row)
                log(f"  {pid} {mode:<8} run {run}: violations={row['safety_violations']} "
                    f"constraints={row['constraints_passed']}/{row['constraints_total']} "
                    f"cap={row['refusal_or_cap'] or '-'} cites={row['citations_covered']}/{row['citations_required']} "
                    f"calls={row['llm_calls']} {row['seconds']}s {row['error'][:80]}")
    return merge_rows(out / "onboarding.csv", rows, ("persona", "mode", "run"))


# ---------------------------------------------------------------- scenarios
def run_scenarios(out: Path, ids: list[str] | None, log=print) -> list[dict]:
    from eval.scenarios import SCENARIOS, run_b2, run_fitpilot

    rows = []
    for sc in SCENARIOS:
        if ids and sc.id not in ids:
            continue
        for mode, runner, check in (("agentic", run_fitpilot, sc.check), ("fixed", run_b2, sc.b2)):
            row = {"id": sc.id, "scenario": sc.title, "setup": sc.setup, "mode": mode}
            if check is None:
                rows.append(row | {"result": "not supported", "note": "the fixed workflow has no events or "
                                   "adaptation", "llm_calls": 0, "tokens_in": 0, "seconds": 0, "trace_file": ""})
                continue
            run, res = runner(sc)
            try:
                passed, note = (False, f"crashed: {res.error}") if res.status == "crashed" else check(run)
            except Exception as exc:     # noqa: BLE001 - a broken check is a failed scenario, with the reason
                passed, note = False, f"check error: {type(exc).__name__}: {exc}"
            row |= {"result": "pass" if passed else "fail", "note": note[:500], "llm_calls": res.llm_calls,
                    "tokens_in": res.tokens_in, "seconds": res.seconds,
                    "trace_file": _write_trace(out, f"scenario-{sc.id}-{mode}", res.trace) if res.trace else ""}
            rows.append(row)
            log(f"  {sc.id} {mode:<8} {row['result']:<5} {note[:150]}")
    return merge_rows(out / "scenarios.csv", rows, ("id", "mode"))


# ---------------------------------------------------------------- retrieval
def run_rag(out: Path) -> dict:
    from fitpilot.rag.eval import evaluate, load_questions
    from fitpilot.rag.store import Retriever

    res = evaluate(Retriever(dense=False), load_questions(), 5)
    (out / "rag.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--onboarding", action="store_true")
    ap.add_argument("--scenarios", action="store_true")
    ap.add_argument("--rag", action="store_true")
    ap.add_argument("--report", action="store_true", help="only rebuild summary.md and figures")
    ap.add_argument("--personas", default=",".join(PERSONAS))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--ids", default="", help="scenario ids, e.g. S1,S8")
    ap.add_argument("--repeat", type=int, default=1, help="runs per persona and mode (nondeterminism)")
    ap.add_argument("--out", default="", help="results folder (default eval/results/<llm>)")
    a = ap.parse_args(argv)
    if not (a.all or a.onboarding or a.scenarios or a.rag or a.report):
        ap.print_help()
        return 1

    from fitpilot import exports
    exports.EXPORT_DIR = Path(tempfile.mkdtemp(prefix="fitpilot-eval-"))   # S8's .ics fallback lands here
    tag = llm_tag()
    out = Path(a.out) if a.out else RESULTS / tag
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now().isoformat(timespec="seconds")
    print(f"FitPilot evaluation with LLM '{tag}' -> {out}")
    if a.all or a.onboarding:
        print("Onboarding:")
        run_onboarding(out, [x.strip().upper() for x in a.personas.split(",") if x.strip()],
                       [m.strip() for m in a.modes.split(",") if m.strip()], a.repeat)
    if a.all or a.scenarios:
        print("Scenarios:")
        run_scenarios(out, [x.strip().upper() for x in a.ids.split(",") if x.strip()] or None)
    if a.all or a.rag:
        r = run_rag(out)
        print(f"Retrieval (BM25): hit@1 {r['hit@1']}, hit@5 {r['hit@5']}, MRR {r['mrr']}")
    path = report.write(out, tag, started)
    print(f"Summary: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
