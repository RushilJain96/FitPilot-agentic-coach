"""retrieve_knowledge: the agents' RAG tool.

An agent asks several questions in one call, each tagged with the decision it is for
("volume", "protein_target", ...). Results are compact snippets with a ``source_id`` the agent
must cite verbatim. Every id the tool returns is written to a per-run log; the rule engine (R11)
later rejects any citation whose id is not in that log, so an agent cannot cite a source it
never retrieved (DECISIONS D32).
"""
from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from fitpilot.core.config import fault_injected
from fitpilot.core.state import Decision
from fitpilot.rag.store import get_retriever

SNIPPET_CHARS = 320

# canonical questions per decision (used by the code fallbacks and the offline fake LLM)
DEFAULT_QUERIES: dict[str, str] = {
    "split": "how many days per week should each muscle be trained, training frequency and split",
    "volume": "how many weekly sets per muscle for muscle growth, volume cap",
    "rep_range": "repetition range and load for strength and hypertrophy",
    "effort": "reps in reserve RIR effort, training to failure",
    "progression": "progressive overload double progression over the weeks",
    "deload": "deload week reduce volume to recover",
    "energy_target": "estimate daily calories Mifflin-St Jeor maintenance energy and deficit",
    "protein_target": "daily protein grams per kg body weight",
    "rate_of_loss": "how fast to lose weight per week percent body weight",
    "calorie_floor": "minimum daily calories for women and men",
    "diet": "vegetarian vegan diet protein sources nutrients",
    "recovery": "sleep and recovery, readiness, when to reduce training volume",
    "adaptation": "adapting the plan week to week after missed sessions, plateau or low adherence",
}


class KnowledgeQuery(BaseModel):
    purpose: Decision = Field(description="The decision this evidence is for, e.g. volume or protein_target")
    query: str = Field(description="A short natural-language question")


class RetrieveArgs(BaseModel):
    queries: list[KnowledgeQuery] = Field(description="All questions at once, one per decision you need to support")


def run_queries(queries: list[dict], log: list[dict] | None = None, k: int = 2) -> dict:
    """Plain-function form of the tool (also used by fallbacks). Appends {purpose, query, ids} to log."""
    error = "knowledge base unavailable (injected fault)" if fault_injected("retrieve_knowledge") else None
    r = None
    if error is None:
        try:
            r = get_retriever()
        except Exception as exc:
            error = f"knowledge base unavailable ({type(exc).__name__}: {exc})"
    if error is not None:
        if log is not None:
            log.append({"purpose": "*", "query": "", "ids": [], "error": error})
        return {"ok": False, "error": error, "results": {},
                "instruction": "Cite nothing; say that sources are unavailable."}
    out: dict[str, list[dict]] = {}
    for q in queries[:10]:
        purpose, text = q["purpose"], q["query"]
        hits = r.search(text, k=k)
        out.setdefault(purpose, [])
        for h in hits:
            out[purpose].append({"source_id": h.source_id, "title": h.chunk.meta["title"].split(" - summary")[0],
                                 "section": h.chunk.section,
                                 "snippet": " ".join(h.chunk.content.split())[:SNIPPET_CHARS]})
        if log is not None:
            log.append({"purpose": purpose, "query": text, "ids": [h.source_id for h in hits]})
    return {"ok": True, "error": None, "retrieval": r.mode, "results": out,
            "instruction": "Cite source_id verbatim; only claims these snippets support."}


def make_retrieve_knowledge_tool(log: list[dict]) -> StructuredTool:
    def retrieve_knowledge(queries: list[KnowledgeQuery]) -> dict:
        return run_queries([q.model_dump() if isinstance(q, BaseModel) else q for q in queries], log)

    return StructuredTool.from_function(
        retrieve_knowledge, name="retrieve_knowledge", args_schema=RetrieveArgs,
        description=("Search FitPilot's evidence base (guidelines, research summaries, playbook). Ask one question "
                     "per decision you must justify, all in one call. Returns snippets with source_id to cite."))


def retrieved_ids(log: list[dict]) -> list[str]:
    return sorted({i for entry in log for i in entry["ids"]})


def retrieval_error(log: list[dict]) -> str | None:
    """The tool's error if retrieval failed and nothing at all was retrieved in this run."""
    errors = [e["error"] for e in log if e.get("error")]
    return errors[-1] if errors and not retrieved_ids(log) else None


def fallback_citations(decisions: list[str], log: list[dict]) -> list:
    """Code fallback: retrieve each decision's canonical question and cite the top source."""
    from fitpilot.core.state import Citation

    res = run_queries([{"purpose": d, "query": DEFAULT_QUERIES[d]} for d in decisions], log, k=1)
    cites = []
    for d in decisions:
        for hit in res.get("results", {}).get(d, [])[:1]:
            cites.append(Citation(decision=d, source_id=hit["source_id"],
                                  claim=f"{hit['section']}: {hit['snippet'][:140]}"))
    return cites
