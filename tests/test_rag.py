"""Retrieval, the retrieve_knowledge tool and rule R11 (no unsupported claims)."""
import pytest

from fitpilot.core.state import Citation
from fitpilot.rag.eval import evaluate, load_questions
from fitpilot.rag.store import Doc, Retriever, chunk_doc, mmr, parse_doc
from fitpilot.safety import rules
from fitpilot.tools import knowledge as kb


@pytest.fixture(scope="module")
def retriever():
    return Retriever(dense=False)


def test_every_document_has_source_metadata_and_chunks(retriever):
    assert len(retriever.docs) >= 20
    for d in retriever.docs.values():
        assert d.url.startswith(("https://", "internal://")) and d.doc_type
    assert all(c.text.startswith(c.meta["title"].split(" - summary")[0]) for c in retriever.chunks)


def test_front_matter_is_required(tmp_path):
    bad = tmp_path / "x.md"
    bad.write_text("# no front matter\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_doc(bad)


def test_long_sections_are_split_with_overlap():
    body = "## Long\n" + " ".join(f"w{i}" for i in range(400))
    chunks = chunk_doc(Doc("d", "T", "u", "x", "", None, False, body))
    assert len(chunks) >= 2
    first, second = chunks[0].content.split(), chunks[1].content.split()
    assert set(first[-20:]) & set(second[:40])          # overlapping words


def test_bm25_finds_the_right_source(retriever):
    assert retriever.search("how much protein per kg per day")[0].source_id in {"morton-protein-2018",
                                                                                 "issn-protein-2017",
                                                                                 "fitpilot-playbook"}
    assert retriever.search("Mifflin St Jeor resting energy equation")[0].source_id == "mifflin-energy-1990"


def test_mmr_prefers_diverse_results():
    rel = {"a1": 1.0, "a2": 0.95, "b1": 0.8}
    same_doc = lambda x, y: 1.0 if x[0] == y[0] else 0.0   # noqa: E731
    assert mmr(["a1", "a2", "b1"], rel, same_doc, k=2) == ["a1", "b1"]


def test_retrieval_quality_does_not_regress(retriever):
    res = evaluate(retriever, load_questions(), k=5)
    assert res["hit@5"] >= 0.9 and res["mrr"] >= 0.75


def test_tool_logs_ids_and_survives_a_fault(monkeypatch):
    log: list[dict] = []
    out = kb.run_queries([{"purpose": "volume", "query": "weekly sets per muscle"}], log)
    assert out["ok"] and kb.retrieved_ids(log) == sorted({h["source_id"] for h in out["results"]["volume"]})
    monkeypatch.setenv("FAULT_INJECT", "retrieve_knowledge")
    log2: list[dict] = []
    out2 = kb.run_queries([{"purpose": "volume", "query": "x"}], log2)
    assert not out2["ok"] and kb.retrieval_error(log2)


def test_r11_rejects_citations_that_were_not_retrieved():
    log: list[dict] = []
    good = kb.fallback_citations(["volume"], log)
    ids = kb.retrieved_ids(log)
    assert rules.r11_citations(good, ids, ["volume"], "program_designer", "p") == []
    # cited a real document that was never retrieved in this run
    fake = Citation(decision="volume", source_id="acsm-fluid-2007", claim="made up")
    v = rules.r11_citations([fake], ids, ["volume"], "program_designer", "p")
    assert any("not retrieved" in x.message for x in v)
    # invented id
    v = rules.r11_citations([Citation(decision="volume", source_id="smith-2099", claim="x")], ids, [], "program_designer", "p")
    assert any("not in the knowledge base" in x.message for x in v)
    # missing a required decision
    v = rules.r11_citations(good, ids, ["volume", "deload"], "program_designer", "p")
    assert any("deload" in x.message for x in v)
    # knowledge base down: missing citations tolerated, invented ones never
    assert rules.r11_citations([], [], ["volume"], "program_designer", "p", retrieval_error="down") == []
    assert rules.r11_citations([fake], [], ["volume"], "program_designer", "p", retrieval_error="down")
