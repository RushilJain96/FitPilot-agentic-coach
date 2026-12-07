"""Knowledge-base loading, chunking and retrieval.

Pipeline (DECISIONS D31):

1. **Load** every ``knowledge_base/**/*.md``: YAML front matter (id, title, url, doc_type, ...)
   plus a markdown body.
2. **Chunk** by ``##`` section (a section is one idea, e.g. "Rate of loss"). Sections longer than
   ~220 tokens are split with a 40-token overlap. Each chunk is prefixed with the document title,
   so a chunk still makes sense on its own.
3. **Retrieve** with two rankers:
   * BM25 (own ~30-line implementation): exact terms such as "RIR" or "Mifflin" matter here.
   * Dense embeddings (Chroma + all-MiniLM-L6-v2 via ONNX), if the index was built with
     ``fitpilot ingest``. Catches paraphrases ("how long to rest between hard weeks" -> deload).
   The two rankings are merged with Reciprocal Rank Fusion, then **MMR** picks results that are
   relevant but not near-duplicates, so the agent sees several sources, not five chunks of one.

Without the dense index (or in tests) retrieval is BM25 + MMR only; it never fails because a
model is missing.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from fitpilot.core.config import ROOT, env

KB_DIR = ROOT / "knowledge_base"
VECTOR_DIR = ROOT / "vectorstore"
COLLECTION = "fitpilot_kb"

CHUNK_TOKENS = 220
OVERLAP_TOKENS = 40

STOPWORDS = set("""a an and are as at be by can do does for from has have how i in is it its my of on or
should so than that the their them then there these this to was what when which who why will with
you your per about into more most much many not no one""".split())


@dataclass
class Doc:
    id: str
    title: str
    url: str
    doc_type: str
    publisher: str
    year: int | None
    verified: bool
    body: str


@dataclass
class Chunk:
    id: str                 # "<doc_id>#<n>"
    doc_id: str
    section: str
    text: str               # what is embedded / searched (title + section + content)
    content: str            # the section text alone (shown to the agent)
    meta: dict = field(default_factory=dict)


@dataclass
class Hit:
    chunk: Chunk
    score: float

    @property
    def source_id(self) -> str:
        return self.chunk.doc_id


# ---------------------------------------------------------------- loading and chunking
def parse_doc(path: Path) -> Doc:
    raw = path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not m:
        raise ValueError(f"{path}: missing front matter")
    front = yaml.safe_load(m.group(1))
    for key in ("id", "title", "url", "doc_type"):
        if not front.get(key):
            raise ValueError(f"{path}: front matter needs '{key}'")
    return Doc(id=front["id"], title=front["title"], url=front["url"], doc_type=front["doc_type"],
               publisher=front.get("publisher", ""), year=front.get("year"),
               verified=bool(front.get("verified", False)), body=m.group(2).strip())


def load_docs(kb_dir: Path = KB_DIR) -> list[Doc]:
    docs = [parse_doc(p) for p in sorted(kb_dir.rglob("*.md"))]
    ids = [d.id for d in docs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate document ids: {sorted(dupes)}")
    return docs


def _approx_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)


def _split_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    w_size, w_overlap = int(size / 1.3), int(overlap / 1.3)
    out, start = [], 0
    while start < len(words):
        out.append(" ".join(words[start:start + w_size]))
        if start + w_size >= len(words):
            break
        start += w_size - w_overlap
    return out


def chunk_doc(doc: Doc) -> list[Chunk]:
    short_title = doc.title.split(" - summary")[0]
    sections: list[tuple[str, str]] = []
    current, lines = "Overview", []
    for line in doc.body.splitlines():
        if line.startswith("## "):
            if "".join(lines).strip():
                sections.append((current, "\n".join(lines).strip()))
            current, lines = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append((current, "\n".join(lines).strip()))
    chunks = []
    for section, content in sections:
        if section.lower().startswith("status of this document"):
            continue
        parts = [content] if _approx_tokens(content) <= CHUNK_TOKENS else _split_words(content, CHUNK_TOKENS, OVERLAP_TOKENS)
        for part in parts:
            n = len(chunks)
            chunks.append(Chunk(id=f"{doc.id}#{n}", doc_id=doc.id, section=section,
                                text=f"{short_title}. {section}. {part}", content=part,
                                meta={"doc_id": doc.id, "doc_type": doc.doc_type, "section": section,
                                      "title": doc.title, "url": doc.url}))
    return chunks


def kb_fingerprint(docs: list[Doc]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update(f"{d.id}\n{d.title}\n{d.body}".encode("utf-8"))
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- BM25
def stem(t: str) -> str:
    """Tiny suffix stripper: losing/lose -> los, sets -> set, trained/training -> train."""
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in STOPWORDS:
            continue
        out.append(stem(t))
    return out


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for d, length in zip(self.docs, self.lens):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out


# ---------------------------------------------------------------- dense index (optional)
class DenseIndex:
    """Chroma persistent collection with ONNX all-MiniLM-L6-v2 embeddings."""

    def __init__(self, path: Path = VECTOR_DIR):
        import chromadb
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self.client = chromadb.PersistentClient(path=str(path))
        self.ef = ONNXMiniLM_L6_V2()
        self.col = self.client.get_or_create_collection(COLLECTION, embedding_function=self.ef,
                                                        metadata={"hnsw:space": "cosine"})

    def fingerprint(self) -> str | None:
        return (self.col.metadata or {}).get("fingerprint")

    def build(self, chunks: list[Chunk], fingerprint: str) -> None:
        self.client.delete_collection(COLLECTION)
        self.col = self.client.create_collection(COLLECTION, embedding_function=self.ef,
                                                 metadata={"hnsw:space": "cosine", "fingerprint": fingerprint})
        self.col.add(ids=[c.id for c in chunks], documents=[c.text for c in chunks], metadatas=[c.meta for c in chunks])

    def query(self, text: str, n: int) -> list[tuple[str, float]]:
        res = self.col.query(query_texts=[text], n_results=n)
        return [(cid, 1 - dist) for cid, dist in zip(res["ids"][0], res["distances"][0])]

    def embeddings(self, ids: list[str]) -> dict[str, list[float]]:
        res = self.col.get(ids=ids, include=["embeddings"])
        return {cid: list(e) for cid, e in zip(res["ids"], res["embeddings"])}


# ---------------------------------------------------------------- retriever
def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def mmr(candidates: list[str], relevance: dict[str, float], similarity, k: int, lam: float = 0.7) -> list[str]:
    """Maximal Marginal Relevance: repeatedly take the candidate with the best
    lam * relevance - (1 - lam) * (max similarity to what is already chosen)."""
    chosen: list[str] = []
    pool = list(candidates)
    while pool and len(chosen) < k:
        def score(c):
            redundancy = max((similarity(c, s) for s in chosen), default=0.0)
            return lam * relevance[c] - (1 - lam) * redundancy
        best = max(pool, key=score)
        chosen.append(best)
        pool.remove(best)
    return chosen


class Retriever:
    def __init__(self, kb_dir: Path = KB_DIR, dense: bool | None = None):
        self.docs = {d.id: d for d in load_docs(kb_dir)}
        self.chunks = [c for d in self.docs.values() for c in chunk_doc(d)]
        self.by_id = {c.id: c for c in self.chunks}
        self.bm25 = BM25([c.text for c in self.chunks])
        self.tokens = {c.id: set(tokenize(c.text)) for c in self.chunks}
        self.fingerprint = kb_fingerprint(list(self.docs.values()))
        self.dense: DenseIndex | None = None
        self.dense_status = "off"
        want = dense if dense is not None else (env("RAG_BACKEND", "hybrid") == "hybrid")
        if want:
            self._open_dense()

    def _open_dense(self) -> None:
        if not VECTOR_DIR.exists():
            self.dense_status = "not built (run: fitpilot ingest)"
            return
        try:
            idx = DenseIndex()
            if idx.fingerprint() != self.fingerprint:
                self.dense_status = "stale (knowledge base changed; run: fitpilot ingest)"
                return
            self.dense, self.dense_status = idx, "on"
        except Exception as exc:   # missing model, corrupt store...: BM25 still works
            self.dense_status = f"unavailable ({type(exc).__name__})"

    @property
    def mode(self) -> str:
        return "hybrid (BM25 + embeddings)" if self.dense else "BM25"

    def search(self, query: str, k: int = 3, doc_types: list[str] | None = None, pool: int = 12) -> list[Hit]:
        allowed = {c.id for c in self.chunks if not doc_types or c.meta["doc_type"] in doc_types}
        bm = self.bm25.scores(query)
        bm_rank = [c.id for c, s in sorted(zip(self.chunks, bm), key=lambda x: -x[1]) if s > 0 and c.id in allowed]
        rankings = [bm_rank[:pool]]
        if self.dense:
            dense_hits = [cid for cid, _ in self.dense.query(query, min(len(self.chunks), pool * 3)) if cid in allowed]
            rankings.append(dense_hits[:pool])
        # Reciprocal Rank Fusion: score = sum 1 / (60 + rank)
        fused: dict[str, float] = {}
        for ranking in rankings:
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank + 1)
        if not fused:
            return []
        cands = sorted(fused, key=lambda c: -fused[c])[:pool]
        top = max(fused.values())
        relevance = {c: fused[c] / top for c in cands}
        if self.dense:
            emb = self.dense.embeddings(cands)
            sim = lambda a, b: _cosine(emb[a], emb[b])      # noqa: E731
        else:
            sim = lambda a, b: max(_jaccard(self.tokens[a], self.tokens[b]),  # noqa: E731
                                   1.0 if self.by_id[a].doc_id == self.by_id[b].doc_id else 0.0)
        picked = mmr(cands, relevance, sim, k)
        return [Hit(self.by_id[c], round(relevance[c], 3)) for c in picked]

    def source(self, doc_id: str) -> Doc | None:
        return self.docs.get(doc_id)


def build_dense_index(retriever: Retriever | None = None) -> tuple[int, str]:
    """Embed every chunk into the Chroma store (downloads the ~80 MB ONNX model on first use)."""
    r = retriever or Retriever(dense=False)
    idx = DenseIndex()
    idx.build(r.chunks, r.fingerprint)
    return len(r.chunks), r.fingerprint


_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def set_retriever(r: Retriever | None) -> None:
    global _retriever
    _retriever = r
