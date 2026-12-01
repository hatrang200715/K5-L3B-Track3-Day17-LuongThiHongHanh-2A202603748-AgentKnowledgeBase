"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    canonical_question = canon(question)
    seeds: list[str] = []

    label_nodes = []
    for node_id, attrs in g.nodes(data=True):
        if attrs.get("type") not in {"Symbol", "Feature", "Method", "Option", "Event",
                                     "Library", "Mode", "Component", "Value"}:
            continue
        label = canon(attrs.get("label", ""))
        if not label:
            continue
        label_nodes.append((node_id, label))

    for node_id, label in sorted(label_nodes, key=lambda pair: (-len(pair[1]), pair[1])):
        words = re.findall(r"[a-z0-9]+", label)
        if len(words) == 1 and len(words[0]) < 4:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(label)}(?![a-z0-9])", canonical_question):
            if node_id not in seeds:
                seeds.append(node_id)

    retriever = get_retriever()
    for chunk in retriever.search(question, k_pages * 4):
        node_id = f"page:{chunk['slug']}"
        if node_id in g and node_id not in seeds:
            seeds.append(node_id)
        if sum(s.startswith("page:") for s in seeds) >= k_pages:
            break
    return seeds


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seeds = [node for node in start if node in g]
    visited = set(seeds)
    traversed: dict[tuple[str, str, str, str], tuple] = {}
    queue = deque((node, 0) for node in seeds)

    def edge_key(u: str, v: str, data: dict) -> tuple[str, str, str, str]:
        return (
            u,
            v,
            str(data.get("relation", "")),
            str(data.get("source", "")),
        )

    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        if g.degree(node) > HUB_DEGREE and node not in seeds:
            continue

        for u, v, data in list(g.out_edges(node, data=True)) + list(g.in_edges(node, data=True)):
            if data.get("relation") in SKIP_RELATIONS:
                continue
            traversed[edge_key(u, v, data)] = (u, v, data)
            neighbor = v if u == node else u
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))

    return visited, list(traversed.values())


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    question_tokens = set(tokenize(question))
    allowed_relations = {"RELATED", "LINKS_TO", "MENTIONS"}
    candidate_facts = []
    for u, v, data in edges:
      if u not in nodes or v not in nodes:
          continue
      relation = data.get("relation", "")
      layer = data.get("layer", "")
      if layer != "llm" and relation not in allowed_relations:
          continue
      candidate_facts.append((u, v, data))

    candidate_facts.sort(
      key=lambda edge: _edge_score(edge[2], question_tokens, g, edge[0], edge[1]),
      reverse=True,
    )
    kept = candidate_facts[:MAX_FACTS]

    lines = []
    page_counts: dict[str, int] = {}
    for u, v, data in kept:
      source = str(data.get("source", "") or "")
      if not source:
          source = "derived"
      evidence = str(data.get("evidence", "") or "").strip()
      suffix = f' "{evidence}"' if evidence else ""
      lines.append(
          f"{_label(g, u)} -[{data.get('relation', '')}]-> {_label(g, v)}"
          f"   [{source}]{suffix}"
      )

      for node_id in (u, v):
          if node_id.startswith("page:"):
              slug = node_id[len("page:"):]
              page_counts[slug] = page_counts.get(slug, 0) + 1

    ranked_pages = sorted(page_counts, key=lambda slug: (-page_counts[slug], slug))[:MAX_PAGES]
    passages = []
    retriever = get_retriever()
    chunks = retriever.search(question, 20)
    for slug in ranked_pages:
      chunk = next((c for c in chunks if c["slug"] == slug), None)
      if chunk is None:
          chunk = next((c for c in retriever.chunks if c["slug"] == slug), None)
      if chunk is not None:
          passages.append(f"[{slug}] {chunk['text']}")

    sections = []
    if lines:
      sections.append("Facts:\n" + "\n".join(lines))
    if passages:
      sections.append("Passages:\n" + "\n".join(passages))
    context = "\n\n".join(sections)
    return context, ranked_pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
