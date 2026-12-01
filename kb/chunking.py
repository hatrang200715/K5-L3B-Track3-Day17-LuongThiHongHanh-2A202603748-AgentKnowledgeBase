"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """One chunk per section, text prefixed with its breadcrumb.

    Rules:
      * A heading line (`## Foo`) starts a new section. Lines inside ``` code fences are
        never headings (code comments often start with '#').
      * The breadcrumb is the page title followed by the *current* H2/H3/... path, e.g.
        "Combos > Arrangements > Lens". The H1 is the page title, do not repeat it.
      * Skip sections whose body (without the breadcrumb) is empty.
      * If a section is longer than `max_chars`, split it on blank lines into pieces of at
        most ~max_chars, each piece keeping the same breadcrumb.
      * Chunk text = breadcrumb + "\\n\\n" + body. Use _chunk() to build the dict.
    """
    out: list[dict] = []
    path: list[tuple[int, str]] = []
    body_lines: list[str] = []
    in_code = False
    title = page["title"]
    i = 0

    def breadcrumb() -> str:
        names = [title] + [text for _, text in path]
        return " > ".join(names)

    def split_body(body: str, limit: int) -> list[str]:
        if len(body) <= limit:
            return [body]

        pieces: list[str] = []
        current = ""
        paragraphs = re.split(r"\n[ \t]*\n+", body)

        def append_part(part: str) -> None:
            nonlocal current
            if not part:
                return
            if len(part) <= limit:
                if current and len(current) + 2 + len(part) > limit:
                    pieces.append(current)
                    current = ""
                current = part if not current else current + "\n\n" + part
                return

            if current:
                pieces.append(current)
                current = ""
            start = 0
            while start < len(part):
                end = min(start + limit, len(part))
                if end < len(part):
                    cut = part.rfind(" ", start, end + 1)
                    if cut > start:
                        end = cut
                piece = part[start:end].strip()
                if piece:
                    pieces.append(piece)
                start = end
                while start < len(part) and part[start].isspace():
                    start += 1

        for paragraph in paragraphs:
            append_part(paragraph.strip())

        if current:
            pieces.append(current)
        return pieces or [body[:limit]]

    def flush() -> None:
        nonlocal i
        crumb = breadcrumb()
        body = "\n".join(body_lines).strip()
        if not body:
            body_lines.clear()
            return

        body_limit = max(1, max_chars - len(crumb) - 2)
        for piece in split_body(body, body_limit):
            text = crumb + "\n\n" + piece
            out.append(_chunk(page, i, crumb, text))
            i += 1
        body_lines.clear()

    for line in page["markdown"].splitlines():
        if re.match(r"^\s*```", line):
            in_code = not in_code
            body_lines.append(line)
            continue

        if not in_code:
            heading = _HEADING.match(line)
            if heading:
                level = len(heading.group(1))
                heading_text = heading.group(2).strip()
                flush()

                if level == 1:
                    path.clear()
                else:
                    path[:] = [(n, text) for n, text in path if n < level]
                    path.append((level, heading_text))
                continue

        body_lines.append(line)

    flush()
    return out


def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
