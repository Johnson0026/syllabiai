"""Padhai ingestion pipeline (run offline, NOT on the server).

Step 1  parse the course study guide PDF -> modules, sessions, topics, links
Step 2  fetch every linked free page (politely, capped) and clean it to text
Step 3  write a versioned corpus snapshot   -> data/corpus.jsonl
Step 4  chunk the corpus with metadata      -> data/chunks.jsonl

Usage:
    python ingest/build_corpus.py --pdf path/to/guide.pdf [--max-pages 60] [--refresh]

Fetched HTML/PDF bytes are cached in data/raw/ (gitignored) so re-runs are fast.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.robotparser
from dataclasses import dataclass, field, asdict
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pdfplumber
import trafilatura
from bs4 import BeautifulSoup
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
USER_AGENT = "PadhaiStudyBot/1.0 (student RAG project; one-off fetch of free course links)"
CORPUS_VERSION = f"v1-{date.today().isoformat()}"

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4}
SESSION_RE = re.compile(r"^\d{1,2}(?:[–-]\d{1,2})?$")


# --------------------------------------------------------------------------
# Step 1: parse the study guide
# --------------------------------------------------------------------------
@dataclass
class SessionRow:
    module: str            # "Module II"
    module_title: str
    session: str           # "8" or "15–16"
    topic: str
    study_from: str
    links: list[dict] = field(default_factory=list)  # {url, anchor}


@dataclass
class Guide:
    intro: str = ""
    modules: dict[str, dict] = field(default_factory=dict)   # "Module II" -> {title, overview}
    sessions: list[SessionRow] = field(default_factory=list)
    core_refs: list[dict] = field(default_factory=list)      # {url, anchor, modules}
    other_links: list[dict] = field(default_factory=list)    # {url, anchor, section}
    tail_text: str = ""


def _lines(words, tol=3.0):
    """Group pdfplumber words into lines (by doctop) -> list of (doctop, x0, text)."""
    lines: list[list] = []
    for w in sorted(words, key=lambda w: (round(w["doctop"]), w["x0"])):
        if lines and abs(lines[-1][0] - w["doctop"]) <= tol and w["x0"] >= lines[-1][3]:
            lines[-1][2] += " " + w["text"]
            lines[-1][3] = w["x1"]
        else:
            lines.append([w["doctop"], w["x0"], w["text"], w["x1"]])
    return [(d, x, t) for d, x, t, _ in lines]


def parse_guide(pdf_path: Path) -> Guide:
    pdf = pdfplumber.open(str(pdf_path))
    words, links = [], []
    for page in pdf.pages:
        for w in page.extract_words():
            if w["top"] < 40 or w["top"] > page.height - 40:   # running header / footer
                continue
            words.append(w)
        for h in page.hyperlinks:
            links.append({"url": h["uri"], "anchor": (h.get("contents") or "").strip(),
                          "doctop": h["doctop"] + (h["bottom"] - h["top"]) / 2, "x0": h["x0"]})
    # drop the repeated table header row ("Session  Topic  Study from") on every page
    header_tops = {round(w["doctop"]) for w in words if w["text"] == "Session" and w["x0"] > 50}
    words = [w for w in words if round(w["doctop"]) not in header_tops]

    # --- walk the left margin to find module headings, session rows and resets
    markers = []  # (doctop, kind, value)
    for d, x, t in _lines([w for w in words if w["x0"] < 60]):
        first = t.split()[0]
        if x < 50:
            if first == "Module":
                markers.append((d, "module", t))
            elif first == "Prescribed":
                markers.append((d, "section", "Prescribed papers, books and certification prep"))
            elif first == "Exam":
                markers.append((d, "section", "Exam tips and self-testing"))
            else:
                markers.append((d, "reset", t))
        elif SESSION_RE.match(first):
            markers.append((d, "session", first))
    markers.sort()

    g = Guide()
    # Module headings can wrap over two lines; join with the next line.
    all_lines = _lines(words)
    def full_heading(doctop):
        idx = next(i for i, (d, _, _) in enumerate(all_lines) if abs(d - doctop) < 1)
        text = all_lines[idx][2]
        if text.count("(") > text.count(")") and idx + 1 < len(all_lines):
            text += " " + all_lines[idx + 1][2]
        return text

    # Row text: split words between consecutive markers into topic / study-from columns
    session_starts = [i for i, m in enumerate(markers) if m[1] == "session"]
    cur_module, cur_title = None, None
    for i, (d, kind, val) in enumerate(markers):
        if kind == "module":
            heading = full_heading(d)
            m = re.match(r"Module (I{1,3}|IV):\s*(.*?)\s*\(", heading)
            cur_module = f"Module {m.group(1)}"
            cur_title = m.group(2)
            # overview paragraph = left-margin lines until the next table header
            nxt = next((mm[0] for mm in markers[i + 1:] if mm[1] in ("session", "module")), 1e9)
            heading_lines = 2 if all_lines and heading != next(t for dd, _, t in all_lines if abs(dd - d) < 1) else 1
            para = [t for dd, x, t in all_lines if d - 1 < dd < nxt and x < 50][heading_lines:]
            g.modules[cur_module] = {"title": cur_title, "overview": " ".join(para)}
        elif kind == "session":
            end = markers[i + 1][0] if i + 1 < len(markers) else 1e9
            row_words = [w for w in words if d - 2 <= w["doctop"] < end - 2]
            topic = " ".join(w["text"] for w in row_words if 100 <= w["x0"] < 300)
            study = " ".join(w["text"] for w in row_words if w["x0"] >= 300 or (275 <= w["x0"] < 300 and cur_module == "Module IV"))
            if cur_module == "Module IV":  # this table is laid out with a narrower topic column
                topic = " ".join(w["text"] for w in row_words if 100 <= w["x0"] < 275)
            row = SessionRow(cur_module, cur_title, val, topic.strip(), study.strip())
            row.links = [{"url": l["url"], "anchor": l["anchor"]} for l in links
                         if d - 4 <= l["doctop"] < end - 1 and l["x0"] > 250]
            g.sessions.append(row)

    first_module = next(m[0] for m in markers if m[1] == "module")
    # Core references table (page 1, before Module I)
    for l in links:
        if l["doctop"] < first_module:
            row_words = [w for w in words if abs(w["doctop"] - l["doctop"]) < 22 and w["x0"] > 430]
            mods = " ".join(w["text"] for w in row_words)
            g.core_refs.append({"url": l["url"], "anchor": l["anchor"], "modules": mods})
    g.intro = " ".join(t for d, x, t in all_lines if d < first_module and x < 50
                       and not t.startswith(("LLM,", "Resources", "Core references")))

    # Links after the last session row, labelled by the nearest section marker above them
    last_session_end = None
    for i in session_starts:
        last_session_end = markers[i + 1][0] if i + 1 < len(markers) else 1e9
    section = "Module IV extra reading"
    sec_markers = [m for m in markers if m[1] == "section"]
    for l in links:
        if l["doctop"] >= last_session_end - 1:
            for sm in sec_markers:
                if sm[0] <= l["doctop"]:
                    section = sm[2]
            g.other_links.append({"url": l["url"], "anchor": l["anchor"], "section": section})
            section = "Module IV extra reading"
    tail_start = sec_markers[0][0] if sec_markers else 1e9
    g.tail_text = "\n".join(t for d, x, t in all_lines if d >= last_session_end - 2 and x < 300) if tail_start else ""
    return g


# --------------------------------------------------------------------------
# Step 2: polite fetching + cleaning
# --------------------------------------------------------------------------
_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}


def allowed_by_robots(client: httpx.Client, url: str) -> bool:
    host = urlparse(url).scheme + "://" + urlparse(url).netloc
    if host not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = client.get(host + "/robots.txt", timeout=10)
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            _robots[host] = rp
        except httpx.HTTPError:
            _robots[host] = None
    rp = _robots[host]
    return True if rp is None else rp.can_fetch(USER_AGENT, url)


def fetch(client: httpx.Client, url: str, refresh: bool) -> tuple[bytes, str] | None:
    key = hashlib.sha1(url.encode()).hexdigest()[:16]
    body_f, type_f = RAW / f"{key}.bin", RAW / f"{key}.type"
    if body_f.exists() and not refresh:
        return body_f.read_bytes(), type_f.read_text()
    if not allowed_by_robots(client, url):
        print(f"   robots.txt disallows {url}")
        return None
    try:
        r = client.get(url, timeout=25, follow_redirects=True)
    except httpx.HTTPError as e:
        print(f"   fetch error {url}: {e}")
        return None
    time.sleep(1.0)  # be polite: at most ~1 request per second
    if r.status_code != 200:
        print(f"   HTTP {r.status_code} {url}")
        return None
    ctype = r.headers.get("content-type", "")
    body_f.write_bytes(r.content)
    type_f.write_text(ctype)
    return r.content, ctype


def clean(body: bytes, ctype: str, url: str, max_chars: int) -> tuple[str, str]:
    """Return (title, clean_text)."""
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(body))
        title = (reader.metadata.title if reader.metadata and reader.metadata.title else "") or url.rsplit("/", 1)[-1]
        parts = []
        for page in reader.pages[:25]:
            parts.append(page.extract_text() or "")
            if sum(map(len, parts)) > max_chars:
                break
        text = "\n".join(parts)
    else:
        html = body.decode("utf-8", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")
        title = (soup.title.string or "").strip() if soup.title else url
        text = trafilatura.extract(html, include_links=False, include_tables=True, favor_recall=True) or ""
        if len(text) < 400:  # JS-heavy or unusual page: fall back to visible text
            for t in soup(["script", "style", "nav", "header", "footer", "noscript", "svg"]):
                t.decompose()
            text = soup.get_text("\n")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return re.sub(r"\s+", " ", title)[:200], text[:max_chars]


# --------------------------------------------------------------------------
# Step 4: chunking
# --------------------------------------------------------------------------
def chunk_text(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    """Recursive-style splitter: paragraphs -> sentences -> hard cut, packed to ~size chars
    with ~overlap chars carried over (the 1,000/200 setting from Session 8 of the guide)."""
    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            pieces.append(para)
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            while len(sent) > size:
                pieces.append(sent[:size])
                sent = sent[size - overlap:]
            if sent:
                pieces.append(sent)
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > size:
            chunks.append(cur)
            tail = cur[-overlap:]
            cut = tail.find(" ")
            cur = (tail[cut + 1:] if cut != -1 else tail) + " " + p
        else:
            cur = (cur + "\n" + p) if cur else p
    if cur.strip():
        chunks.append(cur)
    return [c.strip() for c in chunks if len(c.strip()) > 60]


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, type=Path)
    ap.add_argument("--max-pages", type=int, default=70, help="cap on fetched web pages")
    ap.add_argument("--max-chars", type=int, default=40000, help="cap on characters kept per page")
    ap.add_argument("--refresh", action="store_true", help="ignore the local fetch cache")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    guide = parse_guide(args.pdf)
    print(f"Parsed guide: {len(guide.modules)} modules, {len(guide.sessions)} session rows, "
          f"{len(guide.core_refs)} core links, {len(guide.other_links)} other links")
    (DATA / "syllabus.json").write_text(json.dumps({
        "version": CORPUS_VERSION, "intro": guide.intro, "modules": guide.modules,
        "sessions": [asdict(s) for s in guide.sessions], "core_refs": guide.core_refs,
        "other_links": guide.other_links}, indent=2, ensure_ascii=False))

    docs: list[dict] = []
    guide_name = "Course study guide (Dr Dipanjan Biswas)"
    # (a) the guide itself becomes documents: one per module + one per session row
    docs.append({"doc_id": "guide-intro", "kind": "guide", "title": f"{guide_name}: core references",
                 "url": "guide://core-references", "modules": [], "sessions": [],
                 "text": guide.intro + "\n\nCore references for the whole course:\n" + "\n".join(
                     f"- {r['anchor']} (modules {r['modules']}): {r['url']}" for r in guide.core_refs)})
    for mod, info in guide.modules.items():
        rows = [s for s in guide.sessions if s.module == mod]
        slug = mod.split()[1].lower()
        docs.append({"doc_id": f"guide-{slug}", "kind": "guide", "title": f"{guide_name}: {mod} overview",
                     "url": f"guide://module-{slug}", "modules": [mod], "sessions": [s.session for s in rows],
                     "text": f"{mod}: {info['title']}. {info['overview']}\nSessions in {mod}: " + "; ".join(
                         f"Session {s.session} ({s.topic})" for s in rows) + "."})
        for s in rows:  # one small document per session row, so "what is in session 8?" hits exactly
            docs.append({"doc_id": f"guide-{slug}-s{s.session}", "kind": "guide",
                         "title": f"{guide_name}: {mod}, Session {s.session}",
                         "url": f"guide://module-{slug}/session-{s.session}", "modules": [mod], "sessions": [s.session],
                         "text": f"{mod} ({info['title']}), Session {s.session}: {s.topic}. "
                                 f"Study from: {s.study_from}"})
    if guide.tail_text:
        docs.append({"doc_id": "guide-tail", "kind": "guide", "title": f"{guide_name}: prescribed reading and exam tips",
                     "url": "guide://exam-tips", "modules": [], "sessions": [], "text": guide.tail_text})

    # (b) the linked pages, deduplicated, each remembering which modules/sessions cite it
    link_meta: dict[str, dict] = {}
    def note(url, anchor, module=None, session=None, section=None):
        m = link_meta.setdefault(url, {"anchors": [], "modules": [], "sessions": [], "sections": []})
        if anchor and anchor not in m["anchors"]:
            m["anchors"].append(anchor)
        if module and module not in m["modules"]:
            m["modules"].append(module)
        if session and session not in m["sessions"]:
            m["sessions"].append(session)
        if section and section not in m["sections"]:
            m["sections"].append(section)
    for s in guide.sessions:
        for l in s.links:
            note(l["url"], l["anchor"], s.module, s.session)
    for r in guide.core_refs:
        for roman in re.findall(r"\b(IV|III|II|I)\b", r["modules"]):
            note(r["url"], r["anchor"], f"Module {roman}", section="Core references")
    for o in guide.other_links:
        note(o["url"], o["anchor"], "Module IV" if o["section"].startswith("Module IV") else None, section=o["section"])

    # Session-linked pages first (most useful), then core, then extra reading.
    ordered = sorted(link_meta, key=lambda u: (0 if link_meta[u]["sessions"] else 1 if link_meta[u]["modules"] else 2))
    print(f"{len(ordered)} unique links; fetching up to {args.max_pages}")
    fetched, seen_text = 0, {}
    with httpx.Client(headers={"User-Agent": USER_AGENT}) as client:
        for url in ordered:
            if fetched >= args.max_pages:
                break
            res = fetch(client, url, args.refresh)
            if not res:
                continue
            title, text = clean(*res, url=url, max_chars=args.max_chars)
            if len(text) < 300:
                print(f"   too little text from {url} ({len(text)} chars), skipped")
                continue
            digest = hashlib.sha1(text.encode()).hexdigest()
            if digest in seen_text:   # e.g. a URL that redirects to a page we already have
                print(f"   duplicate of {seen_text[digest]}, skipped {url}")
                continue
            seen_text[digest] = url
            fetched += 1
            meta = link_meta[url]
            docs.append({"doc_id": "web-" + hashlib.sha1(url.encode()).hexdigest()[:10], "kind": "web",
                         "title": title or meta["anchors"][0], "anchors": meta["anchors"], "url": url,
                         "modules": meta["modules"], "sessions": meta["sessions"], "sections": meta["sections"],
                         "text": text})
            print(f"  [{fetched:02d}] {len(text):>6} chars  {url}")

    with (DATA / "corpus.jsonl").open("w") as f:
        for d in docs:
            f.write(json.dumps({"corpus_version": CORPUS_VERSION, **d}, ensure_ascii=False) + "\n")

    n = 0
    with (DATA / "chunks.jsonl").open("w") as f:
        for d in docs:
            for i, c in enumerate(chunk_text(d["text"])):
                f.write(json.dumps({
                    "chunk_id": f"{d['doc_id']}#{i}", "doc_id": d["doc_id"], "kind": d["kind"],
                    "title": d["title"], "url": d["url"], "modules": d["modules"],
                    "sessions": d["sessions"], "text": c}, ensure_ascii=False) + "\n")
                n += 1
    print(f"Wrote {len(docs)} documents and {n} chunks (corpus {CORPUS_VERSION})")


if __name__ == "__main__":
    sys.exit(main())
