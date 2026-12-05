"""A small, honest evaluation of Padhai.

Part A (no LLM, free): retrieval hit rate. For each question we know which source(s) in the
course reading should answer it. Hit@k = at least one gold source is in the top-k BM25 results.

Part B (uses Groq): run the real agent and measure
  * citation validity   - share of returned citations whose quote is re-checked verbatim in its chunk
  * gold-source cited   - did the answer cite one of the expected sources?
  * honest refusals     - for off-syllabus questions, did it say "not in the course material"?
  * retries             - how often the grounding validator had to send the model back (ModelRetry)

Usage:  python eval/run_eval.py            (both parts, writes eval/results.md + eval/results.json)
        python eval/run_eval.py --no-llm   (part A only)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic_ai import capture_run_messages  # noqa: E402
from pydantic_ai.messages import RetryPromptPart  # noqa: E402

from padhai.agent import LIMITS, TutorDeps, ask_agent, get_model, get_retriever, quote_is_grounded  # noqa: E402

# (question, gold URL fragments, in_scope)
CASES = [
    ("What chunk size and overlap does the course recommend for recursive splitting?", ["session-8", "chunking-strategies", "langchain/rag"], True),
    ("What are the two stages of a RAG pipeline?", ["understanding/rag", "2005.11401", "module-ii", "what-is-retrieval-augmented"], True),
    ("What does the faithfulness metric measure in Ragas?", ["ragas", "session-11"], True),
    ("How does LoRA reduce the number of trainable parameters?", ["2106.09685", "chapter11"], True),
    ("What is RLHF and why is a reward model needed?", ["blog/rlhf"], True),
    ("What is the difference between direct and indirect prompt injection?", ["llm01-prompt-injection"], True),
    ("What is excessive agency in LLM applications and how can it be mitigated?", ["excessive-agency"], True),
    ("What three primitives does an MCP server expose?", ["modelcontextprotocol", "module-iii"], True),
    ("What is the ReAct pattern for agents?", ["2210.03629", "lilianweng", "agents-course", "session-17"], True),
    ("How does HNSW speed up nearest neighbour search?", ["1603.09320", "milvus", "faiss"], True),
    ("What is HyDE in advanced RAG?", ["2212.10496", "session-13"], True),
    ("What does the attention mechanism in a transformer do?", ["1706.03762", "chapter1/4", "chapter1/6"], True),
    ("What is temperature when sampling from an LLM?", ["promptingguide", "prompt-engineering", "chapter1/8", "chapter2"], True),
    ("Who won the 2022 FIFA World Cup?", [], False),
    ("What is the recipe for paneer butter masala?", [], False),
]


def gold_hit(urls: list[str], gold: list[str]) -> bool:
    return any(g in u for u in urls for g in gold)


def part_a(k: int = 4) -> list[dict]:
    r = get_retriever()
    rows = []
    for q, gold, in_scope in CASES:
        if not in_scope:
            continue
        urls = [h.chunk.url for h in r.search(q, k=10)]
        rank = next((i + 1 for i, u in enumerate(urls) if gold_hit([u], gold)), None)
        rows.append({"question": q, "hit": rank is not None and rank <= k, "rank": rank, "top": urls[:k]})
    return rows


async def part_b(pause: float) -> list[dict]:
    rows = []
    for i, (q, gold, in_scope) in enumerate(CASES):
        deps = TutorDeps(retriever=get_retriever())
        t0 = time.time()
        row = {"question": q, "in_scope": in_scope}
        with capture_run_messages() as msgs:
            try:
                res = await ask_agent.run(q, deps=deps, model=get_model(), usage_limits=LIMITS)
                out = res.output
                retries = sum(isinstance(p, RetryPromptPart) for m in res.all_messages() for p in getattr(m, "parts", []))
                valid = [quote_is_grounded(c.quote, deps.seen[c.chunk_id].text) for c in out.citations if c.chunk_id in deps.seen]
                row.update(ok=True, said_in_scope=out.in_course_material, n_citations=len(out.citations),
                           n_valid=sum(valid), gold_cited=gold_hit([c.url for c in out.citations], gold) if in_scope else None,
                           retries=retries, searches=deps.queries, confidence=out.confidence)
            except Exception as e:  # count failures honestly instead of hiding them
                reasons = [str(p.content)[:200] for m in msgs for p in getattr(m, "parts", []) if isinstance(p, RetryPromptPart)]
                row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:160]}", retry_reasons=reasons)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"[{i + 1}/{len(CASES)}] {row.get('ok')} {q[:60]}", flush=True)
        await asyncio.sleep(pause)  # stay under Groq's free-tier tokens-per-minute limit
    return rows


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "n/a"


def report(a: list[dict], b: list[dict] | None) -> str:
    lines = ["# Padhai evaluation results", "",
             f"Run on {time.strftime('%Y-%m-%d')} with `python eval/run_eval.py`. "
             f"{len(CASES)} questions: {sum(c[2] for c in CASES)} from the syllabus, {sum(not c[2] for c in CASES)} deliberately off-syllabus.", "",
             "## A. Retrieval (BM25 only, no LLM)", "",
             f"**Hit@1: {pct(sum(r['rank'] == 1 for r in a), len(a))}**, "
             f"**Hit@4: {pct(sum(r['hit'] for r in a), len(a))}** (a gold source is in the top 4 chunks the agent sees per search), "
             f"**MRR@10: {sum(1 / r['rank'] for r in a if r['rank']) / len(a):.2f}**.", "",
             "Gold sources are the pages the study guide lists for that topic. The gold lists are generous (any of several "
             "relevant pages counts), so treat these as an optimistic sanity check, not a benchmark.", "",
             "| Question | Rank of first gold source |", "|---|---|"]
    lines += [f"| {r['question']} | {r['rank'] or '>10'} |" for r in a]
    if b:
        ok = [r for r in b if r["ok"]]
        ins = [r for r in ok if r["in_scope"]]
        outs = [r for r in ok if not r["in_scope"]]
        n_c = sum(r["n_citations"] for r in ok)
        n_v = sum(r["n_valid"] for r in ok)
        lines += ["", "## B. Full agent (Pydantic AI + Groq)", "",
                  f"- Runs completed without error: **{pct(len(ok), len(b))}**",
                  f"- Citation validity (quote re-found verbatim in its chunk): **{pct(n_v, n_c)}**",
                  f"- In-syllabus questions answered with a verified citation: **{pct(sum(r['said_in_scope'] and r['n_valid'] > 0 for r in ins), len(ins))}**",
                  f"- Answer cited an expected gold source: **{pct(sum(bool(r['gold_cited']) for r in ins), len(ins))}**",
                  f"- Off-syllabus questions honestly refused: **{pct(sum(not r['said_in_scope'] for r in outs), len(outs))}**",
                  f"- Runs where the grounding validator forced at least one retry (ModelRetry): **{pct(sum(r['retries'] > 0 for r in ok), len(ok))}**",
                  f"- Average searches per question: **{sum(len(r['searches']) for r in ok) / max(len(ok), 1):.1f}**", "",
                  "| Question | In course? | Citations (valid) | Gold cited | Retries | Searches | Time |", "|---|---|---|---|---|---|---|"]
        for r in b:
            if not r["ok"]:
                lines.append(f"| {r['question']} | error: {r['error'][:60]} | | | | | {r['seconds']}s |")
                continue
            gold = "-" if r["gold_cited"] is None else ("yes" if r["gold_cited"] else "no")
            lines.append(f"| {r['question']} | {'yes' if r['said_in_scope'] else 'no'} | {r['n_citations']} ({r['n_valid']}) | {gold} | "
                         f"{r['retries']} | {len(r['searches'])} | {r['seconds']}s |")
        lines += ["", "Note: citation validity is ~100% by design, because an answer with a bad quote is sent back to the "
                  "model (ModelRetry) and never returned. The interesting numbers are how often that retry was needed and "
                  "whether the right source was found."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--pause", type=float, default=20.0)
    args = ap.parse_args()
    a = part_a()
    b = None if args.no_llm else asyncio.run(part_b(args.pause))
    (ROOT / "eval" / "results.json").write_text(json.dumps({"retrieval": a, "agent": b}, indent=2))
    (ROOT / "eval" / "results.md").write_text(report(a, b))
    print(report(a, b))
