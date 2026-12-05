"""Padhai web API (FastAPI). Vercel runs this file as a Python serverless function;
locally run:  uvicorn app:app --reload  and open http://127.0.0.1:8000"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from pydantic_ai import ModelRetry, UnexpectedModelBehavior, UsageLimitExceeded  # noqa: F401
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
from padhai.agent import PRIMARY_MODEL, get_retriever, run_mode  # noqa: E402

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("padhai")
app = FastAPI(title="SyllabiAI", description="Syllabus-grounded study tutor (Pydantic AI + RAG)")

MAX_QUESTION_CHARS = 400
PER_IP_LIMIT = (int(os.getenv("PADHAI_PER_IP", "6")), 10 * 60)      # 6 questions / 10 minutes
PER_IP_DAILY = int(os.getenv("PADHAI_PER_IP_DAILY", "40"))
GLOBAL_DAILY = int(os.getenv("PADHAI_GLOBAL_DAILY", "400"))          # per warm instance
_hits: dict[str, deque] = defaultdict(deque)
_global: deque = deque()


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def check_rate(ip: str) -> None:
    """Sliding-window limiter kept in memory. On serverless each warm instance has its own
    memory, so this is a speed bump against abuse, not an exact global quota."""
    now = time.time()
    q = _hits[ip]
    while q and now - q[0] > 86400:
        q.popleft()
    while _global and now - _global[0] > 86400:
        _global.popleft()
    recent = sum(1 for t in q if now - t < PER_IP_LIMIT[1])
    if recent >= PER_IP_LIMIT[0]:
        wait = int(PER_IP_LIMIT[1] - (now - [t for t in q if now - t < PER_IP_LIMIT[1]][0])) + 1
        raise HTTPException(429, f"Easy there! You can ask {PER_IP_LIMIT[0]} questions every 10 minutes. Try again in {wait // 60 + 1} min.")
    if len(q) >= PER_IP_DAILY or len(_global) >= GLOBAL_DAILY:
        raise HTTPException(429, "Today's question budget for this demo is used up. Please come back tomorrow.")
    q.append(now)
    _global.append(now)


class AskRequest(BaseModel):
    mode: Literal["ask", "quiz", "exam"] = "ask"
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)

    @field_validator("question")
    @classmethod
    def strip(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 3:
            raise ValueError("question is too short")
        return v


@app.get("/api/health")
def health():
    r = get_retriever()
    return {"ok": True, "chunks": len(r.chunks), "model": PRIMARY_MODEL}


@app.get("/api/syllabus")
def syllabus():
    return json.loads((ROOT / "data" / "syllabus.json").read_text())


def _is_rate_limit(exc: BaseException) -> bool:
    text = str(exc).lower()
    if isinstance(exc, FallbackExceptionGroup):
        return any(_is_rate_limit(e) for e in exc.exceptions)
    return "rate_limit" in text or "429" in text or "413" in text or "tokens per minute" in text


@app.post("/api/ask")
async def ask(body: AskRequest, request: Request):
    check_rate(client_ip(request))
    t0 = time.time()
    try:
        output, deps, model_name = await run_mode(body.mode, body.question)
    except (FallbackExceptionGroup, ModelAPIError) as e:
        log.warning("model error: %s", e)
        if _is_rate_limit(e):
            return JSONResponse(status_code=503, content={"detail": "The free Groq quota is busy right now (rate limit). Please wait about a minute and try again."})
        return JSONResponse(status_code=502, content={"detail": "The language model is not responding right now. Please try again shortly."})
    except UsageLimitExceeded:
        return JSONResponse(status_code=422, content={"detail": "That question needed too many steps. Try asking something more specific."})
    except UnexpectedModelBehavior as e:
        log.warning("grounding failed: %s", e)
        return JSONResponse(status_code=422, content={"detail": "I couldn't produce an answer whose citations check out against the course material, so I'm not showing one. Try rephrasing."})
    return {
        "mode": body.mode,
        "result": output.model_dump(),
        "trace": {"searches": deps.queries, "chunks_seen": len(deps.seen),
                  "model": model_name, "seconds": round(time.time() - t0, 1)},
    }


# Local dev: serve the UI from FastAPI. On Vercel the public/ folder is served by the CDN.
app.mount("/", StaticFiles(directory=ROOT / "public", html=True, check_dir=False), name="ui")
