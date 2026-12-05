# SyllabiAI — Syllabus-Grounded Study Tutor (Pydantic AI + RAG)

**Author:** Johnson Pillai (Roll No: 150096724110) · **Course:** B.Tech CSE, ITM Skills University  
**Assignment:** Pydantic AI using RAG  
**Repository:** https://github.com/Johnson0026/syllabiai

SyllabiAI is a retrieval-augmented study assistant built with **Pydantic AI** and **FastAPI** for the *LLM, RAG & Agentic AI* course. Every answer is grounded in the versioned course syllabus snapshot (`data/chunks.jsonl`), and every citation is verified verbatim against retrieved chunks before reaching the user.

---

## Key Features

- **Three Study Modes (`padhai/schemas.py`)**:
  - **Ask**: Returns a structured `TutorAnswer` with verified citations, module/session tags, confidence level, and follow-up prompts.
  - **Quiz me**: Generates a `Quiz` of 3–5 MCQs with 4 options, answer key, explanation, and source citations.
  - **Exam answer**: Produces an `ExamAnswer` formatted with definition, key points, example, conclusion, and citations.
- **Pydantic AI Agent (`padhai/agent.py`)**: Uses `Agent(output_type=...)`, `@agent.tool` (`search_course_material`), dependency injection (`TutorDeps`), `UsageLimits`, `FallbackModel` across Groq models, and `@agent.output_validator` with `ModelRetry` to reject unverified citations.
- **Syllabus-Aware BM25 Retriever (`padhai/retriever.py`)**: Lightweight, zero-ML-dependency BM25 scorer with stemming, title indexing, module/session boosting, and per-source diversity caps.

---

## Project Structure

| Path | Purpose |
|---|---|
| `app.py` | FastAPI server, rate limiting, and static UI hosting |
| `padhai/agent.py` | Pydantic AI agent factory, search tool, and grounding validator |
| `padhai/retriever.py` | Hand-crafted BM25 retriever with syllabus metadata boosts |
| `padhai/schemas.py` | Strict Pydantic output models (`TutorAnswer`, `Quiz`, `ExamAnswer`) |
| `ingest/build_corpus.py` | Offline PDF & web ingestion pipeline |
| `data/` | Versioned syllabus index (`syllabus.json`, `corpus.jsonl`, `chunks.jsonl`) |
| `public/` | Forest-teal web UI (`index.html`, `styles.css`, `app.js`) |
| `eval/` | Evaluation runner and results |

---

## Running Locally

```bash
git clone https://github.com/Johnson0026/syllabiai.git
cd syllabiai
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY="your_groq_api_key"
uvicorn app:app --port 8000
```

Open `http://127.0.0.1:8000` in your browser.
