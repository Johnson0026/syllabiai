# SyllabiAI — Viva Reference

**Author:** Johnson Pillai (Roll No: 150096724110)

## Quick Summary
SyllabiAI is a syllabus-grounded study tutor built with Pydantic AI and FastAPI. It answers questions, generates MCQs, and formats exam-style answers strictly from a versioned course snapshot (`data/chunks.jsonl`), validating every citation verbatim before returning it.

## Key Design Decisions
- **Pydantic AI (`padhai/agent.py`)**: Uses a single `build_agent` factory with `Agent(output_type=...)` for `TutorAnswer`, `Quiz`, and `ExamAnswer`, `@agent.tool` (`search_course_material`), `TutorDeps` dependency injection, `FallbackModel`, `UsageLimits`, and `@agent.output_validator` with `ModelRetry`.
- **BM25 Retriever (`padhai/retriever.py`)**: Custom zero-dependency BM25 implementation with stemming, title indexing, syllabus module/session boosts, and a per-source cap to ensure diverse citations.
- **Offline Snapshot (`ingest/build_corpus.py`)**: Parses the syllabus PDF with `pdfplumber`, fetches linked pages respectfully, cleans text with `trafilatura`, and chunks into 1,000-character segments with 200-character overlap.
