"""Typed outputs of the Padhai agents. Pydantic AI turns these classes into the JSON schema
the LLM must fill, and validates whatever comes back against them."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ModuleName = Literal["Module I", "Module II", "Module III", "Module IV"]
Confidence = Literal["high", "medium", "low"]


class Citation(BaseModel):
    chunk_id: str = Field(description="The [id] of a search result you used, exactly as shown, e.g. 'web-1a2b3c#4'.")
    quote: str = Field(description="A short sentence copied WORD FOR WORD from that search result (15-250 characters).")
    # Filled in by the server from the chunk itself, so the model can never invent a URL.
    source_title: str = Field(default="", description="Leave empty; filled in automatically.")
    url: str = Field(default="", description="Leave empty; filled in automatically.")


class TutorAnswer(BaseModel):
    in_course_material: bool = Field(description="False if the search results do not cover the question.")
    answer: str = Field(description="Clear answer for a B.Tech student, 80-220 words. If not in the course material, say so honestly.")
    citations: list[Citation] = Field(default_factory=list, max_length=5)
    module: ModuleName | None = Field(default=None, description="Syllabus module this belongs to, if known.")
    session: str | None = Field(default=None, description="Session number from the syllabus, e.g. '8' or '15–16'.")
    confidence: Confidence
    follow_up_questions: list[str] = Field(default_factory=list, max_length=3)


class MCQ(BaseModel):
    question: str
    options: list[str] = Field(min_length=4, max_length=4, description="Exactly four options, one correct.")
    correct_option: int = Field(ge=0, le=3, description="Index (0-3) of the correct option.")
    explanation: str = Field(description="Why the correct option is right, in 1-3 sentences.")
    citation: Citation


class Quiz(BaseModel):
    module: ModuleName | None = None
    topic: str
    questions: list[MCQ] = Field(min_length=3, max_length=5)


class ExamAnswer(BaseModel):
    in_course_material: bool
    question: str
    definition: str = Field(description="A crisp 1-2 sentence definition to open the answer.")
    key_points: list[str] = Field(min_length=3, max_length=7, description="The points an examiner looks for.")
    example: str | None = Field(default=None, description="A short example or use case.")
    conclusion: str
    citations: list[Citation] = Field(default_factory=list, max_length=6)
    module: ModuleName | None = None
    session: str | None = None
    confidence: Confidence
