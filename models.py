"""
models.py
---------
Pydantic data contracts for the Resume Intelligence Platform.

Every object that flows between the UI, the pipeline, the LLM layer and the
vector store is validated against one of these schemas.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class JobDescription(BaseModel):
    """A parsed job description."""

    title: str = "Untitled Role"
    raw_text: str
    required_skills: list[str] = Field(default_factory=list)


class Resume(BaseModel):
    """A candidate resume. Skills are populated lazily, only if shortlisted."""

    candidate_name: str
    source_file: str
    raw_text: str
    skills: list[str] = Field(default_factory=list)
    experience_years: float = 0.0
    embedding: list[float] | None = None


class CandidateAnalysis(BaseModel):
    """Typed contract for the single combined LLM call (Stage 2).

    The model output is untrusted JSON, so `from_llm` coerces every field to its
    declared type and clamps the score, rather than trusting the LLM to behave.
    Keeping this separate from RankResult means the expensive analysis can be
    cached and reused while only the cheap blended score is recomputed.
    """

    skills: list[str] = Field(default_factory=list)
    experience_years: float = 0.0
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    gap_score: float = 0.0                   # 0-100, LLM judgment of fit
    recommendation: str = ""
    summary: str = ""

    @classmethod
    def from_llm(cls, data: dict) -> "CandidateAnalysis":
        """Build a validated analysis from a raw, possibly-malformed LLM dict."""

        def _strings(value) -> list[str]:
            return [s for s in (value or []) if isinstance(s, str)]

        def _number(value) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0

        return cls(
            skills=_strings(data.get("skills")),
            experience_years=_number(data.get("experience_years")),
            matched_skills=_strings(data.get("matched_skills")),
            missing_skills=_strings(data.get("missing_skills")),
            gap_score=max(0.0, min(100.0, _number(data.get("gap_score")))),
            recommendation=str(data.get("recommendation") or ""),
            summary=str(data.get("summary") or ""),
        )


class RankResult(BaseModel):
    """The final scored output shown to the recruiter for one candidate."""

    candidate_name: str
    source_file: str
    final_score: float                       # 0-100, hybrid score
    semantic_score: float                    # 0-100, embedding similarity
    gap_score: float                         # 0-100, LLM judgment
    skills: list[str] = Field(default_factory=list)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    recommendation: str = ""
    summary: str = ""
