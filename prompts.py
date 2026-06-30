"""
prompts.py
----------
All LLM prompt templates, decoupled from logic so they can be versioned and
tuned without touching the pipeline.

Performance note: the platform makes at most ONE LLM call per shortlisted
candidate. ANALYZE_PROMPT does skill extraction, JD matching, gap analysis and
summary generation in a single structured call.
"""

# --- Ingestion: extract required skills from a job description ----------------
JD_EXTRACT_PROMPT = """You are an expert technical recruiter parsing a job description.

Extract the following and return ONLY valid JSON:
{{
  "title": "the job title",
  "required_skills": ["the key required and preferred skills, deduplicated"]
}}

Job description:
\"\"\"
{jd_text}
\"\"\"
"""

# --- The one combined per-candidate call -------------------------------------
# Extracts skills + matches against the JD + scores the gap + writes a summary,
# all in a single JSON response. This is the core speed optimization.
ANALYZE_PROMPT = """You are a technical recruiter evaluating ONE candidate against a role.

Job title: {job_title}
Required skills: {required_skills}

Candidate resume:
\"\"\"
{resume_text}
\"\"\"

Do all of the following in one pass and return ONLY valid JSON:
{{
  "skills": ["the candidate's concrete technical and professional skills"],
  "experience_years": <number, total years of professional experience>,
  "matched_skills": ["required skills the candidate clearly has"],
  "missing_skills": ["required skills the candidate appears to lack"],
  "gap_score": <integer 0-100, where 100 = perfect fit (skill overlap + experience)>,
  "recommendation": "one concise sentence: shortlist, maybe, or reject, with reason",
  "summary": "exactly 3 sentences covering strengths, the key gap, and a fit verdict"
}}
"""
