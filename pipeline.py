"""
pipeline.py
-----------
The brain of the platform. UI-agnostic functions, one concern each.

SPEED MODEL:
    The only slow operations are LLM calls. Embedding + ChromaDB are ~instant.
    All LLM work is gated behind retrieval:
        Ingestion  -> NO LLM. Extract text, chunk it, embed it.          (fast)
        Stage 1    -> embed the JD, retrieve best chunks from Chroma.    (fast)
        Stage 2    -> ONE combined LLM call per shortlisted candidate.    (slow)
    LLM cost is bounded by top_k, NOT by how many resumes are uploaded.

    Three further speed levers added in this version:
      * analysis is split from scoring, so re-weighting (the UI slider, or an
        eval sweep) recomputes the blend with ZERO new LLM calls;
      * `_analyze_raw` is lru-cached on its exact prompt, so the same
        (resume, JD) pair never costs two calls;
      * the per-candidate calls run on a thread pool (helps when the Ollama
        server is started with OLLAMA_NUM_PARALLEL > 1).

RETRIEVAL QUALITY (for complex / multi-domain resumes):
    A resume that spans several domains (AI, backend, analytics...) produces a
    diluted single embedding, and MiniLM only reads ~256 tokens, so later
    sections (often the skills block) never reach the vector. We fix this with
    CHUNKED, MAX-POOLED retrieval: each resume is split into sections, every
    section is embedded, and a resume is scored by its BEST-matching chunk.
    A strong backend section is no longer drowned out by unrelated experience.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import ollama

from config import settings
from models import CandidateAnalysis, JobDescription, RankResult, Resume
from prompts import ANALYZE_PROMPT, JD_EXTRACT_PROMPT

# --- Logging -----------------------------------------------------------------
log = logging.getLogger("resume_intelligence")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
    log.addHandler(_handler)
log.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))


# =============================================================================
# LLM layer  (Ollama) -- reasoning disabled for speed
# =============================================================================
def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _chat(prompt: str, json_mode: bool = False, max_tokens: int | None = None) -> str:
    """Single-turn call. Speed levers: /no_think + think=False, num_predict cap,
    keep_alive (model stays warm between calls)."""
    max_tokens = max_tokens or settings.analyze_max_tokens
    kwargs = dict(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": "/no_think"},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": settings.llm_temperature, "num_predict": max_tokens},
        keep_alive=settings.keep_alive,
    )
    if json_mode:
        kwargs["format"] = "json"
    try:
        resp = ollama.chat(think=False, **kwargs)
    except TypeError:  # older ollama clients don't accept think=
        resp = ollama.chat(**kwargs)
    return _strip_think(resp["message"]["content"])


def _loads(raw: str) -> dict:
    """Best-effort JSON parse: try strict, then recover the first {...} block."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def _chat_json(prompt: str, max_tokens: int | None = None) -> dict:
    return _loads(_chat(prompt, json_mode=True, max_tokens=max_tokens))


@lru_cache(maxsize=256)
def _analyze_raw(prompt: str) -> str:
    """The single per-candidate call, cached on its exact prompt.

    The prompt fully encodes (job title, required skills, resume text), so it is
    a perfect cache key: the same candidate against the same role is computed
    once. This is what makes the weight slider and eval sweeps instant.
    """
    return _chat(prompt, json_mode=True, max_tokens=settings.analyze_max_tokens)


def clear_analysis_cache() -> None:
    """Drop cached LLM analyses (e.g. after changing the model or prompt)."""
    _analyze_raw.cache_clear()


# =============================================================================
# Ingestion  (NO LLM)
# =============================================================================
def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        import fitz  # PyMuPDF

        with fitz.open(stream=data, filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc)
    if name.endswith(".docx"):
        import docx2txt

        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            return docx2txt.process(tmp_path) or ""
        finally:
            os.unlink(tmp_path)  # clean up the temp file
    return data.decode("utf-8", errors="ignore")


def _guess_name(text: str, filename: str) -> str:
    """LLM-free name guess: first short, digit-free, email-free line."""
    for line in text.splitlines():
        line = line.strip()
        if 2 <= len(line) <= 40 and not any(c.isdigit() for c in line) and "@" not in line:
            return line
    return filename.rsplit(".", 1)[0].replace("_", " ").title()


def _chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Pack non-empty lines into ~size-char chunks with a little overlap.

    Line-based packing keeps section boundaries (Skills, Projects, Experience)
    mostly intact, which is what makes max-pooled retrieval effective.
    """
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    chunks, cur = [], ""
    for ln in lines:
        if len(cur) + len(ln) + 1 > size and cur:
            chunks.append(cur)
            cur = (cur[-overlap:] + " " + ln).strip()
        else:
            cur = (cur + " " + ln).strip()
    if cur:
        chunks.append(cur)
    return chunks or [text[:size]]


def parse_resume(filename: str, data: bytes) -> Resume:
    """Ingest a resume -- text extraction + name heuristic only, NO LLM."""
    text = extract_text(filename, data)
    return Resume(candidate_name=_guess_name(text, filename), source_file=filename, raw_text=text)


def parse_jd(jd_text: str) -> JobDescription:
    """Ingest a job description (1 LLM call, once per run)."""
    parsed = _chat_json(JD_EXTRACT_PROMPT.format(jd_text=jd_text[:6000]), max_tokens=settings.jd_max_tokens)
    return JobDescription(
        title=parsed.get("title") or "Untitled Role",
        raw_text=jd_text,
        required_skills=[s for s in parsed.get("required_skills", []) if isinstance(s, str)],
    )


# =============================================================================
# Retrieval layer  (chunked embeddings + ChromaDB, max-pooled per resume)
# =============================================================================
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embed_model)


def get_collection():
    import chromadb

    if settings.chroma_persist:
        client = chromadb.PersistentClient(path=settings.chroma_path)
    else:
        client = chromadb.EphemeralClient()
    return client.get_or_create_collection(
        name=settings.collection_name, metadata={"hnsw:space": "cosine"}
    )


def corpus_fingerprint(resumes: list[Resume]) -> str:
    """Stable hash of the uploaded corpus (filename + length per resume)."""
    h = hashlib.sha256()
    for r in sorted(resumes, key=lambda x: x.source_file):
        h.update(r.source_file.encode("utf-8"))
        h.update(str(len(r.raw_text)).encode("utf-8"))
    return h.hexdigest()[:16]


def _fingerprint_path() -> str:
    return os.path.join(settings.chroma_path, ".corpus_fingerprint")


def _read_fingerprint() -> str:
    try:
        with open(_fingerprint_path(), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def _write_fingerprint(fp: str) -> None:
    try:
        os.makedirs(settings.chroma_path, exist_ok=True)
        with open(_fingerprint_path(), "w", encoding="utf-8") as f:
            f.write(fp)
    except OSError as e:
        log.warning("Could not persist corpus fingerprint: %s", e)


def build_index(collection, embedder, resumes: list[Resume]) -> None:
    """Chunk every resume, embed each chunk, and load all chunks into the store.
    Each chunk's metadata points back to its parent resume. Idempotent.

    When persistence is on and the corpus is unchanged (fingerprint match), the
    expensive re-embed is skipped entirely.
    """
    fp = corpus_fingerprint(resumes)
    if settings.chroma_persist and collection.count() > 0 and _read_fingerprint() == fp:
        log.info("Corpus unchanged - reusing persisted index (%d chunks).", collection.count())
        return

    existing = collection.get().get("ids", [])
    if existing:
        collection.delete(ids=existing)

    ids, docs, metas = [], [], []
    for i, r in enumerate(resumes):
        for j, chunk in enumerate(_chunk_text(r.raw_text)):
            ids.append(f"r{i}-c{j}")
            docs.append(chunk)
            metas.append({"resume_idx": i, "name": r.candidate_name})

    if not docs:
        return
    vectors = embedder.encode(docs, normalize_embeddings=True).tolist()
    collection.add(ids=ids, embeddings=vectors, documents=docs, metadatas=metas)
    log.info("Indexed %d chunks from %d resumes.", len(docs), len(resumes))

    if settings.chroma_persist:
        _write_fingerprint(fp)


def retrieve_shortlist(collection, embedder, jd: JobDescription, top_k: int):
    """Stage 1: retrieve chunks, then MAX-POOL to one score per resume.

    Returns [(resume_id, semantic_score_0_100)] sorted best-first.
    """
    q_vec = embedder.encode([jd.raw_text[: settings.jd_query_chars]], normalize_embeddings=True).tolist()
    total_chunks = max(collection.count(), 1)
    # Pull extra chunks so we surface enough DISTINCT resumes before pooling.
    n = min(total_chunks, max(top_k * 6, 1))
    res = collection.query(query_embeddings=q_vec, n_results=n)

    best: dict[int, float] = defaultdict(float)
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        idx = meta["resume_idx"]
        similarity = max(0.0, 1.0 - dist)        # cosine distance -> similarity
        if similarity > best[idx]:
            best[idx] = similarity

    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [(f"resume-{idx}", round(sim * 100, 1)) for idx, sim in ranked]


# Backwards-compatible alias (older callers / docs used this name).
semantic_match = retrieve_shortlist


# =============================================================================
# Reasoning layer  (ONE combined LLM call per candidate)
# =============================================================================
def analyze_candidate(resume: Resume, jd: JobDescription) -> CandidateAnalysis:
    """Stage 2: skills + match + gap + summary in a single structured call.
    The LLM reads the FULL resume text, so it catches skills scattered across
    projects and experience -- not just the skills section. Cached per prompt."""
    prompt = ANALYZE_PROMPT.format(
        job_title=jd.title,
        required_skills=", ".join(jd.required_skills) or "n/a",
        resume_text=resume.raw_text[: settings.analyze_chars],
    )
    return CandidateAnalysis.from_llm(_loads(_analyze_raw(prompt)))


def analyze_shortlist(
    resumes: list[Resume], jd: JobDescription, shortlist
) -> dict[str, CandidateAnalysis]:
    """Run the (cached) per-candidate analysis for every shortlisted resume.

    Returns {resume_id: CandidateAnalysis}. Runs on a thread pool so that, when
    Ollama is configured for parallelism, the calls overlap.
    """
    by_id = {f"resume-{i}": r for i, r in enumerate(resumes)}
    ids = [rid for rid, _ in shortlist if rid in by_id]

    def _one(rid: str):
        return rid, analyze_candidate(by_id[rid], jd)

    if settings.max_workers > 1 and len(ids) > 1:
        with ThreadPoolExecutor(max_workers=settings.max_workers) as ex:
            pairs = list(ex.map(_one, ids))
    else:
        pairs = [_one(rid) for rid in ids]

    return dict(pairs)


# =============================================================================
# Scoring  (NO LLM -- pure blend, safe to recompute on every slider move)
# =============================================================================
def score_candidates(
    resumes: list[Resume],
    jd: JobDescription,
    shortlist,
    analyses: dict[str, CandidateAnalysis],
    weight_semantic: float,
) -> list[RankResult]:
    """Blend semantic similarity with the LLM gap score. Cheap and pure.
    final_score = w * semantic + (1 - w) * gap_score"""
    by_id = {f"resume-{i}": r for i, r in enumerate(resumes)}
    results: list[RankResult] = []
    for rid, semantic_score in shortlist:
        resume = by_id.get(rid)
        analysis = analyses.get(rid)
        if resume is None or analysis is None:
            continue
        resume.skills = analysis.skills
        final = weight_semantic * semantic_score + (1 - weight_semantic) * analysis.gap_score
        results.append(
            RankResult(
                candidate_name=resume.candidate_name,
                source_file=resume.source_file,
                final_score=round(final, 1),
                semantic_score=semantic_score,
                gap_score=round(analysis.gap_score, 1),
                skills=analysis.skills,
                matched_skills=analysis.matched_skills,
                missing_skills=analysis.missing_skills,
                recommendation=analysis.recommendation,
                summary=analysis.summary,
            )
        )
    results.sort(key=lambda r: r.final_score, reverse=True)
    return results


# =============================================================================
# Orchestration  (two-stage agentic flow)
# =============================================================================
def rank_candidates(
    collection,
    embedder,
    resumes: list[Resume],
    jd: JobDescription,
    top_k: int | None = None,
    weight_semantic: float | None = None,
) -> list[RankResult]:
    """Convenience wrapper: retrieve a shortlist, analyse it, score it.

    For the UI we call the three stages separately and cache `analyze_shortlist`
    in session state, so dragging the weight slider only re-runs the cheap
    `score_candidates` step.
    """
    top_k = top_k or settings.default_top_k
    weight_semantic = (
        settings.default_weight_semantic if weight_semantic is None else weight_semantic
    )
    shortlist = retrieve_shortlist(collection, embedder, jd, top_k)
    analyses = analyze_shortlist(resumes, jd, shortlist)
    return score_candidates(resumes, jd, shortlist, analyses, weight_semantic)
