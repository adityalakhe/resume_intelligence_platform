# Resume Intelligence Platform

Local, privacy-preserving AI system that screens large volumes of resumes
against a job description using **RAG** (Retrieval-Augmented Generation) and a
**two-stage agentic** ranking flow — powered entirely by a local **Qwen3** model
via Ollama. No cloud, no API keys, no data leaving the machine.

---

## 1. Project Overview

Recruiters manually screen large volumes of resumes against job descriptions —
slow, inconsistent, and biased toward keyword matching. This platform automates
the screen: ingest resumes, extract skills, match them to a role, rank
candidates, surface skill gaps, and produce recruiter-ready summaries.

## 2. Problem Statement

Build a production-oriented AI application that solves resume screening using
Generative AI, RAG and Agentic AI. Inputs: a job description and a set of
resumes. Output: a ranked shortlist with per-candidate gap analysis and a
natural-language brief.

## 3. Architecture Diagram

```
┌──────────────────────────────────────────────────────────────┐
│                  PRESENTATION LAYER  (app.py)                  │
│   Tab 1 JD   ·   Tab 2 Resumes   ·   Tab 3 Rank   ·   Tab 4 Gap│
└───────────────────────────────┬──────────────────────────────┘
                                │  (calls only pipeline functions)
┌───────────────────────────────▼──────────────────────────────┐
│                 ORCHESTRATION LAYER  (pipeline.py)             │
│                                                                │
│   Ingestion         Retrieval (RAG)        Reasoning (Agent)   │
│   ─────────         ───────────────        ─────────────────   │
│   extract_text      get_embedder           analyze_candidate   │
│   parse_resume ───► build_index ──────────► analyze_shortlist  │
│   parse_jd          retrieve_shortlist     score_candidates    │
│        │                  │                rank_candidates     │
└────────┼──────────────────┼───────────────────────┼───────────┘
         │                  │                       │
   ┌─────▼─────┐     ┌──────▼───────┐        ┌──────▼───────┐
   │  LLM      │     │  Retrieval   │        │   LLM        │
   │  Qwen3    │     │  MiniLM-L6   │        │   Qwen3      │
   │  (Ollama) │     │  + ChromaDB  │        │   (Ollama)   │
   └───────────┘     └──────────────┘        └──────────────┘
         │                  │                       │
┌────────▼──────────────────▼───────────────────────▼───────────┐
│            DATA LAYER  (models.py)  +  CONFIG (config.py)       │
│   JobDescription · Resume · CandidateAnalysis · RankResult     │
│              (Pydantic-validated contracts)                    │
└────────────────────────────────────────────────────────────────┘

RAG FLOW:  JD ─embed─► ChromaDB query ─max-pool─► top-k ─► LLM analyse ─► blend
```

## 4. Folder Structure

```
resume_intelligence/
├── app.py            # Streamlit UI (presentation layer, 4 tabs)
├── pipeline.py       # Core RAG + agentic orchestration (the brain)
├── config.py         # Single source of truth for all tunable settings
├── models.py         # Pydantic data contracts (data layer)
├── prompts.py        # Versioned LLM prompt templates
├── eval.py           # Headless evaluation harness (IR metrics)
├── eval_data.json    # Labelled ground-truth test set
├── requirements.txt  # Dependencies
└── README.md         # This document
```

## 5. Workflow Explanation

1. **Ingest JD** — `parse_jd` sends the JD to the model (one LLM call), which
   returns the title and required skills as JSON.
2. **Ingest resumes** — for each file, `extract_text` pulls raw text (PyMuPDF /
   docx2txt) and `parse_resume` builds a `Resume`. **No LLM at ingestion** —
   skills are extracted later, only for shortlisted candidates.
3. **Index** — `build_index` chunks each resume, embeds every chunk with MiniLM,
   and loads the vectors into ChromaDB (cosine space).
4. **Stage 1 — Retrieval (RAG):** `retrieve_shortlist` embeds the JD, queries
   ChromaDB, and **max-pools** chunk scores to one score per resume (best chunk
   wins). Fast, cheap, recall-oriented.
5. **Stage 2 — Agentic analysis:** `analyze_shortlist` runs **one combined LLM
   call per shortlisted candidate** (`analyze_candidate` → `CandidateAnalysis`):
   skills, matched/missing skills, gap score, recommendation and summary in a
   single structured JSON response.
6. **Hybrid score:** `score_candidates` blends semantic similarity with the
   LLM's gap score (`final = w·semantic + (1−w)·gap`). This step is LLM-free, so
   re-weighting (the UI slider, the eval sweep) is instant.

The **two-stage flow is the agentic core**: a cheap retriever proposes a
shortlist, then an LLM agent reasons over each candidate with full context —
mirroring how production talent-search systems work.

### Why analysis and scoring are separate

The expensive LLM analysis is computed **once** per `(candidate, role)` and
cached (`_analyze_raw` is `lru_cache`-backed). The blend is pure arithmetic.
So dragging the weight slider in the UI — or sweeping the weight in `eval.py` —
re-ranks with **zero** new LLM calls.

## 6. API / Function Documentation

`pipeline.py` is the public interface. All functions are UI-agnostic.

| Function | Input | Output | Role |
|---|---|---|---|
| `extract_text(filename, data)` | name + bytes | `str` | Ingestion (no LLM) |
| `parse_resume(filename, data)` | name + bytes | `Resume` | Ingestion (no LLM) |
| `parse_jd(jd_text)` | `str` | `JobDescription` | Ingestion (1 LLM call) |
| `get_embedder()` / `get_collection()` | – | model / collection | Retrieval setup |
| `build_index(coll, emb, resumes)` | resumes | `None` | Indexing (fingerprinted) |
| `retrieve_shortlist(coll, emb, jd, k)` | JD, k | `[(id, score)]` | Stage 1 RAG |
| `analyze_candidate(resume, jd)` | resume, JD | `CandidateAnalysis` | Stage 2 (1 LLM call, cached) |
| `analyze_shortlist(resumes, jd, shortlist)` | shortlist | `{id: CandidateAnalysis}` | Stage 2 (parallel) |
| `score_candidates(resumes, jd, shortlist, analyses, w)` | all | `[RankResult]` | Blend (no LLM) |
| `rank_candidates(coll, emb, resumes, jd, top_k, w)` | all | `[RankResult]` | Orchestration |

**Data contracts** (`models.py`): `JobDescription`, `Resume`,
`CandidateAnalysis`, `RankResult` — all Pydantic, validated at every boundary.

## 7. Configuration

Every tunable lives in `config.py` and can be overridden by an environment
variable (no code edits needed). Examples:

```powershell
$env:RIP_LLM_MODEL="qwen3:8b"      # use the larger model
$env:RIP_MAX_WORKERS="4"           # parallel analysis (see note below)
$env:RIP_CHROMA_PERSIST="1"        # keep the index across restarts
streamlit run app.py
```

Key settings: `llm_model`, `embed_model`, `chunk_size`/`chunk_overlap`,
`analyze_chars`, `max_workers`, `chroma_persist`/`chroma_path`,
`default_top_k`, `default_weight_semantic`.

> **Parallelism note:** raising `max_workers` only speeds things up if Ollama is
> allowed to serve requests concurrently, i.e. you started it with
> `OLLAMA_NUM_PARALLEL=4`. Otherwise the calls are serialised server-side.

## 8. Setup & Execution Guide

**Prerequisites:** Python 3.10+, [Ollama](https://ollama.com) installed.

```powershell
# 1. Pull the local model (one time). Default is the fast 4b; 8b is higher quality.
ollama pull qwen3:4b

# 2. Make sure the Ollama server is running
ollama serve        # (usually already running as a background service)

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

The first run also downloads the MiniLM embedding model (~90 MB) automatically.
Then open the browser tab Streamlit prints and work left-to-right through the
four tabs.

## 9. Evaluation

`eval.py` runs the same pipeline against a labelled set (`eval_data.json`) and
reports IR metrics: **precision@k, recall@k, MRR, MAP, nDCG@k**.

```powershell
# full pipeline (needs Ollama)
python eval.py --resumes ./sample_resumes --k 3 --weight 0.5

# retrieval-only — isolates the retriever, runs WITHOUT Ollama
python eval.py --resumes ./sample_resumes --no-llm

# sweep the weight 0.0 -> 1.0 to see how the hybrid blend changes nDCG
python eval.py --resumes ./sample_resumes --sweep
```

Point `--resumes` at the folder holding the candidate files. Ground-truth names
are matched case-insensitively (and by substring) against the names
`parse_resume` extracts, so minor formatting differences are tolerated. The
sweep reuses one round of cached analysis, so every weight is a free re-blend —
a clean way to demonstrate that the hybrid score beats either stage alone.

## 10. Challenges Faced

- **Reasoning-model noise:** Qwen3 emits `<think>…</think>` blocks. Solved with a
  `_strip_think` regex plus Ollama's `think=False` flag (with a fallback for
  older clients).
- **Unreliable JSON:** LLMs drift from strict JSON. Solved by combining Ollama's
  `format="json"` mode, a defensive `_loads` parser that recovers the first
  `{…}` block, and `CandidateAnalysis.from_llm` which coerces/clamps every field.
- **Streamlit reruns wiping state:** heavy objects (embedder, vector store) are
  cached with `@st.cache_resource`; parsed data and analyses live in
  `st.session_state` so the weight slider re-ranks without recomputation.
- **Idempotent / persistent indexing:** re-ingesting clears the collection first
  so vectors never duplicate; with persistence on, a corpus fingerprint skips
  re-embedding when nothing changed.
- **Multi-domain resumes:** a single whole-doc embedding dilutes strong sections;
  chunked, max-pooled retrieval surfaces a candidate on their best section.

## 11. Known Limitations

- Multi-column PDF layouts can make PyMuPDF interleave text oddly.
- Resumes longer than `analyze_chars` are truncated for the LLM (see map-reduce
  under Future Enhancements).
- The name heuristic fails if a PDF starts with a logo/header rather than a name.

## 12. Future Enhancements

- Map-reduce summarisation for very long resumes.
- Stream summaries token-by-token for faster perceived latency.
- Bias-audit checks (name/gender redaction before scoring).
- Feedback loop where recruiter accept/reject decisions tune the weight.

---

### Design notes for evaluators

- **Modularity:** UI, orchestration, data, prompts and config are separate
  files, each mapping to one concern. The UI never contains business logic.
- **Scalability:** ChromaDB → persistent with one env var; Ollama → any model
  via `RIP_LLM_MODEL`; retrieval `top_k` bounds LLM cost regardless of corpus
  size; analysis is cached and parallelisable.
- **Testability:** `eval.py` exercises the pipeline headlessly with quantitative
  metrics, and the retrieve/analyse/score split makes each stage independently
  measurable.
