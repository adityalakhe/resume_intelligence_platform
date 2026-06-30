"""
app.py
------
Streamlit UI. The presentation layer is deliberately "dumb": it only collects
input, calls pipeline functions, and renders output.

Key UX win: the analysis (LLM) step and the scoring (blend) step are separate.
Clicking "Run analysis" does the one-LLM-call-per-candidate work once and caches
it in session state; after that, dragging the weight slider re-ranks INSTANTLY
because only the cheap blend is recomputed -- no new LLM calls.

Run:  streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import pipeline
print(pipeline.__file__)
print(dir(pipeline))
from config import settings
from models import JobDescription, Resume

st.set_page_config(page_title="Resume Intelligence Platform", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return pipeline.get_embedder()


@st.cache_resource(show_spinner="Starting vector store...")
def load_collection():
    return pipeline.get_collection()


embedder = load_embedder()
collection = load_collection()

st.session_state.setdefault("resumes", [])
st.session_state.setdefault("jd", None)
st.session_state.setdefault("shortlist", [])
st.session_state.setdefault("analyses", {})
st.session_state.setdefault("results", [])

st.title("Resume Intelligence Platform")
st.caption(f"Local RAG + agentic candidate screening · {settings.llm_model} · ChromaDB")

tab_jd, tab_resumes, tab_rank, tab_gap = st.tabs(
    ["1 · Job Description", "2 · Resumes", "3 · Rankings", "4 · Gap Analysis"]
)

# ---------------------------------------------------------------- Tab 1: JD
with tab_jd:
    st.subheader("Define the role")
    jd_text = st.text_area(
        "Paste the job description",
        height=260,
        placeholder="e.g. Backend Engineer — Java, Spring Boot, REST APIs, MySQL...",
    )
    if st.button("Parse job description", type="primary", disabled=not jd_text.strip()):
        with st.spinner("Extracting required skills..."):
            st.session_state.jd = pipeline.parse_jd(jd_text)
        # A new role invalidates any prior analysis/ranking.
        st.session_state.shortlist = []
        st.session_state.analyses = {}
        st.session_state.results = []
        st.success("Parsed.")

    jd: JobDescription | None = st.session_state.jd
    if jd:
        st.markdown(f"**Title:** {jd.title}")
        st.markdown("**Required skills:**")
        st.write(", ".join(jd.required_skills) or "none detected")

# ---------------------------------------------------------------- Tab 2: Resumes
with tab_resumes:
    st.subheader("Upload candidate resumes")
    st.caption("Ingestion is instant — text is extracted and embedded, no LLM. "
               "Skills are extracted later, only for shortlisted candidates.")
    files = st.file_uploader(
        "PDF, DOCX or TXT — multiple allowed",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Ingest resumes", type="primary", disabled=not files):
        resumes: list[Resume] = []
        bar = st.progress(0.0, text="Extracting text...")
        for i, f in enumerate(files, start=1):
            resumes.append(pipeline.parse_resume(f.name, f.getvalue()))
            bar.progress(i / len(files), text=f"Read {i}/{len(files)}")
        with st.spinner("Embedding + indexing..."):
            pipeline.build_index(collection, embedder, resumes)
        st.session_state.resumes = resumes
        st.session_state.shortlist = []
        st.session_state.analyses = {}
        st.session_state.results = []
        bar.empty()
        st.success(f"Ingested and indexed {len(resumes)} resumes.")

    if st.session_state.resumes:
        st.markdown("#### Ingested candidates")
        for r in st.session_state.resumes:
            with st.expander(f"{r.candidate_name} · {r.source_file} · {len(r.raw_text)} chars"):
                st.text(r.raw_text[:600] + ("..." if len(r.raw_text) > 600 else ""))

# ---------------------------------------------------------------- Tab 3: Rankings
with tab_rank:
    st.subheader("Rank candidates against the role")
    ready = bool(st.session_state.jd) and bool(st.session_state.resumes)
    if not ready:
        st.info("Add a job description (Tab 1) and ingest resumes (Tab 2) first.")

    top_k = st.slider(
        "Shortlist size (retrieval top-k)", 1, 20, settings.default_top_k,
        help="Only these candidates get an LLM call. Lower = faster. "
             "Changing this requires re-running the analysis.",
    )

    if st.button("Run analysis (retrieve + 1 LLM call each)", type="primary", disabled=not ready):
        with st.spinner(f"Retrieving top-{top_k}, then 1 LLM call each..."):
            shortlist = pipeline.retrieve_shortlist(
                collection, embedder, st.session_state.jd, top_k
            )
            analyses = pipeline.analyze_shortlist(
                st.session_state.resumes, st.session_state.jd, shortlist
            )
        st.session_state.shortlist = shortlist
        st.session_state.analyses = analyses
        st.success(f"Analysed {len(analyses)} candidates. Drag the weight slider below to re-rank.")

    if st.session_state.analyses:
        w = st.slider(
            "Semantic weight vs LLM judgment", 0.0, 1.0,
            settings.default_weight_semantic, 0.1,
            help="Re-ranks instantly — no new LLM calls. "
                 "1.0 = pure vector search, 0.0 = pure LLM judgment.",
        )
        # Cheap, pure blend — recomputed on every rerun (i.e. every slider move).
        st.session_state.results = pipeline.score_candidates(
            st.session_state.resumes, st.session_state.jd,
            st.session_state.shortlist, st.session_state.analyses, w,
        )

        df = pd.DataFrame(
            [
                {
                    "Rank": i + 1,
                    "Candidate": r.candidate_name,
                    "Final": r.final_score,
                    "Semantic": r.semantic_score,
                    "LLM Fit": r.gap_score,
                    "Recommendation": r.recommendation,
                }
                for i, r in enumerate(st.session_state.results)
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption("This table re-ranks live as you drag the weight slider — the LLM "
                   "calls already ran, only the blend changes.")

# ---------------------------------------------------------------- Tab 4: Gap
with tab_gap:
    st.subheader("Per-candidate gap analysis")
    results = st.session_state.results
    if not results:
        st.info("Run a ranking in Tab 3 first.")
    else:
        choice = st.selectbox("Candidate", [r.candidate_name for r in results])
        r = next(x for x in results if x.candidate_name == choice)

        m1, m2, m3 = st.columns(3)
        m1.metric("Final score", f"{r.final_score:.0f}")
        m2.metric("Semantic", f"{r.semantic_score:.0f}")
        m3.metric("LLM fit", f"{r.gap_score:.0f}")

        st.markdown("**Recruiter summary**")
        st.write(r.summary)

        st.markdown("**Extracted skills**")
        st.write(", ".join(r.skills) or "none")

        g1, g2 = st.columns(2)
        g1.markdown("**Matched skills**")
        g1.write(", ".join(r.matched_skills) or "none")
        g2.markdown("**Missing skills**")
        g2.write(", ".join(r.missing_skills) or "none")

        st.markdown("**Recommendation**")
        st.write(r.recommendation)
