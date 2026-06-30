"""
eval.py
-------
Headless evaluation harness for the ranking pipeline.

It runs the SAME pipeline the app uses against a labelled test set and reports
standard information-retrieval metrics:

    precision@k   how many of the top-k are actually relevant
    recall@k      how many of the relevant candidates made the top-k
    MRR           1 / rank of the first relevant candidate
    MAP           mean average precision (here, one query -> average precision)
    nDCG@k        graded ranking quality (Priya > Aditya > Arjun > ...)

Two modes:
    full      retrieve + LLM analyse + blend (needs Ollama running)
    --no-llm  retrieval only (semantic ranking) -- isolates the retriever and
              runs without Ollama, useful for quick regression checks

It can also SWEEP the semantic weight to show how the hybrid blend changes the
ranking quality -- a genuine experiment for the report.

Usage:
    python eval.py --resumes ./sample_resumes
    python eval.py --resumes ./sample_resumes --no-llm
    python eval.py --resumes ./sample_resumes --sweep
    python eval.py --resumes ./sample_resumes --weight 0.5 --k 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import pipeline
from models import JobDescription

# ----------------------------------------------------------------------------- metrics
def precision_at_k(ranked_relevant: list[bool], k: int) -> float:
    top = ranked_relevant[:k]
    return sum(top) / k if k else 0.0


def recall_at_k(ranked_relevant: list[bool], k: int, total_relevant: int) -> float:
    if total_relevant == 0:
        return 0.0
    return sum(ranked_relevant[:k]) / total_relevant


def mrr(ranked_relevant: list[bool]) -> float:
    for i, rel in enumerate(ranked_relevant, start=1):
        if rel:
            return 1.0 / i
    return 0.0


def average_precision(ranked_relevant: list[bool], total_relevant: int) -> float:
    if total_relevant == 0:
        return 0.0
    hits, score = 0, 0.0
    for i, rel in enumerate(ranked_relevant, start=1):
        if rel:
            hits += 1
            score += hits / i
    return score / total_relevant


def dcg(gains: list[float], k: int) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked_gains: list[float], ideal_gains: list[float], k: int) -> float:
    idcg = dcg(sorted(ideal_gains, reverse=True), k)
    return dcg(ranked_gains, k) / idcg if idcg else 0.0


# ----------------------------------------------------------------------------- helpers
def match_name(predicted: str, gt_keys: list[str]) -> str | None:
    """Map a pipeline-extracted candidate name to a ground-truth key.
    Exact, then case-insensitive, then substring either direction."""
    if predicted in gt_keys:
        return predicted
    low = predicted.lower().strip()
    for key in gt_keys:
        if key.lower() == low:
            return key
    for key in gt_keys:
        kl = key.lower()
        if kl in low or low in kl:
            return key
    return None


def load_resumes(folder: str):
    if not os.path.isdir(folder):
        sys.exit(f"Resume folder not found: {folder}")
    resumes = []
    for fname in sorted(os.listdir(folder)):
        if fname.lower().endswith((".pdf", ".docx", ".txt")):
            with open(os.path.join(folder, fname), "rb") as f:
                resumes.append(pipeline.parse_resume(fname, f.read()))
    if not resumes:
        sys.exit(f"No .pdf/.docx/.txt resumes found in {folder}")
    return resumes


def ranked_names(results_or_shortlist, by_id=None) -> list[str]:
    """Normalise either RankResult objects or (id, score) tuples to names."""
    names = []
    for item in results_or_shortlist:
        if hasattr(item, "candidate_name"):
            names.append(item.candidate_name)
        else:
            rid, _ = item
            names.append(by_id[rid].candidate_name if by_id else rid)
    return names


def evaluate(names: list[str], relevance: dict, threshold: int, k: int) -> dict:
    gt_keys = list(relevance.keys())
    mapped = [match_name(n, gt_keys) for n in names]

    ranked_relevant = [(m is not None and relevance[m] >= threshold) for m in mapped]
    ranked_gains = [float(relevance[m]) if m is not None else 0.0 for m in mapped]

    total_relevant = sum(1 for g in relevance.values() if g >= threshold)
    ideal_gains = [float(g) for g in relevance.values()]

    return {
        f"precision@{k}": round(precision_at_k(ranked_relevant, k), 3),
        f"recall@{k}": round(recall_at_k(ranked_relevant, k, total_relevant), 3),
        "MRR": round(mrr(ranked_relevant), 3),
        "MAP": round(average_precision(ranked_relevant, total_relevant), 3),
        f"nDCG@{k}": round(ndcg_at_k(ranked_gains, ideal_gains, k), 3),
    }


def print_metrics(title: str, metrics: dict) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    for name, value in metrics.items():
        print(f"  {name:<14} {value}")


def print_order(names: list[str], relevance: dict) -> None:
    gt_keys = list(relevance.keys())
    print("\n  predicted order (grade):")
    for i, n in enumerate(names, 1):
        m = match_name(n, gt_keys)
        grade = relevance[m] if m else "?"
        print(f"    {i}. {n}  (grade={grade})")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the resume ranking pipeline.")
    ap.add_argument("--resumes", required=True, help="Folder of resume files (pdf/docx/txt).")
    ap.add_argument("--ground-truth", default="eval_data.json", help="Labelled test set JSON.")
    ap.add_argument("--k", type=int, default=3, help="Cutoff k for @k metrics.")
    ap.add_argument("--weight", type=float, default=0.5, help="Semantic weight for the blend.")
    ap.add_argument("--no-llm", action="store_true", help="Retrieval-only (no Ollama needed).")
    ap.add_argument("--sweep", action="store_true", help="Sweep weight 0.0->1.0 (needs LLM).")
    args = ap.parse_args()

    with open(args.ground_truth, encoding="utf-8") as f:
        gt = json.load(f)
    relevance = gt["relevance"]
    threshold = int(gt.get("relevant_threshold", 2))
    jd_text = gt["job_description"]

    print(f"Loading resumes from {args.resumes} ...")
    resumes = load_resumes(args.resumes)
    by_id = {f"resume-{i}": r for i, r in enumerate(resumes)}
    print(f"  {len(resumes)} resumes: {', '.join(r.candidate_name for r in resumes)}")

    embedder = pipeline.get_embedder()
    collection = pipeline.get_collection()
    pipeline.build_index(collection, embedder, resumes)

    # Rank ALL candidates so recall is measured over the whole set.
    full_k = len(resumes)

    if args.no_llm:
        jd = JobDescription(title="role", raw_text=jd_text)
        shortlist = pipeline.retrieve_shortlist(collection, embedder, jd, full_k)
        names = ranked_names(shortlist, by_id)
        print_order(names, relevance)
        print_metrics(f"Retrieval-only metrics @k={args.k}",
                      evaluate(names, relevance, threshold, args.k))
        return

    # Full pipeline (needs Ollama).
    print("Parsing JD + analysing candidates (LLM) ...")
    jd = pipeline.parse_jd(jd_text)
    shortlist = pipeline.retrieve_shortlist(collection, embedder, jd, full_k)
    analyses = pipeline.analyze_shortlist(resumes, jd, shortlist)

    if args.sweep:
        print("\nWeight sweep (analysis cached -> each step is a free re-blend):")
        header = f"  {'weight':<8}{'recall@'+str(args.k):<12}{'nDCG@'+str(args.k):<12}{'MAP':<8}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for i in range(11):
            w = i / 10
            results = pipeline.score_candidates(resumes, jd, shortlist, analyses, w)
            m = evaluate(ranked_names(results), relevance, threshold, args.k)
            print(f"  {w:<8.1f}{m['recall@'+str(args.k)]:<12}"
                  f"{m['nDCG@'+str(args.k)]:<12}{m['MAP']:<8}")
        return

    results = pipeline.score_candidates(resumes, jd, shortlist, analyses, args.weight)
    names = ranked_names(results)
    print_order(names, relevance)
    print_metrics(f"Full-pipeline metrics @k={args.k}, weight={args.weight}",
                  evaluate(names, relevance, threshold, args.k))


if __name__ == "__main__":
    main()
