"""
evaluate_ranking.py

Milestone: ranking evaluation with real metrics and baselines.

For each of the 18 job postings, this builds its labeled pool (30 resumes:
15 same-industry / "relevant", 15 other-industry / "not relevant", from
proxy_labels.csv) and ranks that pool under 5 different scoring
configurations:

  - current      : 0.6 semantic + 0.4 keyword  (original blend, pre-evaluation)
  - semantic_only: 1.0 semantic + 0.0 keyword
  - keyword_only : 0.0 semantic + 1.0 keyword
  - blend_50_50  : 0.5 semantic + 0.5 keyword
  - blend_70_30  : 0.7 semantic + 0.3 keyword  (adopted as production after this evaluation)

For each configuration, we compute Precision@5, Precision@10, and NDCG@10
per job, then average across all 18 jobs. This tells you whether your
60/40 blend actually earns its place over the simpler alternatives.

Usage:
    python evaluate_ranking.py
"""

import csv
import math
from collections import defaultdict

from sklearn.metrics.pairwise import cosine_similarity

from model import get_embedding
from keyword_matching import keyword_overlap_score
from ranking import calibrate_score

PROXY_FILE = "proxy_labels.csv"
OUTPUT_FILE = "ranking_evaluation_results.csv"

CONFIGS = {
    "current_60_40": (0.6, 0.4),
    "semantic_only": (1.0, 0.0),
    "keyword_only": (0.0, 1.0),
    "blend_50_50": (0.5, 0.5),
    "blend_70_30": (0.7, 0.3),
}


def precision_at_k(ranked_labels, k):
    top_k = ranked_labels[:k]
    if len(top_k) == 0:
        return 0.0
    return sum(top_k) / len(top_k)


def dcg_at_k(ranked_labels, k):
    dcg = 0.0
    for i, rel in enumerate(ranked_labels[:k]):
        dcg += rel / math.log2(i + 2)
    return dcg


def ndcg_at_k(ranked_labels, k):
    dcg = dcg_at_k(ranked_labels, k)
    ideal = sorted(ranked_labels, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0


def load_proxy_data():
    with open(PROXY_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    jobs = {}
    pools = defaultdict(list)
    for row in rows:
        jid = row["job_id"]
        if jid not in jobs:
            jobs[jid] = {
                "title": row["job_title"],
                "description": row["job_description"],
            }
        pools[jid].append({
            "resume_id": row["resume_id"],
            "resume_text": row["resume_text"],
            "proxy_label": int(row["proxy_label"]),
        })
    return jobs, pools


def main():
    jobs, pools = load_proxy_data()
    print(f"Loaded {len(jobs)} jobs, "
          f"{sum(len(p) for p in pools.values())} total pairs\n")

    embedding_cache = {}

    def cached_embedding(key, text):
        if key not in embedding_cache:
            embedding_cache[key] = get_embedding(text)
        return embedding_cache[key]

    # metric_totals[config_name] -> list of (p5, p10, ndcg10) per job
    metric_totals = defaultdict(list)
    detailed_rows = []

    for jid, job in jobs.items():
        pool = pools[jid]
        job_embedding = cached_embedding(f"job_{jid}", job["description"])

        # Precompute raw semantic + keyword scores once per resume in this pool
        scored_pool = []
        for item in pool:
            resume_embedding = cached_embedding(
                item["resume_id"], item["resume_text"]
            )
            raw_sim = cosine_similarity(
                [job_embedding], [resume_embedding]
            )[0][0]
            semantic_score = calibrate_score(float(raw_sim))
            kw_score, _ = keyword_overlap_score(
                job["description"], item["resume_text"]
            )
            scored_pool.append({
                "resume_id": item["resume_id"],
                "proxy_label": item["proxy_label"],
                "semantic_score": semantic_score,
                "keyword_score": kw_score,
            })

        for config_name, (sem_w, kw_w) in CONFIGS.items():
            ranked = sorted(
                scored_pool,
                key=lambda x: sem_w * x["semantic_score"] + kw_w * x["keyword_score"],
                reverse=True,
            )
            ranked_labels = [r["proxy_label"] for r in ranked]

            p5 = precision_at_k(ranked_labels, 5)
            p10 = precision_at_k(ranked_labels, 10)
            ndcg10 = ndcg_at_k(ranked_labels, 10)

            metric_totals[config_name].append((p5, p10, ndcg10))
            detailed_rows.append({
                "job_id": jid,
                "job_title": job["title"],
                "config": config_name,
                "precision_at_5": round(p5, 4),
                "precision_at_10": round(p10, 4),
                "ndcg_at_10": round(ndcg10, 4),
            })

        print(f"  Evaluated {jid} ({job['title']})")

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detailed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detailed_rows)
    print(f"\nPer-job results written to {OUTPUT_FILE}")

    print("\n" + "=" * 70)
    print("AVERAGE METRICS ACROSS ALL 18 JOBS, BY SCORING CONFIGURATION")
    print("=" * 70)
    print(f"{'Configuration':<18}{'P@5':>10}{'P@10':>10}{'NDCG@10':>10}")
    print("-" * 70)
    for config_name in CONFIGS:
        vals = metric_totals[config_name]
        avg_p5 = sum(v[0] for v in vals) / len(vals)
        avg_p10 = sum(v[1] for v in vals) / len(vals)
        avg_ndcg10 = sum(v[2] for v in vals) / len(vals)
        print(f"{config_name:<18}{avg_p5:>10.4f}{avg_p10:>10.4f}{avg_ndcg10:>10.4f}")


if __name__ == "__main__":
    main()