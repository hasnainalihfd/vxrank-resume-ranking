"""
validate_against_gold.py  (PATCHED — adds per-pair CSV export)

Only change from your original: after computing AUC-ROC per config
(unchanged), also writes gold_per_pair_scores.csv with the combined score
for every config, per pair. This is needed for bootstrap significance
testing on AUC differences between configs (single aggregate AUC numbers
have no variance to test against).
"""

import csv

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score

from model import get_embedding
from keyword_matching import keyword_overlap_score
from ranking import calibrate_score

REVIEW_FILE = "manual_review.csv"
PER_PAIR_OUTPUT = "gold_per_pair_scores.csv"

CONFIGS = {
    "current_60_40": (0.6, 0.4),
    "semantic_only": (1.0, 0.0),
    "keyword_only": (0.0, 1.0),
    "blend_50_50": (0.5, 0.5),
    "blend_70_30": (0.7, 0.3),
}


def main():
    with open(REVIEW_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    missing = [r for r in rows if r["human_label"].strip() == ""]
    if missing:
        print(f"WARNING: {len(missing)} rows still have an empty human_label.")
        return

    embedding_cache = {}

    def cached_embedding(key, text):
        if key not in embedding_cache:
            embedding_cache[key] = get_embedding(text)
        return embedding_cache[key]

    human_labels = []
    semantic_scores = []
    keyword_scores = []
    pair_ids = []

    print(f"Scoring {len(rows)} gold pairs...")
    for i, row in enumerate(rows, start=1):
        job_embedding = cached_embedding(
            f"job_{row['job_id']}", row["job_description"]
        )
        resume_embedding = cached_embedding(
            row["resume_id"], row["resume_text"]
        )

        raw_sim = cosine_similarity(
            [job_embedding], [resume_embedding]
        )[0][0]
        semantic_score = calibrate_score(float(raw_sim))
        kw_score, _ = keyword_overlap_score(
            row["job_description"], row["resume_text"]
        )

        pair_ids.append(f"{row['job_id']}_{row['resume_id']}")
        human_labels.append(int(row["human_label"]))
        semantic_scores.append(semantic_score)
        keyword_scores.append(kw_score)

        if i % 20 == 0:
            print(f"  {i}/{len(rows)} scored...")

    print("\n" + "=" * 60)
    print("AUC-ROC AGAINST INDEPENDENT HUMAN JUDGMENT (60 gold pairs)")
    print("=" * 60)
    print(f"{'Configuration':<18}{'AUC-ROC':>12}")
    print("-" * 60)

    results = {}
    per_pair_scores = {name: [] for name in CONFIGS}
    for config_name, (sem_w, kw_w) in CONFIGS.items():
        combined = [
            sem_w * s + kw_w * k
            for s, k in zip(semantic_scores, keyword_scores)
        ]
        per_pair_scores[config_name] = combined
        auc = roc_auc_score(human_labels, combined)
        results[config_name] = auc
        print(f"{config_name:<18}{auc:>12.4f}")

    best_config = max(results, key=results.get)
    print(f"\nBest-performing configuration on gold data: {best_config} "
          f"(AUC={results[best_config]:.4f})")

    # --- NEW: save per-pair scores for every config, needed for bootstrap
    # significance testing (single AUC numbers have no variance to test) ---
    with open(PER_PAIR_OUTPUT, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["pair_id", "human_label"] + list(CONFIGS.keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(len(rows)):
            row_out = {
                "pair_id": pair_ids[idx],
                "human_label": human_labels[idx],
            }
            for config_name in CONFIGS:
                row_out[config_name] = per_pair_scores[config_name][idx]
            writer.writerow(row_out)
    print(f"\nPer-pair scores written to {PER_PAIR_OUTPUT}")


if __name__ == "__main__":
    main()