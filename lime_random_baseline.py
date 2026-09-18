"""
lime_random_baseline.py
Random-word baseline for LIME faithfulness comparison (Reviewer 2 fix).

For each resume-job pair and each k, draws N_DRAWS random k-word subsets
(instead of LIME's top-k) and computes the same comprehensiveness/
sufficiency metrics, averaged across draws. Uses the exact same
tokenizer, scoring functions, and text-cleaning as lime_validity_check.py
so the comparison is apples-to-apples.
"""

import csv
import random
import statistics

from model import get_embedding
from keyword_matching import keyword_overlap_score
from ranking import calibrate_score, SEMANTIC_WEIGHT, KEYWORD_WEIGHT
from lime_explainer import clean_resume_text, TOKEN_SPLIT_PATTERN
from lime_validity_check import (
    score_resume_semantic, score_resume_combined,
    tokenize_like_lime, remove_words, keep_only_words,
)

N_DRAWS = 10          # random subsets per (pair, k) — averaged for stability
K_VALUES = (5, 10, 20)
SEED = 42


def load_pairs(csv_path, limit=None, seed=SEED):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            resume_text = (row.get("resume_text") or "").strip()
            job_desc = (row.get("job_description") or "").strip()
            if not resume_text or not job_desc:
                continue
            pair_id = f"{row['job_id']}_{row['resume_id']}"
            rows.append((pair_id, resume_text, job_desc))
    if limit and len(rows) > limit:
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
    return rows


def run_random_baseline(pairs, k_values=K_VALUES, n_draws=N_DRAWS,
                         out_path="lime_random_baseline_results.csv"):
    rng = random.Random(SEED)
    rows = []

    for pair_id, resume_text, job_desc in pairs:
        resume_text = clean_resume_text(resume_text)
        full_semantic = score_resume_semantic(resume_text, job_desc)
        full_combined = score_resume_combined(resume_text, job_desc)

        all_tokens = list(tokenize_like_lime(resume_text))

        for k in k_values:
            if k > len(all_tokens):
                continue

            comp_sem_draws, suff_sem_draws = [], []
            comp_comb_draws, suff_comb_draws = [], []

            for _ in range(n_draws):
                random_k = set(t.lower() for t in rng.sample(all_tokens, k))

                removed_text = remove_words(resume_text, random_k)
                comp_sem_draws.append(full_semantic - score_resume_semantic(removed_text, job_desc))
                comp_comb_draws.append(full_combined - score_resume_combined(removed_text, job_desc))

                only_text = keep_only_words(resume_text, random_k)
                suff_sem_draws.append(full_semantic - score_resume_semantic(only_text, job_desc))
                suff_comb_draws.append(full_combined - score_resume_combined(only_text, job_desc))

            rows.append({
                "pair_id": pair_id,
                "k": k,
                "full_semantic_score": full_semantic,
                "full_combined_score": full_combined,
                "comprehensiveness_semantic_random": statistics.mean(comp_sem_draws),
                "sufficiency_semantic_random": statistics.mean(suff_sem_draws),
                "comprehensiveness_combined_random": statistics.mean(comp_comb_draws),
                "sufficiency_combined_random": statistics.mean(suff_comb_draws),
                "comp_semantic_random_std": statistics.stdev(comp_sem_draws) if n_draws > 1 else 0.0,
            })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {out_path}")
    return rows


if __name__ == "__main__":
    pairs = load_pairs("manual_review.csv")
    print(f"Loaded {len(pairs)} pairs from manual_review.csv")
    if not pairs:
        print("No pairs loaded — check manual_review.csv path/columns.")
    else:
        run_random_baseline(pairs)