"""
lime_validity_check.py
Milestone 5: LIME Explanation Validity (Faithfulness + Stability)

INTEGRATION NOTES (read this first):
This script is a scaffold. It assumes your production pipeline exposes
two functions — replace the stubs below with real imports from your
codebase (same pattern as name_swap_audit.py used your real scoring
pipeline instead of a mock one).

    score_resume(resume_text: str, job_description: str) -> float
        Returns the final blended score (0-1) your ranking.py produces.

    get_lime_explanation(resume_text: str, job_description: str, seed: int = None)
        -> list[tuple[str, float]]
        Returns LIME's word-level (feature, weight) pairs, sorted by
        |weight| descending. `seed` controls LIME's internal sampling
        randomness — needed for the stability test. If your current LIME
        wrapper doesn't expose a seed parameter, add one; otherwise the
        stability test is meaningless (it would just be measuring your
        own re-run noise from an uncontrolled RNG).

Outputs:
    lime_faithfulness_results.csv  — per resume-job pair, per k
    lime_stability_results.csv     — per resume-job pair, across n reruns
    lime_validity_summary.txt      — aggregate stats + paper-ready sentence
"""

import csv
import random
import statistics
from itertools import combinations

# ---------------------------------------------------------------------------
# REAL WIRING (resume_ai_system)
#
# IMPORTANT: LIME's predict() in lime_explainer.py explains raw semantic
# similarity ONLY — it never touches keyword_overlap_score. The production
# score is 0.7*semantic + 0.3*keyword. So we score BOTH quantities:
#   - score_resume_semantic(): what LIME actually explains (use this for
#     the real faithfulness test)
#   - score_resume_combined(): the full production score (use this to
#     quantify how much of the final score LIME's explanation misses)
# ---------------------------------------------------------------------------

import numpy as np
from model import get_embedding
from keyword_matching import keyword_overlap_score
from ranking import calibrate_score, SEMANTIC_WEIGHT, KEYWORD_WEIGHT
from sklearn.metrics.pairwise import cosine_similarity
from lime_explainer import generate_lime_explanation, clean_resume_text, TOKEN_SPLIT_PATTERN
import re


def _raw_semantic_similarity(resume_text: str, job_description: str) -> float:
    job_embedding = get_embedding(job_description)
    resume_embedding = get_embedding(resume_text)
    sim = cosine_similarity([job_embedding], [resume_embedding])[0][0]
    return float(np.clip(sim, 0, 1))  # matches predict()'s match_prob exactly


def score_resume_semantic(resume_text: str, job_description: str) -> float:
    """The quantity LIME's predict() actually explains. Use this for the
    real faithfulness test (Problem 1)."""
    return _raw_semantic_similarity(resume_text, job_description)


def score_resume_combined(resume_text: str, job_description: str) -> float:
    """The actual production score shown to recruiters. Use this
    alongside score_resume_semantic() to quantify how much of the final
    score LIME's explanation does NOT cover (keyword component)."""
    semantic_score = calibrate_score(_raw_semantic_similarity(resume_text, job_description))
    kw_score, _ = keyword_overlap_score(job_description, resume_text)
    return (SEMANTIC_WEIGHT * semantic_score) + (KEYWORD_WEIGHT * kw_score)


# Backward-compat default used by run_faithfulness/run_stability below —
# semantic is the correct default for faithfulness testing (Problem 1).
score_resume = score_resume_semantic


def get_lime_explanation(resume_text: str, job_description: str, seed: int = None, top_n: int = 20):
    """Requires the patched generate_lime_explanation() with random_state
    and top_n params — see lime_explainer.py patch below. top_n=20 gives
    enough headroom for the k=20 faithfulness condition; production
    dashboard calls should keep using the default top_n=8 elsewhere."""
    return generate_lime_explanation(
        job_description, resume_text,
        random_state=seed, top_n=top_n
    )


def tokenize_like_lime(text: str) -> set:
    """Matches lime_explainer.py's own split_expression exactly, so word
    removal/retention operates on the SAME tokens LIME scored — a plain
    .split() would misalign on compound terms like 'C#' or 'App-Service'."""
    tokens = re.split(TOKEN_SPLIT_PATTERN, text)
    return {t for t in tokens if t}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def remove_words(text: str, words_to_remove: set) -> str:
    """Uses LIME's own TOKEN_SPLIT_PATTERN (via re.split) so ablation
    operates on the exact tokens LIME scored — e.g. 'C#' and 'App-Service'
    stay glued together, matching lime_explainer.py's tokenizer exactly."""
    tokens = re.split(TOKEN_SPLIT_PATTERN, text)
    kept = [t for t in tokens if t and t.lower() not in words_to_remove]
    return " ".join(kept)


def keep_only_words(text: str, words_to_keep: set) -> str:
    tokens = re.split(TOKEN_SPLIT_PATTERN, text)
    kept = [t for t in tokens if t and t.lower() in words_to_keep]
    return " ".join(kept)


def jaccard(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def spearman_rho(list_a, list_b):
    """Spearman correlation between two ranked feature-weight lists that
    may not share the exact same feature set. Only compares features
    common to both runs."""
    dict_a = {f: w for f, w in list_a}
    dict_b = {f: w for f, w in list_b}
    common = list(set(dict_a) & set(dict_b))
    if len(common) < 3:
        return None  # not enough overlap to compute meaningfully
    ranks_a = {f: r for r, f in enumerate(sorted(common, key=lambda x: -abs(dict_a[x])))}
    ranks_b = {f: r for r, f in enumerate(sorted(common, key=lambda x: -abs(dict_b[x])))}
    n = len(common)
    d2_sum = sum((ranks_a[f] - ranks_b[f]) ** 2 for f in common)
    return 1 - (6 * d2_sum) / (n * (n ** 2 - 1)) if n > 1 else None


# ---------------------------------------------------------------------------
# Faithfulness: comprehensiveness + sufficiency at k = 5, 10, 20
# ---------------------------------------------------------------------------

def run_faithfulness(pairs, k_values=(5, 10, 20), out_path="lime_faithfulness_results.csv"):
    """
    pairs: list of (pair_id, resume_text, job_description) — draw this
    sample from your existing evaluation pools (e.g. the same resume-job
    pairs used in evaluate_ranking.py / validate_against_gold.py), so
    the faithfulness check is grounded in pairs you've already validated
    are sensible, not a fresh arbitrary sample.
    """
    rows = []
    for pair_id, resume_text, job_desc in pairs:
        resume_text = clean_resume_text(resume_text)  # match what LIME actually saw

        full_semantic = score_resume_semantic(resume_text, job_desc)
        full_combined = score_resume_combined(resume_text, job_desc)
        explanation = get_lime_explanation(resume_text, job_desc, top_n=max(k_values))
        top_words_ranked = [w.lower() for w, _ in explanation]

        if len(top_words_ranked) < max(k_values):
            print(f"WARNING pair {pair_id}: only {len(top_words_ranked)} words survived "
                  f"filtering, below requested max k={max(k_values)}. Consider raising "
                  f"num_features headroom in lime_explainer.py's patched version.")

        for k in k_values:
            if k > len(top_words_ranked):
                continue  # not enough surviving words for this k on this resume
            top_k = set(top_words_ranked[:k])

            removed_text = remove_words(resume_text, top_k)
            comp_semantic = full_semantic - score_resume_semantic(removed_text, job_desc)
            comp_combined = full_combined - score_resume_combined(removed_text, job_desc)

            only_text = keep_only_words(resume_text, top_k)
            suff_semantic = full_semantic - score_resume_semantic(only_text, job_desc)
            suff_combined = full_combined - score_resume_combined(only_text, job_desc)

            rows.append({
                "pair_id": pair_id,
                "k": k,
                "full_semantic_score": full_semantic,
                "full_combined_score": full_combined,
                "comprehensiveness_semantic": comp_semantic,   # the real faithfulness test
                "sufficiency_semantic": suff_semantic,          # the real faithfulness test
                "comprehensiveness_combined": comp_combined,    # quantifies keyword-coverage gap
                "sufficiency_combined": suff_combined,
            })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {out_path}")
    return rows


# ---------------------------------------------------------------------------
# Stability: rerun LIME n times per resume, measure agreement
# ---------------------------------------------------------------------------

def run_stability(pairs, n_reruns=10, top_k=10, out_path="lime_stability_results.csv"):
    """
    pairs: smaller subsample (~30 resume-job pairs recommended — this is
    n_reruns x more expensive than faithfulness).
    """
    import time
    rows = []
    fieldnames = ["pair_id", "mean_jaccard", "std_jaccard", "mean_spearman", "std_spearman"]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, (pair_id, resume_text, job_desc) in enumerate(pairs, 1):
            t0 = time.time()
            print(f"[stability] pair {i}/{len(pairs)} ({pair_id}) starting "
                  f"{n_reruns} reruns...", flush=True)

            explanations = [
                get_lime_explanation(resume_text, job_desc, seed=s)
                for s in range(n_reruns)
            ]
            top_sets = [set(w.lower() for w, _ in exp[:top_k]) for exp in explanations]

            jaccards = [jaccard(a, b) for a, b in combinations(top_sets, 2)]
            rhos = [
                r for r in (spearman_rho(a, b) for a, b in combinations(explanations, 2))
                if r is not None
            ]

            row = {
                "pair_id": pair_id,
                "mean_jaccard": statistics.mean(jaccards) if jaccards else None,
                "std_jaccard": statistics.stdev(jaccards) if len(jaccards) > 1 else 0.0,
                "mean_spearman": statistics.mean(rhos) if rhos else None,
                "std_spearman": statistics.stdev(rhos) if len(rhos) > 1 else 0.0,
            }
            rows.append(row)
            writer.writerow(row)
            f.flush()  # ensure this pair's result survives even if killed next

            elapsed = time.time() - t0
            print(f"[stability] pair {i}/{len(pairs)} done in {elapsed:.1f}s "
                  f"(jaccard={row['mean_jaccard']}, spearman={row['mean_spearman']})",
                  flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def summarize(faithfulness_rows, stability_rows, out_path="lime_validity_summary.txt"):
    lines = []

    for k in sorted(set(r["k"] for r in faithfulness_rows)):
        k_rows = [r for r in faithfulness_rows if r["k"] == k]
        mean_comp = statistics.mean(r["comprehensiveness_semantic"] for r in k_rows)
        mean_suff = statistics.mean(r["sufficiency_semantic"] for r in k_rows)
        lines.append(f"k={k}: mean comprehensiveness={mean_comp:.4f}, mean sufficiency={mean_suff:.4f}")

    mean_jac = statistics.mean(r["mean_jaccard"] for r in stability_rows if r["mean_jaccard"] is not None)
    mean_rho = statistics.mean(r["mean_spearman"] for r in stability_rows if r["mean_spearman"] is not None)
    lines.append(f"\nStability: mean top-10 Jaccard overlap={mean_jac:.3f}, mean Spearman rho={mean_rho:.3f}")

    lines.append(
        "\n--- Draft sentence (edit numbers once real results are in) ---\n"
        f"To assess explanation validity, we evaluated LIME faithfulness using "
        f"comprehensiveness and sufficiency (DeYoung et al., 2020) across "
        f"{len(set(r['pair_id'] for r in faithfulness_rows))} resume-job pairs "
        f"at k={{5,10,20}} removed/retained words, and explanation stability via "
        f"{10} reruns on {len(stability_rows)} pairs, finding a mean top-10 "
        f"feature Jaccard overlap of {mean_jac:.2f} and mean Spearman rank "
        f"correlation of {mean_rho:.2f} across reruns."
    )

    text = "\n".join(lines)
    with open(out_path, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    import csv
    import random

    def load_pairs(csv_path, limit=None, seed=42):
        """Loads (pair_id, resume_text, job_description) tuples. Handles
        manual_review.csv's messy header (has a few blank-named trailing
        columns from stray commas) transparently — csv.DictReader just
        ignores those since we don't read them."""
        rows = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                resume_text = (row.get("resume_text") or "").strip()
                job_desc = (row.get("job_description") or "").strip()
                if not resume_text or not job_desc:
                    continue  # skip any row missing text, don't silently
                              # feed empty strings into scoring
                pair_id = f"{row['job_id']}_{row['resume_id']}"
                rows.append((pair_id, resume_text, job_desc))

        if limit and len(rows) > limit:
            random.Random(seed).shuffle(rows)
            rows = rows[:limit]
        return rows

    # Faithfulness: use the full manually-labeled gold set (60 pairs) —
    # these are pairs a human has already reviewed, so any faithfulness
    # finding is grounded in pairs known to be sensible, not arbitrary.
    faithfulness_pairs = load_pairs("manual_review.csv")
    print(f"Loaded {len(faithfulness_pairs)} faithfulness pairs from manual_review.csv")

    # Stability: 30-pair subsample of the same gold set (n_reruns=10 makes
    # this 10x the LIME calls of faithfulness, so keep it smaller).
    stability_pairs = load_pairs("manual_review.csv", limit=30, seed=42)
    print(f"Loaded {len(stability_pairs)} stability pairs from manual_review.csv")

    if not faithfulness_pairs or not stability_pairs:
        print("Populate faithfulness_pairs and stability_pairs before running.")
    else:
        f_rows = run_faithfulness(faithfulness_pairs)
        s_rows = run_stability(stability_pairs)
        summarize(f_rows, s_rows)
