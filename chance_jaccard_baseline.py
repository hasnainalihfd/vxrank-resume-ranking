"""
chance_jaccard_baseline.py

Chance-level baseline for the LIME stability check (paper Section 5.2).

Question this answers: if LIME picked its top-10 "important" words
uniformly at random from the words available in each resume, how much
overlap would we expect across two random picks, purely by chance?
Comparing that number to the observed mean Jaccard (0.247) tells us
whether 0.247 reflects real -- if imperfect -- explanation consistency,
or is close to what randomness alone would produce.

Uses the SAME 30 pairs (manual_review.csv, limit=30, seed=42), SAME
tokenizer (TOKEN_SPLIT_PATTERN from lime_explainer.py), and SAME
top_k=10 as the actual stability run in lime_validity_check.py.
No LIME reruns needed -- this only needs each resume's vocabulary size.

Usage:
    python chance_jaccard_baseline.py
"""

import csv
import random
import re
import statistics

from lime_explainer import TOKEN_SPLIT_PATTERN

TOP_K = 10
N_SIMULATIONS = 1000  # random draws per pair, for a stable estimate


def tokenize_like_lime(text: str) -> set:
    tokens = re.split(TOKEN_SPLIT_PATTERN, text)
    return {t.lower() for t in tokens if t}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def load_pairs(csv_path, limit=None, seed=42):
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


def chance_level_jaccard(vocab_size: int, k: int, n_sim: int, rng: random.Random):
    """Expected Jaccard between two independent random k-subsets of a
    vocabulary of the given size, estimated by simulation."""
    if vocab_size < k:
        return None  # resume too short to even support top_k
    pop = range(vocab_size)
    js = []
    for _ in range(n_sim):
        a = set(rng.sample(pop, k))
        b = set(rng.sample(pop, k))
        js.append(jaccard(a, b))
    return statistics.mean(js)


def main():
    pairs = load_pairs("manual_review.csv", limit=30, seed=42)
    print(f"Loaded {len(pairs)} pairs (same subsample used by run_stability)")

    rng = random.Random(42)
    per_pair_baseline = []
    per_pair_vocab = []

    for pair_id, resume_text, _job_desc in pairs:
        vocab = tokenize_like_lime(resume_text)
        v = len(vocab)
        per_pair_vocab.append(v)
        baseline = chance_level_jaccard(v, TOP_K, N_SIMULATIONS, rng)
        if baseline is not None:
            per_pair_baseline.append(baseline)
        print(f"{pair_id}: vocab_size={v}, chance_level_jaccard="
              f"{baseline if baseline is None else round(baseline, 4)}")

    print("\n" + "=" * 60)
    print(f"Mean resume vocabulary size: {statistics.mean(per_pair_vocab):.1f}")
    print(f"Mean chance-level top-{TOP_K} Jaccard: "
          f"{statistics.mean(per_pair_baseline):.4f} "
          f"(std={statistics.stdev(per_pair_baseline):.4f})")
    print("Observed mean Jaccard from actual LIME reruns: 0.247")
    print("=" * 60)


if __name__ == "__main__":
    main()