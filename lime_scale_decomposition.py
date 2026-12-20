"""Splits the effect of removing LIME's top-k words on the full production
score into its semantic and keyword parts.

Input:  lime_faithfulness_results.csv (written by lime_validity_check.py)
Output: lime_scale_decomposition_results.csv

Why this is needed: LIME explains the raw semantic similarity only, while the
production score also contains a keyword term, and the cosine is rescaled
(see ranking.py) before it is blended. So the drop in the full score has two
parts that are on different scales and must not be compared directly.

For each pair and k:
    semantic part = SEMANTIC_WEIGHT * (cal(full_cosine) - cal(full_cosine - comp_semantic))
    keyword part  = comprehensiveness_combined - semantic part
where cal() is the clipped linear rescaling used in ranking.py.
"""

import csv
import statistics

# Same constants as ranking.py (kept here so the script runs without the
# database and model dependencies).
CALIBRATION_LOW = 0.05
CALIBRATION_HIGH = 0.55
SEMANTIC_WEIGHT = 0.7

INPUT_CSV = "lime_faithfulness_results.csv"
OUTPUT_CSV = "lime_scale_decomposition_results.csv"


def calibrate(raw_similarity):
    stretched = (raw_similarity - CALIBRATION_LOW) / (CALIBRATION_HIGH - CALIBRATION_LOW)
    return max(0.0, min(1.0, stretched))


def main():
    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    for k in sorted({int(r["k"]) for r in rows}):
        k_rows = [r for r in rows if int(r["k"]) == k]
        raw_effect, semantic_part, total = [], [], []
        for r in k_rows:
            full = float(r["full_semantic_score"])
            comp_sem = float(r["comprehensiveness_semantic"])
            comp_comb = float(r["comprehensiveness_combined"])
            raw_effect.append(comp_sem)
            semantic_part.append(SEMANTIC_WEIGHT * (calibrate(full) - calibrate(full - comp_sem)))
            total.append(comp_comb)

        mean_total = statistics.mean(total)
        mean_semantic = statistics.mean(semantic_part)
        results.append({
            "k": k,
            "n_pairs": len(k_rows),
            "mean_raw_semantic_effect": round(statistics.mean(raw_effect), 4),
            "mean_full_score_effect": round(mean_total, 4),
            "mean_via_semantic_term": round(mean_semantic, 4),
            "mean_via_keyword_term": round(mean_total - mean_semantic, 4),
        })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    for r in results:
        print(
            f"k={r['k']:>2} (n={r['n_pairs']}): full-score effect {r['mean_full_score_effect']:.4f} = "
            f"{r['mean_via_semantic_term']:.4f} semantic + {r['mean_via_keyword_term']:.4f} keyword "
            f"(raw semantic effect {r['mean_raw_semantic_effect']:.4f})"
        )


if __name__ == "__main__":
    main()
