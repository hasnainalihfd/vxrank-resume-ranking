"""
lime_vs_random_significance.py

Tests whether LIME's top-k word explanations are meaningfully different
from a random-word baseline, across all faithfulness metrics (Section
5.2, "LIME Explanation Validity"). Previously this comparison was
reported in the paper (12 comparisons, all p_holm < 0.001) but had no
saved script/output -- the paper text was the only place this result
existed. Added here for full provenance, matching the pattern used for
the ranking significance tests (cluster_bootstrap_5_1_corrected.py) and
the identity-sensitivity audit (friedman_test_section6.py).

Reads:
    lime_faithfulness_results.csv   (actual LIME comprehensiveness/sufficiency)
    lime_random_baseline_results.csv (random-word baseline, same metrics)

For each of the 2 metrics (comprehensiveness, sufficiency) x 2 targets
(semantic, combined) x 3 k values (5, 10, 20) = 12 comparisons, runs a
paired Wilcoxon signed-rank test (LIME actual vs. random baseline for
the same pair/k), then applies Holm-Bonferroni correction across all 12.

Usage:
    python lime_vs_random_significance.py
Output:
    lime_vs_random_significance_results.csv
"""

import pandas as pd
from scipy.stats import wilcoxon
from itertools import product

actual = pd.read_csv("lime_faithfulness_results.csv")
random_df = pd.read_csv("lime_random_baseline_results.csv")

merged = actual.merge(random_df, on=["pair_id", "k"], suffixes=("", "_r"))
print(f"Merged {len(merged)} pair-k rows for comparison")

metrics = ["comprehensiveness", "sufficiency"]
targets = ["semantic", "combined"]
ks = sorted(merged["k"].unique())

results = []
for metric, target, k in product(metrics, targets, ks):
    actual_col = f"{metric}_{target}"
    random_col = f"{metric}_{target}_random"
    sub = merged[merged["k"] == k]
    a = sub[actual_col].values
    r = sub[random_col].values
    stat, p = wilcoxon(a, r)
    results.append({
        "metric": metric, "target": target, "k": k, "n": len(a),
        "mean_actual": round(a.mean(), 4), "mean_random": round(r.mean(), 4),
        "stat": stat, "p_raw": p,
    })

res_df = pd.DataFrame(results).sort_values("p_raw").reset_index(drop=True)
m = len(res_df)
res_df["p_holm"] = [min(1.0, p * (m - i)) for i, p in enumerate(res_df["p_raw"])]
res_df["p_holm"] = res_df["p_holm"].cummax()
res_df["significant_holm"] = res_df["p_holm"] < 0.05

print(res_df.round(5).to_string(index=False))
print(f"\nNumber of comparisons: {m}")
print(f"All significant at p_holm < 0.001? {(res_df['p_holm'] < 0.001).all()}")
print(f"Max p_holm across all 12: {res_df['p_holm'].max():.6f}")

res_df.to_csv("lime_vs_random_significance_results.csv", index=False)
print("\nSaved: lime_vs_random_significance_results.csv")