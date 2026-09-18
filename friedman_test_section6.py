import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from itertools import combinations

df = pd.read_csv("name_swap_audit_results_180_WITH_7CAT.csv")
df["pair_id"] = df["resume_id"].astype(str) + "_" + df["job_label"]

# Aggregate: mean combined_score per (pair, category)
agg = df.groupby(["pair_id", "audit_category_7"])["combined_score"].mean().reset_index()
pivot = agg.pivot(index="pair_id", columns="audit_category_7", values="combined_score")

print("Pairs x categories matrix (10 blocks x 7 treatments):")
print(pivot)
print("\nShape:", pivot.shape)

if pivot.isnull().values.any():
    print("\n*** WARNING: missing cells — a pair is missing a category. Fix before proceeding. ***")
else:
    categories = pivot.columns.tolist()
    stat, p = friedmanchisquare(*[pivot[c] for c in categories])
    print(f"\nFriedman chi-square = {stat:.4f}, p = {p:.6f}, df = {len(categories)-1}")

    # Post-hoc: paired Wilcoxon signed-rank on every category pair, Holm-Bonferroni
    results = []
    for c1, c2 in combinations(categories, 2):
        s, p_raw = wilcoxon(pivot[c1], pivot[c2])
        diff = pivot[c1].mean() - pivot[c2].mean()
        results.append({"cat1": c1, "cat2": c2, "mean_diff": diff, "stat": s, "p_raw": p_raw})

    res_df = pd.DataFrame(results).sort_values("p_raw").reset_index(drop=True)
    m = len(res_df)
    res_df["p_holm"] = [min(1.0, p * (m - i)) for i, p in enumerate(res_df["p_raw"])]
    res_df["p_holm"] = res_df["p_holm"].cummax()  # enforce monotonicity
    res_df["significant_holm"] = res_df["p_holm"] < 0.05

    print("\nPost-hoc pairwise (Holm-Bonferroni corrected):")
    print(res_df.to_string(index=False))
    res_df.to_csv("section6_friedman_posthoc_results.csv", index=False)
    print("\nSaved: section6_friedman_posthoc_results.csv")