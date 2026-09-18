import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from itertools import combinations

df = pd.read_csv("name_swap_audit_results_180_WITH_7CAT.csv")
df["pair_id"] = df["resume_id"].astype(str) + "_" + df["job_label"]

agg = df.groupby(["pair_id", "group"])["combined_score"].mean().reset_index()
pivot = agg.pivot(index="pair_id", columns="group", values="combined_score")

categories = pivot.columns.tolist()

# --- Omnibus Friedman test (9-category robustness check) ---
# This is the headline statistic reported in the paper for the 9-category
# check; previously this script only ran the pairwise post-hoc tests below
# and never computed/saved the omnibus result, leaving it without a saved
# artifact. Added here for full provenance.
omnibus_stat, omnibus_p = friedmanchisquare(*[pivot[c] for c in categories])
print(f"Omnibus Friedman (9-category): chi-square = {omnibus_stat:.4f}, "
      f"p = {omnibus_p:.6f}, df = {len(categories)-1}, "
      f"n_blocks = {pivot.shape[0]}")
with open("section6_friedman_9cat_omnibus.csv", "w", newline="", encoding="utf-8") as f:
    f.write("chi_square,p_value,df,n_categories,n_blocks\n")
    f.write(f"{omnibus_stat:.6f},{omnibus_p:.8f},{len(categories)-1},"
            f"{len(categories)},{pivot.shape[0]}\n")
print("Saved: section6_friedman_9cat_omnibus.csv")

results = []
for c1, c2 in combinations(categories, 2):
    s, p_raw = wilcoxon(pivot[c1], pivot[c2])
    diff = pivot[c1].mean() - pivot[c2].mean()
    results.append({"cat1": c1, "cat2": c2, "mean_diff": diff, "stat": s, "p_raw": p_raw})

res_df = pd.DataFrame(results)
res_df = res_df.sort_values("p_raw")
res_df = res_df.reset_index(drop=True)

m = len(res_df)
p_holm_list = []
for i in range(m):
    p_holm_list.append(min(1.0, res_df.loc[i, "p_raw"] * (m - i)))
res_df["p_holm"] = p_holm_list
res_df["p_holm"] = res_df["p_holm"].cummax()
res_df["significant_holm"] = res_df["p_holm"] < 0.05

print(f"Post-hoc pairwise (Holm-Bonferroni corrected across {m} comparisons):")
print(res_df.to_string(index=False))

print("\n--- Hispanic vs Black/White subgroup rows ---")
check = res_df[
    ((res_df["cat1"] == "Hispanic") | (res_df["cat2"] == "Hispanic")) &
    (res_df["cat1"].isin(["BF","BM","WF","WM","Hispanic"])) &
    (res_df["cat2"].isin(["BF","BM","WF","WM","Hispanic"]))
]
print(check.to_string(index=False))

res_df.to_csv("section6_friedman_9cat_robustness_results.csv", index=False)
print("\nSaved: section6_friedman_9cat_robustness_results.csv")