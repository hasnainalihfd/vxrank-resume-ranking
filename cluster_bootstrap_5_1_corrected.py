import pandas as pd
import numpy as np

np.random.seed(42)
N_BOOT = 10000

df = pd.read_csv("ranking_evaluation_results.csv")
jobs = df["job_id"].unique()
n_jobs = len(jobs)

comparisons = [
    ("blend_70_30", "keyword_only"),
    ("blend_70_30", "current_60_40"),
    ("blend_70_30", "semantic_only"),
]
metrics = ["precision_at_5", "precision_at_10", "ndcg_at_10"]

results = []
for metric in metrics:
    wide = df.pivot(index="job_id", columns="config", values=metric)
    for c1, c2 in comparisons:
        obs_diff = (wide[c1] - wide[c2]).mean()
        boot_diffs = np.empty(N_BOOT)
        for i in range(N_BOOT):
            sample_jobs = np.random.choice(jobs, size=n_jobs, replace=True)
            resampled = wide.loc[sample_jobs]
            boot_diffs[i] = (resampled[c1] - resampled[c2]).mean()
        ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
        # two-sided bootstrap p-value: proportion of boot diffs crossing zero, doubled
        p_boot = 2 * min((boot_diffs >= 0).mean(), (boot_diffs <= 0).mean())
        p_boot = min(p_boot, 1.0)
        results.append({
            "metric": metric, "config1": c1, "config2": c2,
            "observed_mean_diff": round(obs_diff, 4),
            "ci_low": round(ci_low, 4), "ci_high": round(ci_high, 4),
            "p_boot": round(p_boot, 5)
        })

res_df = pd.DataFrame(results).sort_values("p_boot").reset_index(drop=True)
m = len(res_df)
res_df["p_holm"] = [min(1.0, p * (m - i)) for i, p in enumerate(res_df["p_boot"])]
res_df["p_holm"] = res_df["p_holm"].cummax()
res_df["significant_holm"] = res_df["p_holm"] < 0.05

print(res_df.to_string(index=False))
res_df.to_csv("section5_1_cluster_bootstrap_HOLM_CORRECTED.csv", index=False)
print("\nSaved: section5_1_cluster_bootstrap_HOLM_CORRECTED.csv")