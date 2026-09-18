"""
second_annotator_reliability.py

Computes genuine inter-rater reliability using an independent second
human annotator (Annotator B), addressing the paper's disclosed
limitation that the original kappa=0.533 measured agreement between
one human (Annotator A, the first author) and the automated proxy
heuristic -- not conventional multi-rater inter-annotator reliability.

Annotator B labeled a blinded, shuffled version of the same 60 pairs
(see build_annotator_b_sheet.py) with no visibility into either the
proxy label or Annotator A's original label.

Reports, using the same bootstrap methodology as kappa_bootstrap.py
(10,000 resamples, same seed) for direct comparability:
  - Annotator A vs. Annotator B (the genuine inter-rater reliability
    this study was missing)
  - Annotator A vs. proxy (reproduces kappa_bootstrap.py's 0.533, as
    a consistency check)
  - Annotator B vs. proxy
  - A majority/agreement breakdown across all three raters

Usage:
    python second_annotator_reliability.py
Output:
    second_annotator_reliability_results.csv
"""

import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score

np.random.seed(42)
N_BOOT = 10000

orig = pd.read_csv("manual_review.csv")
orig["pair_id"] = orig["job_id"].astype(str) + "_" + orig["resume_id"].astype(str)

try:
    annot_b = pd.read_csv("annotator_b_complete.csv", encoding="utf-8")
except UnicodeDecodeError:
    # Excel commonly saves CSVs as Windows-1252 rather than UTF-8
    annot_b = pd.read_csv("annotator_b_complete.csv", encoding="cp1252")

merged = orig.merge(
    annot_b[["pair_id", "human_label_B"]], on="pair_id", how="inner"
)
assert len(merged) == 60, f"expected 60 merged pairs, got {len(merged)}"
print(f"Merged {len(merged)} pairs across Annotator A, Annotator B, and proxy")

pairs = {
    "A_vs_B": ("human_label", "human_label_B"),
    "A_vs_proxy": ("human_label", "proxy_label"),
    "B_vs_proxy": ("human_label_B", "proxy_label"),
}

results = []
for name, (col1, col2) in pairs.items():
    r1 = merged[col1].values
    r2 = merged[col2].values
    n = len(merged)

    observed_kappa = cohen_kappa_score(r1, r2)
    agreement = (r1 == r2).mean()
    tp = ((r1 == 1) & (r2 == 1)).sum()
    tn = ((r1 == 0) & (r2 == 0)).sum()
    fp = ((r1 == 0) & (r2 == 1)).sum()
    fn = ((r1 == 1) & (r2 == 0)).sum()

    boot_kappas = []
    for _ in range(N_BOOT):
        idx = np.random.choice(n, size=n, replace=True)
        s1, s2 = r1[idx], r2[idx]
        if len(set(s1)) < 2 and len(set(s2)) < 2:
            continue
        try:
            k = cohen_kappa_score(s1, s2)
            if not np.isnan(k):
                boot_kappas.append(k)
        except Exception:
            continue
    boot_kappas = np.array(boot_kappas)
    ci_low, ci_high = np.percentile(boot_kappas, [2.5, 97.5])

    print(f"\n--- {name} ---")
    print(f"Observed kappa: {observed_kappa:.4f}")
    print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}] "
          f"({len(boot_kappas)}/{N_BOOT} valid replicates)")
    print(f"Raw agreement: {agreement:.4f} ({agreement*100:.1f}%)")
    print(f"Confusion: TP={tp} TN={tn} FP={fp} FN={fn}")

    results.append({
        "comparison": name, "n": n, "kappa": round(observed_kappa, 4),
        "ci_low": round(ci_low, 4), "ci_high": round(ci_high, 4),
        "raw_agreement": round(agreement, 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    })

res_df = pd.DataFrame(results)
res_df.to_csv("second_annotator_reliability_results.csv", index=False)
print("\nSaved: second_annotator_reliability_results.csv")

# Three-way agreement: how often do all three (A, B, proxy) agree?
all_three_agree = (
    (merged["human_label"] == merged["human_label_B"]) &
    (merged["human_label_B"] == merged["proxy_label"])
).sum()
print(f"\nAll three raters agree on {all_three_agree}/{len(merged)} pairs "
      f"({all_three_agree/len(merged)*100:.1f}%)")

# Where A and B disagree with each other, regardless of proxy
ab_disagree = merged[merged["human_label"] != merged["human_label_B"]]
print(f"A and B disagree on {len(ab_disagree)}/{len(merged)} pairs")
if len(ab_disagree) > 0:
    print("Disagreement pair_ids:", ab_disagree["pair_id"].tolist())