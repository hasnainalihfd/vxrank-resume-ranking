"""
significance_testing.py

Tests whether the differences between scoring configurations in your
ranking evaluation are statistically significant, or just noise.

Two independent tests, matching your two evaluations:

1. Proxy-based (evaluate_ranking.py output): Wilcoxon signed-rank test,
   paired by job_id across the 18 jobs. Non-parametric, appropriate for
   small n and no assumption of normally-distributed metric differences.
   Holm-Bonferroni correction applied since we're running multiple
   pairwise comparisons. Matched-pairs rank-biserial correlation is
   also reported as an effect size alongside each p-value (Kerby 2014
   simple difference formula) -- a p-value alone says whether a
   difference is detectable at this sample size, not how large it is.

2. Gold-based (validate_against_gold.py output): bootstrap resampling
   (2000 resamples with replacement over the 60 pairs) to get a 95% CI
   on the AUC-ROC difference between configs. If the CI excludes 0, the
   difference is significant at roughly p<0.05. The CI width and center
   already serve as this test's effect-size measure, so no separate
   effect-size addition is needed for Part 2.

Requires:
    ranking_evaluation_results.csv   (from evaluate_ranking.py, unmodified)
    gold_per_pair_scores.csv         (from the PATCHED validate_against_gold.py)

Usage:
    python significance_testing.py
"""

import csv
import random
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

RANKING_FILE = "ranking_evaluation_results.csv"
GOLD_FILE = "gold_per_pair_scores.csv"

# The comparisons that actually matter for the paper — not all 10 possible
# pairs, to avoid needless multiple-comparison penalty. Add more here if
# a specific comparison becomes relevant to a claim you want to make.
KEY_COMPARISONS = [
    ("keyword_only", "current_60_40"),   # does semantic add value over keyword alone?
    ("keyword_only", "blend_70_30"),     # same, vs. the adopted config
    ("current_60_40", "blend_70_30"),    # did changing the weights actually matter?
    ("semantic_only", "blend_70_30"),    # does adding keyword help over pure semantic?
]


# ---------------------------------------------------------------------------
# Part 1: proxy-based, paired Wilcoxon signed-rank tests
# ---------------------------------------------------------------------------

def load_ranking_results():
    with open(RANKING_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # metric_by_config[config][metric] -> {job_id: value}, so we can pair
    # values by job_id between two configs
    data = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        cfg = r["config"]
        jid = r["job_id"]
        for metric in ("precision_at_5", "precision_at_10", "ndcg_at_10"):
            data[cfg][metric][jid] = float(r[metric])
    return data


def holm_bonferroni(p_values):
    """Returns adjusted p-values via Holm-Bonferroni step-down correction."""
    n = len(p_values)
    order = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [0.0] * n
    prev_max = 0.0
    for rank, idx in enumerate(order):
        adj = (n - rank) * p_values[idx]
        adj = max(adj, prev_max)  # enforce monotonicity
        adj = min(adj, 1.0)
        adjusted[idx] = adj
        prev_max = adj
    return adjusted


def rank_biserial_effect_size(vals_a, vals_b):
    """Matched-pairs rank-biserial correlation (Kerby 2014 'simple
    difference formula'): r = (sum of ranks favoring b>a - sum of ranks
    favoring a>b) / total rank sum. Ranges -1 to 1. |r| ~0.1/0.3/0.5 are
    conventional small/medium/large benchmarks, but report the number
    itself rather than leaning on the label -- these thresholds were
    built for a different literature and don't transfer cleanly.
    Zero-difference pairs (ties) are excluded, matching scipy.wilcoxon's
    default tie handling ('wilcox' method, zero_method='wilcox').
    """
    diffs = np.asarray(vals_b) - np.asarray(vals_a)
    diffs = diffs[diffs != 0]
    n = len(diffs)
    if n == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(diffs))) + 1  # 1..n, ranked by |diff|
    pos_rank_sum = ranks[diffs > 0].sum()
    neg_rank_sum = ranks[diffs < 0].sum()
    total = pos_rank_sum + neg_rank_sum
    return (pos_rank_sum - neg_rank_sum) / total


def run_wilcoxon_tests(data):
    metrics = ("precision_at_5", "precision_at_10", "ndcg_at_10")
    results = []  # (config_a, config_b, metric, statistic, p_raw)

    for config_a, config_b in KEY_COMPARISONS:
        for metric in metrics:
            job_ids = sorted(set(data[config_a][metric]) & set(data[config_b][metric]))
            vals_a = [data[config_a][metric][j] for j in job_ids]
            vals_b = [data[config_b][metric][j] for j in job_ids]

            diffs = [b - a for a, b in zip(vals_a, vals_b)]
            if all(d == 0 for d in diffs):
                stat, p = float("nan"), 1.0  # identical, no test needed
            else:
                stat, p = wilcoxon(vals_a, vals_b)

            effect_r = rank_biserial_effect_size(vals_a, vals_b)

            results.append({
                "config_a": config_a,
                "config_b": config_b,
                "metric": metric,
                "n_jobs": len(job_ids),
                "mean_a": np.mean(vals_a),
                "mean_b": np.mean(vals_b),
                "mean_diff": np.mean(diffs),
                "wilcoxon_stat": stat,
                "p_raw": p,
                "effect_size_r": effect_r,
            })

    p_values = [r["p_raw"] for r in results]
    p_adjusted = holm_bonferroni(p_values)
    for r, p_adj in zip(results, p_adjusted):
        r["p_holm_adjusted"] = p_adj
        r["significant_at_0.05"] = p_adj < 0.05

    return results


# ---------------------------------------------------------------------------
# Part 2: gold-based, bootstrap CI on AUC-ROC differences
# ---------------------------------------------------------------------------

def load_gold_data():
    with open(GOLD_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = np.array([int(r["human_label"]) for r in rows])
    scores = {}
    config_names = [k for k in rows[0].keys() if k not in ("pair_id", "human_label")]
    for cfg in config_names:
        scores[cfg] = np.array([float(r[cfg]) for r in rows])
    return labels, scores


def bootstrap_auc_diff(labels, scores_a, scores_b, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(labels)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        boot_labels = labels[idx]
        if len(set(boot_labels)) < 2:
            continue  # skip degenerate resample with only one class present
        auc_a = roc_auc_score(boot_labels, scores_a[idx])
        auc_b = roc_auc_score(boot_labels, scores_b[idx])
        diffs.append(auc_b - auc_a)
    diffs = np.array(diffs)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "mean_diff": diffs.mean(),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "significant": not (ci_low <= 0 <= ci_high),
    }


def run_bootstrap_tests(labels, scores):
    results = []
    for config_a, config_b in KEY_COMPARISONS:
        auc_a = roc_auc_score(labels, scores[config_a])
        auc_b = roc_auc_score(labels, scores[config_b])
        boot = bootstrap_auc_diff(labels, scores[config_a], scores[config_b])
        results.append({
            "config_a": config_a,
            "config_b": config_b,
            "auc_a": auc_a,
            "auc_b": auc_b,
            **boot,
        })
    return results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def main():
    print("Loading ranking_evaluation_results.csv...")
    ranking_data = load_ranking_results()
    wilcoxon_results = run_wilcoxon_tests(ranking_data)

    print("Loading gold_per_pair_scores.csv...")
    labels, gold_scores = load_gold_data()
    bootstrap_results = run_bootstrap_tests(labels, gold_scores)

    lines = []
    lines.append("=" * 78)
    lines.append("PROXY-BASED: Wilcoxon signed-rank tests (paired across 18 jobs)")
    lines.append("Holm-Bonferroni corrected for 4 comparisons x 3 metrics = 12 tests")
    lines.append("Effect size r = matched-pairs rank-biserial correlation (-1 to 1)")
    lines.append("=" * 78)
    for r in wilcoxon_results:
        sig = "SIGNIFICANT" if r["significant_at_0.05"] else "not significant"
        lines.append(
            f"{r['config_a']:<15} vs {r['config_b']:<15} [{r['metric']}]: "
            f"mean {r['mean_a']:.4f} -> {r['mean_b']:.4f} "
            f"(diff={r['mean_diff']:+.4f}), "
            f"p_raw={r['p_raw']:.4f}, p_holm={r['p_holm_adjusted']:.4f}, "
            f"r={r['effect_size_r']:+.3f} -> {sig}"
        )

    lines.append("")
    lines.append("=" * 78)
    lines.append("GOLD-BASED: Bootstrap 95% CI on AUC-ROC differences (2000 resamples)")
    lines.append("=" * 78)
    for r in bootstrap_results:
        sig = "SIGNIFICANT" if r["significant"] else "not significant"
        lines.append(
            f"{r['config_a']:<15} (AUC={r['auc_a']:.4f}) vs "
            f"{r['config_b']:<15} (AUC={r['auc_b']:.4f}): "
            f"diff={r['mean_diff']:+.4f}, 95% CI=[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] -> {sig}"
        )

    text = "\n".join(lines)
    print("\n" + text)

    with open("significance_testing_summary.txt", "w") as f:
        f.write(text)
    print("\nWrote significance_testing_summary.txt")


if __name__ == "__main__":
    main()
    