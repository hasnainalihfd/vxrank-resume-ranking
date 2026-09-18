"""
compute_agreement.py

Step 2 of the hybrid ground-truth approach: compares your manually-filled
human_label against the proxy_label (industry-match heuristic) to quantify
how reliable the proxy is. This number is what makes the hybrid approach
defensible in the paper.

Usage:
    python compute_agreement.py
"""

import csv
from sklearn.metrics import cohen_kappa_score, confusion_matrix

REVIEW_FILE = "manual_review.csv"


def main():
    with open(REVIEW_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    missing = [r for r in rows if r["human_label"].strip() == ""]
    if missing:
        print(f"WARNING: {len(missing)} rows still have an empty human_label. "
              f"Finish labeling those before running this.")
        return

    proxy = [int(r["proxy_label"]) for r in rows]
    human = [int(r["human_label"]) for r in rows]

    n = len(rows)
    agree = sum(1 for p, h in zip(proxy, human) if p == h)
    agreement_rate = agree / n

    kappa = cohen_kappa_score(proxy, human)

    cm = confusion_matrix(human, proxy, labels=[1, 0])
    # cm[i][j]: row = human label, col = proxy label
    tp = cm[0][0]  # human=1, proxy=1
    fn_proxy = cm[0][1]  # human=1, proxy=0 (proxy missed a real match)
    fp_proxy = cm[1][0]  # human=0, proxy=1 (proxy over-claimed a match)
    tn = cm[1][1]  # human=0, proxy=0

    print("=" * 60)
    print("PROXY LABEL RELIABILITY CHECK")
    print("=" * 60)
    print(f"Total pairs reviewed: {n}")
    print(f"Agreement rate: {agreement_rate:.1%} ({agree}/{n})")
    print(f"Cohen's kappa: {kappa:.3f}")
    print()
    print("Kappa interpretation guide (Landis & Koch 1977):")
    print("  <0.00        Poor")
    print("  0.00-0.20    Slight")
    print("  0.21-0.40    Fair")
    print("  0.41-0.60    Moderate")
    print("  0.61-0.80    Substantial")
    print("  0.81-1.00    Almost perfect")
    print()
    print("Confusion matrix (human judgment vs. proxy label):")
    print(f"  Human=Relevant,     Proxy=Relevant:     {tp}")
    print(f"  Human=Relevant,     Proxy=Not Relevant: {fn_proxy}  <- proxy missed real matches")
    print(f"  Human=Not Relevant, Proxy=Relevant:     {fp_proxy}  <- proxy over-claimed matches")
    print(f"  Human=Not Relevant, Proxy=Not Relevant: {tn}")
    print()
    print("For your paper's methodology section:")
    print(f'  "To validate the industry-match proxy label against human '
          f'judgment, {n} resume-job pairs were independently reviewed. '
          f'The proxy achieved {agreement_rate:.1%} agreement with manual '
          f'labels (Cohen\'s kappa = {kappa:.3f})."')


if __name__ == "__main__":
    main()