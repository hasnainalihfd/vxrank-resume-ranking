"""
build_annotator_b_sheet.py

Generates a blinded annotation sheet for a second independent human
annotator (Annotator B), to compute genuine inter-rater reliability
alongside the existing single-annotator-vs-proxy kappa (kappa_bootstrap.py).

Design choices (documented for the paper's Methodology section):
  - proxy_label and the original human_label are stripped entirely so
    Annotator B cannot see or be influenced by either.
  - Row order is shuffled with a fixed seed (different from the original
    file's order) so Annotator B cannot infer anything from row position
    or accidentally recall the original ordering.
  - pair_id (job_id + "_" + resume_id) is retained so the completed sheet
    can be re-merged with manual_review.csv after annotation without ever
    exposing labels during the labeling process itself.

Usage:
    python build_annotator_b_sheet.py
Output:
    annotator_b_blind_sheet.csv   -- give this file to Annotator B
"""

import csv
import random

SOURCE_FILE = "manual_review.csv"
OUTPUT_FILE = "annotator_b_blind_sheet.csv"
SEED = 7  # deliberately different from other seeds used elsewhere (e.g. 42)


def main():
    with open(SOURCE_FILE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Loaded {len(rows)} pairs from {SOURCE_FILE}")

    blind_rows = []
    for row in rows:
        blind_rows.append({
            "pair_id": f"{row['job_id']}_{row['resume_id']}",
            "job_title": row["job_title"],
            "job_description": row["job_description"],
            "resume_industry": row["resume_industry"],
            "resume_text": row["resume_text"],
            "human_label_B": "",  # Annotator B fills this: 1 = relevant, 0 = not relevant
        })

    rng = random.Random(SEED)
    rng.shuffle(blind_rows)

    fieldnames = ["pair_id", "job_title", "job_description",
                  "resume_industry", "resume_text", "human_label_B"]
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(blind_rows)

    print(f"Wrote blinded, shuffled sheet to {OUTPUT_FILE}")
    print("No proxy_label or original human_label included.")
    print("Give this file to Annotator B with instructions to fill "
          "human_label_B with 1 (relevant) or 0 (not relevant) for each pair.")


if __name__ == "__main__":
    main()