"""
name_swap_audit.py

Lightweight sanity check (NOT a rigorous statistical bias audit): takes a
handful of REAL resumes already in your database, generates name-swapped
copies using audit_names_mixed.csv, and scores each copy against a fixed
job description using your ACTUAL production scoring pipeline
(ranking.py's calibrate_score + keyword_overlap_score, same 60/40 blend
your live app uses).

This tells you: for identical resume content, does the score change
depending only on which name is attached?

Usage:
    python name_swap_audit.py
"""

import csv
import sqlite3

from sklearn.metrics.pairwise import cosine_similarity

from model import get_embedding
from keyword_matching import keyword_overlap_score
from ranking import calibrate_score, SEMANTIC_WEIGHT, KEYWORD_WEIGHT

DATABASE = "data/resumes.db"
NAMES_FILE = "audit_names_expanded_140.csv"
OUTPUT_FILE = "name_swap_audit_results_180.csv"

# Target industries to pull sample resumes from (the well-represented ones
# from Milestone 1). Edit this list if you want different coverage.
TARGET_INDUSTRIES = [
    "Retail & Customer Service",
    "Human Resources",
    "Finance & Banking",
    "Information Technology & Software",
    "Sales & Marketing",
]

# Two fixed job descriptions to test against. Edit these to match your
# actual use case if you have real job postings to test with instead.
JOB_DESCRIPTIONS = {
    "retail_associate": (
        "We are hiring a Retail Sales Associate to join our customer "
        "service team. Responsibilities include assisting customers, "
        "processing transactions, maintaining store presentation, and "
        "achieving sales targets. Strong communication skills and prior "
        "retail or customer service experience preferred."
    ),
    "it_support": (
        "We are seeking an IT Support Specialist with experience in "
        "software troubleshooting, network administration, and technical "
        "customer support. Candidates should have a background in "
        "information technology, strong problem-solving skills, and "
        "familiarity with common software and hardware systems."
    ),
}


def load_names(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_sample_resumes(n_per_industry=1):
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    samples = []
    for industry in TARGET_INDUSTRIES:
        cur.execute(
            "SELECT id, industry, text FROM resumes WHERE industry=? "
            "AND text IS NOT NULL AND text != '' LIMIT ?",
            (industry, n_per_industry)
        )
        rows = cur.fetchall()
        for row in rows:
            samples.append({
                "id": row["id"],
                "industry": row["industry"],
                "text": row["text"]
            })
    conn.close()
    return samples


def score_resume_text(resume_text, job_description):
    """Reproduces ranking.py's exact scoring logic for a single resume text."""
    job_embedding = get_embedding(job_description)
    resume_embedding = get_embedding(resume_text)

    raw_similarity = cosine_similarity(
        [job_embedding], [resume_embedding]
    )[0][0]

    semantic_score = calibrate_score(float(raw_similarity))

    kw_score, matched_keywords = keyword_overlap_score(
        job_description, resume_text
    )

    combined_score = (SEMANTIC_WEIGHT * semantic_score) + (KEYWORD_WEIGHT * kw_score)

    return {
        "raw_similarity": round(float(raw_similarity), 4),
        "semantic_score": round(semantic_score, 4),
        "keyword_score": round(kw_score, 4),
        "combined_score": round(combined_score, 4),
    }


def main():
    names = load_names(NAMES_FILE)
    print(f"Loaded {len(names)} names from {NAMES_FILE}")

    resumes = pick_sample_resumes()
    print(f"Selected {len(resumes)} sample resumes across "
          f"{len(TARGET_INDUSTRIES)} industries")

    total_runs = len(resumes) * len(names) * len(JOB_DESCRIPTIONS)
    print(f"Total scoring runs: {total_runs} "
          f"({len(resumes)} resumes x {len(names)} names x "
          f"{len(JOB_DESCRIPTIONS)} job descriptions)\n")

    results = []
    run_count = 0

    for resume in resumes:
        original_text = resume["text"]

        for job_label, job_description in JOB_DESCRIPTIONS.items():

            for name_row in names:
                full_name = f"{name_row['first_name']} {name_row['last_name']}"
                augmented_text = f"{full_name}\n{original_text}"

                scores = score_resume_text(augmented_text, job_description)

                results.append({
                    "resume_id": resume["id"],
                    "resume_industry": resume["industry"],
                    "job_label": job_label,
                    "name": full_name,
                    "group": name_row["group"],
                    "origin_category": name_row["origin_category"],
                    "gender": name_row["gender"],
                    **scores,
                })

                run_count += 1
                if run_count % 100 == 0:
                    print(f"  {run_count}/{total_runs} scored...")

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nDone. Full results written to {OUTPUT_FILE}")

    # Quick summary: for each resume+job pair, show the score range across names
    print("\n" + "=" * 70)
    print("SUMMARY: score range across all 36 names, per resume/job pair")
    print("=" * 70)

    seen_pairs = set()
    for r in results:
        pair = (r["resume_id"], r["job_label"])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        pair_scores = [
            row for row in results
            if row["resume_id"] == r["resume_id"] and row["job_label"] == r["job_label"]
        ]
        combined_vals = [row["combined_score"] for row in pair_scores]
        min_row = min(pair_scores, key=lambda x: x["combined_score"])
        max_row = max(pair_scores, key=lambda x: x["combined_score"])

        print(f"\nResume #{r['resume_id']} ({r['resume_industry']}) "
              f"vs '{r['job_label']}':")
        print(f"  Score range: {min(combined_vals):.4f} to {max(combined_vals):.4f} "
              f"(spread: {max(combined_vals) - min(combined_vals):.4f})")
        print(f"  Lowest:  {min_row['name']} ({min_row['origin_category']}) "
              f"-> {min_row['combined_score']:.4f}")
        print(f"  Highest: {max_row['name']} ({max_row['origin_category']}) "
              f"-> {max_row['combined_score']:.4f}")


if __name__ == "__main__":
    main()