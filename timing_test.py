"""
LIME explanation latency benchmark.

Times get_lime_explanation() over N repetitions on the SAME pair to get
a stable mean/SD (a single call is not a reportable number — cold-start
effects, OS scheduling noise, etc. make n=1 meaningless).

Reports:
- Per-call latency (mean, SD, min, max) at the production num_samples
  setting, so this can be quoted alongside the stability finding in
  Results — LIME Explanation Validity ("stability is moderate at
  num_samples=150, which also keeps explanation generation to ~Xs/call").

Run this, then paste the printed summary back — do not read numbers
off a partial run or extrapolate from fewer than N_REPS.
"""

import time
import csv
import statistics
from lime_validity_check import get_lime_explanation

N_REPS = 15  # enough for a defensible mean/SD; not so many it's slow to run

with open("manual_review.csv", newline="", encoding="utf-8") as f:
    row = next(csv.DictReader(f))

resume_text = row["resume_text"]
job_desc = row["job_description"]

# Warm-up call (excluded from timing) — avoids polluting the mean with
# one-time model-load / cache-population cost, which isn't representative
# of steady-state production latency.
print("Warm-up call (not timed)...")
_ = get_lime_explanation(resume_text, job_desc, seed=0)

times = []
for i in range(N_REPS):
    t0 = time.time()
    _ = get_lime_explanation(resume_text, job_desc, seed=i)
    elapsed = time.time() - t0
    times.append(elapsed)
    print(f"  Run {i+1}/{N_REPS}: {elapsed:.2f}s")

mean_t = statistics.mean(times)
sd_t = statistics.stdev(times)
median_t = statistics.median(times)
sorted_times = sorted(times)
q1 = statistics.median(sorted_times[:len(sorted_times)//2])
q3 = statistics.median(sorted_times[(len(sorted_times)+1)//2:])

print("\n--- SUMMARY (paste this back) ---")
print(f"n={N_REPS} repeated calls on ONE fixed resume-job pair "
      f"(job_id={row['job_id']}, resume_id={row['resume_id']}), "
      f"production num_samples")
print(f"Mean: {mean_t:.2f}s  SD: {sd_t:.2f}s  Min: {min(times):.2f}s  Max: {max(times):.2f}s")
print(f"Median: {median_t:.2f}s  IQR: [{q1:.2f}s, {q3:.2f}s]")
print("\nNOTE: this measures per-call latency variance on a single input, "
      "not variance across different resumes/jobs. Report the sample "
      "composition exactly as printed above in the paper -- do not "
      "describe this as 'n=15 resume-job pairs'.")

with open("timing_test_results.csv", "w", newline="", encoding="utf-8") as f:
    f.write("run,elapsed_seconds\n")
    for i, t in enumerate(times, start=1):
        f.write(f"{i},{t:.4f}\n")
print("Saved: timing_test_results.csv")