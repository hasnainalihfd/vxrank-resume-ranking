"""
batch_ingest.py

Bulk-loads a folder of resume PDFs into the SAME database and pipeline used
by the live app (resume_uploader.upload_resume -> parser -> industry
classifier -> embedding -> insert_resume). No API, no login, no browser.

WHERE TO RUN THIS:
    Copy this file into your resume_ai_system/ folder (same folder that
    contains resume_uploader.py, database.py, model.py, etc.) and run it
    from there, using the same Python environment your app already uses
    (the one with spacy + sentence-transformers installed).

USAGE:
    python batch_ingest.py --folder "C:/Users/you/Desktop/Resumes"

WHAT IT DOES:
    1. Hashes the text of every resume ALREADY in resumes.db, so it never
       re-inserts your existing 21 (or any resume already ingested).
    2. Walks every PDF in --folder.
    3. Extracts text (same extractor as the app: PyMuPDF -> pdfplumber fallback).
    4. Skips + logs: extraction failures, near-empty content, exact duplicates
       within the new batch itself.
    5. For everything that passes, calls upload_resume(pdf_path) directly --
       the exact function your /upload endpoint calls internally.
    6. Writes ingestion_log.csv (per-file outcome) and prints a summary you
       can paste straight into your paper's "Data Preprocessing" section.
"""

import argparse
import csv
import hashlib
import os
import sqlite3
import sys
import time

# These imports only work when this script sits next to them, i.e. inside
# resume_ai_system/. That's intentional -- we want the EXACT same pipeline
# the live app uses, not a reimplementation of it.
from resume_extractor import extract_text_from_pdf
from resume_uploader import upload_resume

DATABASE = "data/resumes.db"
MIN_WORDS = 50  # below this, a "resume" is almost certainly a broken extraction


def text_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_existing_hashes() -> set:
    """Hash every resume already in the DB so we never duplicate them."""
    hashes = set()
    if not os.path.exists(DATABASE):
        print(f"WARNING: {DATABASE} not found -- starting with an empty DB assumption.")
        return hashes
    conn = sqlite3.connect(DATABASE)
    cur = conn.cursor()
    try:
        cur.execute("SELECT text FROM resumes")
        rows = cur.fetchall()
        print(f"DIAGNOSTIC: fetched {len(rows)} text rows from DB")
        lengths = [len(t) if t else 0 for (t,) in rows]
        if lengths:
            print(f"DIAGNOSTIC: text lengths in DB -- min={min(lengths)} "
                  f"max={max(lengths)} avg={sum(lengths)/len(lengths):.0f}")
        for (text,) in rows:
            if text:
                hashes.add(text_hash(text))
        print(f"DIAGNOSTIC: {len(hashes)} UNIQUE hashes out of {len(rows)} rows "
              f"(if this is much less than {len(rows)}, many DB rows share "
              f"identical text)")
    finally:
        conn.close()
    return hashes


def main():
    parser = argparse.ArgumentParser(description="Bulk-load resume PDFs into resumes.db")
    parser.add_argument("--folder", required=True, help="Folder containing resume PDFs")
    parser.add_argument("--log", default="ingestion_log.csv", help="Output CSV log path")
    parser.add_argument("--limit", type=int, default=None,
                         help="Stop after processing this many files (for fast debugging)")
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"ERROR: folder not found: {args.folder}")
        sys.exit(1)

    pdf_files = sorted(
        f for f in os.listdir(args.folder) if f.lower().endswith(".pdf")
    )
    if args.limit:
        pdf_files = pdf_files[:args.limit]
    total = len(pdf_files)
    if total == 0:
        print("No PDF files found in that folder.")
        sys.exit(1)

    print(f"Found {total} PDF files in {args.folder}")
    print("Loading hashes of resumes already in the database (dedup baseline)...")
    seen_hashes = load_existing_hashes()
    print(f"  {len(seen_hashes)} existing resumes loaded as dedup baseline.\n")

    counts = {
        "success": 0,
        "extraction_failed": 0,
        "insufficient_content": 0,
        "duplicate": 0,
        "error": 0,
    }

    log_rows = []
    start = time.time()

    for i, filename in enumerate(pdf_files, start=1):
        pdf_path = os.path.join(args.folder, filename)
        status = None
        detail = ""

        try:
            text = extract_text_from_pdf(pdf_path)

            if not text.strip():
                status = "extraction_failed"
                detail = "No text extracted (image-only PDF or corrupt file)"

            elif len(text.split()) < MIN_WORDS:
                status = "insufficient_content"
                detail = f"Only {len(text.split())} words extracted"

            else:
                h = text_hash(text)
                if h in seen_hashes:
                    status = "duplicate"
                    detail = "Exact-duplicate content already ingested (pre-check)"
                    if counts["duplicate"] < 5:
                        print(f"DIAGNOSTIC DUP #{counts['duplicate']+1}: {filename} "
                              f"| words={len(text.split())} | hash={h[:16]} "
                              f"| first80={text[:80]!r}")
                else:
                    result = upload_resume(pdf_path)
                    msg = result.get("message", "")
                    if "uploaded successfully" in msg:
                        status = "success"
                        detail = msg
                        seen_hashes.add(h)
                    elif "already exists" in msg:
                        status = "duplicate"
                        detail = msg
                    else:
                        status = "extraction_failed"
                        detail = msg or "Unknown failure"

        except Exception as e:
            status = "error"
            detail = str(e)

        counts[status] += 1
        log_rows.append({"filename": filename, "status": status, "detail": detail})

        if i % 100 == 0 or i == total:
            elapsed = time.time() - start
            print(f"[{i}/{total}] processed  ({elapsed:.0f}s elapsed)  "
                  f"success={counts['success']} "
                  f"dup={counts['duplicate']} "
                  f"extract_fail={counts['extraction_failed']} "
                  f"low_content={counts['insufficient_content']} "
                  f"error={counts['error']}")

    with open(args.log, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "status", "detail"])
        writer.writeheader()
        writer.writerows(log_rows)

    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print(f"Total PDFs scanned:         {total}")
    print(f"  Successfully ingested:    {counts['success']}")
    print(f"  Extraction failures:      {counts['extraction_failed']}")
    print(f"  Insufficient content:     {counts['insufficient_content']}")
    print(f"  Duplicates skipped:       {counts['duplicate']}")
    print(f"  Other errors:             {counts['error']}")
    print(f"\nFull per-file log written to: {args.log}")
    print(f"Database now contains {len(seen_hashes)} unique resumes in total.")
    print("\nFor your paper's Data Preprocessing section:")
    print(f"  \"We processed {total} resumes from the source dataset; "
          f"{counts['extraction_failed']} were excluded due to extraction "
          f"failure, {counts['insufficient_content']} due to insufficient "
          f"content, and {counts['duplicate']} as exact duplicates, "
          f"yielding a final corpus of {len(seen_hashes)} resumes.\"")


if __name__ == "__main__":
    main()