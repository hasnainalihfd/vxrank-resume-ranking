"""
resume_uploader.py

Orchestrates a single resume upload: extract text, parse structured
fields, classify industry, embed, and store. Form-provided name/email
take priority over whatever the parser extracted from the resume text.
"""

from resume_extractor import extract_text_from_pdf
from resume_parser import parse_resume
from model import get_embedding
from database import insert_resume
from industry_classifier import classify_industry


def upload_resume(pdf_path, name="", email=""):
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        return {
            "message": "Unable to extract text from resume."
        }

    parsed = parse_resume(text)

    # Prefer form values if provided, otherwise fall back to what the
    # parser extracted from the resume text itself.
    candidate_name = name if name else parsed["name"]
    candidate_email = email if email else parsed["email"]

    industry = classify_industry(text)
    embedding = get_embedding(text)

    inserted = insert_resume(
        name=candidate_name,
        email=candidate_email,
        phone=parsed["phone"],
        industry=industry,
        job_role=parsed["job_role"],
        experience=parsed["experience"],
        education=parsed["education"],
        skills=parsed["skills"],
        text=text,
        embedding=embedding
    )

    if inserted is False:
        return {
            "message": f"Resume not inserted: a resume with email "
                    f"'{candidate_email}' already exists."
        }

    return {
        "message": "Resume uploaded successfully",
    }