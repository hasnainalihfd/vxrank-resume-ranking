"""
resume_extractor.py

Extracts raw text from a PDF resume, trying PyMuPDF first and falling
back to pdfplumber if the first pass yields nothing (e.g. some scanned
or unusually-encoded PDFs).
"""

import fitz  # PyMuPDF
import pdfplumber


def extract_text_from_pdf(pdf_path):
    text = ""

    # First try PyMuPDF
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            text += page.get_text()
        doc.close()
    except Exception:
        pass

    # Fallback to pdfplumber if needed
    if len(text.strip()) == 0:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception:
            pass

    return text.strip()