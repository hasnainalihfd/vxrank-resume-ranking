"""
Tests for raw PDF text extraction.
Run with: pytest test_resume_extractor.py -v
"""

from resume_extractor import extract_text_from_pdf


def test_extracts_nonempty_text_from_sample_resume():
    text = extract_text_from_pdf("sample_resume.pdf")
    assert isinstance(text, str)
    assert len(text.strip()) > 0


def test_missing_file_does_not_crash():
    # Both PyMuPDF and pdfplumber are wrapped in try/except in
    # resume_extractor.py, so a bad path should return "" rather than
    # raise — important since a corrupted upload shouldn't 500 the API.
    text = extract_text_from_pdf("this_file_does_not_exist.pdf")
    assert text == ""