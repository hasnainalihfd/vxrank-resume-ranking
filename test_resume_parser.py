"""
Tests for resume section-header detection — this is the logic that was
previously buggy (skills section going undetected for some resume formats).
Run with: pytest test_resume_parser.py -v
"""

from resume_parser import ResumeParser

parser = ResumeParser()


def test_exact_header_matches():
    assert parser.match_header("Skills") == "skills"
    assert parser.match_header("Experience") == "experience"
    assert parser.match_header("Education") == "education"


def test_header_with_extra_words_still_matches():
    assert parser.match_header("Technical Skills:") == "skills"
    assert parser.match_header("SKILLS & TOOLS") == "skills"
    assert parser.match_header("Core Competencies") == "skills"


def test_long_sentence_is_not_mistaken_for_a_header():
    long_line = (
        "I have strong skills in project management and communication "
        "across several teams and departments"
    )
    assert parser.match_header(long_line) is None


def test_unrelated_line_returns_none():
    assert parser.match_header("Worked at Acme Corp from 2019 to 2022") is None


def test_sections_get_split_correctly():
    resume_text = (
        "John Doe\n"
        "Skills\n"
        "Python, SQL, Communication\n"
        "Experience\n"
        "Software Engineer at Acme Corp\n"
    )

    sections = parser.detect_sections(resume_text)

    assert "Python, SQL, Communication" in sections["skills"]
    assert "Software Engineer at Acme Corp" in sections["experience"]