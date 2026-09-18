"""
Tests for the industry-neutral keyword overlap scoring used in ranking.
Run with: pytest test_keyword_matching.py -v
"""

from keyword_matching import extract_keywords, keyword_overlap_score


def test_extract_keywords_drops_stopwords_and_filler():
    keywords = extract_keywords(
        "Looking for a candidate with strong Python experience"
    )
    assert "python" in keywords
    assert "looking" not in keywords
    assert "strong" not in keywords
    assert "experience" not in keywords


def test_full_overlap_scores_high():
    job = "Registered Nurse with ICU experience"
    resume = "I am a Registered Nurse with 5 years of ICU experience"

    score, matched = keyword_overlap_score(job, resume)
    assert score > 0.5
    assert "nurse" in matched
    assert "icu" in matched


def test_no_overlap_scores_zero():
    job = "Looking for a civil engineer with AutoCAD experience"
    resume = "Professional chef with 10 years in fine dining kitchens"

    score, matched = keyword_overlap_score(job, resume)
    assert score == 0.0
    assert matched == []


def test_hyphenated_compound_terms_survive_tokenizing():
    keywords = extract_keywords("Experience with Azure App-Service required")
    assert "app-service" in keywords