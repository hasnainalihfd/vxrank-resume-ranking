import re
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Same philosophy as the LIME tokenizer: keep compound terms intact
# (App-Service, C++, C#), and this list is intentionally generic —
# no industry-specific words, so this works the same for a nursing job
# description as it does for a software one.
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9\+\#\-]+")

GENERIC_FILLER = {
    "experience", "experiences", "years", "year", "looking", "strong",
    "excellent", "ability", "skills", "knowledge", "understanding",
    "familiarity", "proficiency", "required", "preferred", "plus",
    "role", "position", "candidate", "candidates", "work", "working"
}


def extract_keywords(text):
    tokens = TOKEN_PATTERN.findall(text.lower())

    return [
        t for t in tokens
        if t not in ENGLISH_STOP_WORDS
        and t not in GENERIC_FILLER
        and len(t) > 1
    ]


def keyword_overlap_score(job_description, resume_text, fuzzy_threshold=85):
    """
    Returns (score, matched_keywords) where score is 0-1: the fraction of
    meaningful job-description keywords that actually appear in the resume
    (allowing near-matches, e.g. 'Djangoo' typo or 'Pythonic' vs 'Python').
    Purely derived from whatever text is passed in — no hardcoded skill
    list for any industry, so it generalizes to any job description.
    """

    job_keywords = set(extract_keywords(job_description))
    resume_keywords = extract_keywords(resume_text)

    if not job_keywords:
        return 0.0, []

    matched = []

    for job_word in job_keywords:
        for resume_word in resume_keywords:
            if fuzz.ratio(job_word, resume_word) >= fuzzy_threshold:
                matched.append(job_word)
                break

    score = len(matched) / len(job_keywords)

    return score, matched