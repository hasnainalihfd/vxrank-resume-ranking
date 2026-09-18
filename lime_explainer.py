import re
import numpy as np
import spacy

from lime.lime_text import LimeTextExplainer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from model import get_embedding, get_embeddings

# Reuse the same spaCy model resume_parser.py already loads, so we can
# detect and strip out dates, locations, and person names — none of which
# are ever a meaningful "match factor" for any industry.
nlp = spacy.load("en_core_web_sm")

# LIME's default splitter breaks on every non-letter character, which
# shreds compound tech terms like "App-Service" -> "App" + "Service" and
# "C#" -> "C". This keeps letters, digits, +, #, and - glued together so
# terms like "App-Service", "C++", "C#", and "Node.js"-style names survive
# as single tokens.
TOKEN_SPLIT_PATTERN = r"[^A-Za-z0-9\+\#\-]+"

# Entity types that are never a meaningful match factor, regardless of
# industry: dates, locations, and people's/company names.
NER_TYPES_TO_STRIP = {"DATE", "GPE", "LOC", "PERSON", "ORG", "TIME", "CARDINAL"}

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")

# spaCy's small NER model sometimes misses standalone state abbreviations
# in addresses (e.g. "Redmond, WA") or abbreviated month names (e.g. "Jun
# 2021"). These are never a meaningful skill in any industry, so a plain
# fallback list is safe here.
US_STATE_ABBREVIATIONS = {
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id",
    "il", "in", "ia", "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms",
    "mo", "mt", "ne", "nv", "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok",
    "or", "pa", "ri", "sc", "sd", "tn", "tx", "ut", "vt", "va", "wa", "wv",
    "wi", "wy", "dc"
}

MONTH_ABBREVIATIONS = {
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec"
}

# Words that show up as resume section headers/boilerplate in nearly every
# resume regardless of actual fit — real English words, so the generic
# stopword list won't catch them, but meaningless for match explanations.
RESUME_BOILERPLATE = {
    "experience", "experiences", "summary", "highlights", "objective",
    "education", "references", "skills", "responsibilities", "duties",
    "reminders", "profile", "overview", "professional", "details",
    "present", "current", "company", "companies", "name", "city",
    "state", "phone", "email", "address", "date", "dates", "month",
    "year", "years", "reference", "certificate", "certificates",
    "certification", "certifications",
    # Generic resume filler verbs — these show up across every industry's
    # resumes (not just tech) and don't discriminate fit for any role.
    "leveraging", "leveraged", "leverage", "utilizing", "utilized",
    "utilize", "demonstrated", "assisted", "performed", "conducted",
    "responsible", "achieved", "involved", "harnessing", "harnessed",
    # Generic resume filler nouns that keep recurring regardless of
    # industry — self-description words, not actual skills.
    "strengths", "productivity", "interests", "teammates", "ups"
}


def clean_resume_text(text):
    """Strips emails and URLs before LIME/NER ever see the text — otherwise
    'name@gmail.com' gets shredded into meaningless fragments like 'gmail'
    and 'com' by the tokenizer."""

    text = EMAIL_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)

    return text


def get_words_to_strip(text):
    """Runs the resume text through spaCy once and returns a lowercased set
    of words to exclude from the explanation:
    - words belonging to a date, location, person, or organization entity
      ('June', 'Redmond', 'Microsoft'), and
    - verbs ('used', 'ordered', 'increased', 'assisted') — resume duty
      language is almost always generic filler, not an actual skill,
      regardless of industry.
    """

    doc = nlp(text)

    words_to_strip = set()

    for ent in doc.ents:
        if ent.label_ in NER_TYPES_TO_STRIP:
            for word in ent.text.split():
                words_to_strip.add(word.lower().strip(".,()"))

    for token in doc:
        if token.pos_ == "VERB":
            words_to_strip.add(token.text.lower())

    return words_to_strip


def generate_lime_explanation(job_description, resume_text, num_samples=150, random_state=None, top_n=8):

    resume_text = clean_resume_text(resume_text)

    # Fixed reference point: the job description's embedding never changes
    # while LIME perturbs the resume.
    job_embedding = get_embedding(job_description)

    words_to_strip = get_words_to_strip(resume_text)

    def predict(texts):
        """
        This is what LIME calls, repeatedly, on hundreds of perturbed
        versions of the resume (each with some words removed). It must
        return the REAL model's similarity score for each version —
        that's what makes this a faithful explanation instead of a
        disconnected guess.
        """
        embeddings = get_embeddings(texts)

        similarities = cosine_similarity(
            embeddings,
            [job_embedding]
        )[:, 0]

        # cosine similarity can dip slightly negative; clip to a clean 0-1
        # "match probability" so LIME's binary classifier framing makes sense
        match_prob = np.clip(similarities, 0, 1)
        not_match_prob = 1 - match_prob

        return np.column_stack([not_match_prob, match_prob])

    explainer = LimeTextExplainer(
        class_names=["Not Match", "Match"],
        split_expression=TOKEN_SPLIT_PATTERN,
        random_state=random_state,
        bow=True
    )

    # Ask for more features than we need, since stopwords get filtered
    # out afterward — otherwise a filtered list could end up too short.
    explanation = explainer.explain_instance(
        resume_text,
        predict,
        num_features=max(20, top_n *3),
        num_samples=num_samples
    )

    raw_factors = explanation.as_list()

    filtered_factors = [
        (word, weight)
        for word, weight in raw_factors
        if word.lower() not in ENGLISH_STOP_WORDS
        and word.lower() not in RESUME_BOILERPLATE
        and word.lower() not in words_to_strip
        and word.lower() not in US_STATE_ABBREVIATIONS
        and word.lower() not in MONTH_ABBREVIATIONS
        and not word.isdigit()
        and len(word) > 1
    ]

    return filtered_factors[:top_n]