import re
import numpy as np
import spacy

from lime.lime_text import LimeTextExplainer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from model import get_embedding, get_embeddings

# reuse the spaCy model resume_parser.py already loads
nlp = spacy.load("en_core_web_sm")

# LIME's default splitter breaks on every non-letter char, which shreds
# "App-Service" -> "App"+"Service" and "C#" -> "C". Keep letters/digits/+/#/-
# glued together so compound tech terms survive as single tokens.
TOKEN_SPLIT_PATTERN = r"[^A-Za-z0-9\+\#\-]+"

# dates, locations, people/companies -- never a meaningful match factor
NER_TYPES_TO_STRIP = {"DATE", "GPE", "LOC", "PERSON", "ORG", "TIME", "CARDINAL"}

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")

# spaCy's small model misses standalone state abbreviations ("Redmond, WA")
# and short month names ("Jun 2021") pretty often, so just hardcode these.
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

# real words, so the generic stopword list won't catch them, but they're
# boilerplate that shows up on basically every resume regardless of fit
RESUME_BOILERPLATE = {
    "experience", "experiences", "summary", "highlights", "objective",
    "education", "references", "skills", "responsibilities", "duties",
    "reminders", "profile", "overview", "professional", "details",
    "present", "current", "company", "companies", "name", "city",
    "state", "phone", "email", "address", "date", "dates", "month",
    "year", "years", "reference", "certificate", "certificates",
    "certification", "certifications",
    # filler verbs
    "leveraging", "leveraged", "leverage", "utilizing", "utilized",
    "utilize", "demonstrated", "assisted", "performed", "conducted",
    "responsible", "achieved", "involved", "harnessing", "harnessed",
    # filler nouns
    "strengths", "productivity", "interests", "teammates", "ups"
}


def clean_resume_text(text):
    """Strips emails/URLs before LIME or spaCy ever see the text -- otherwise
    'name@gmail.com' gets shredded into 'gmail' and 'com' by the tokenizer."""
    text = EMAIL_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    return text


def get_words_to_strip(text):
    # words tied to a date/location/person/org entity, plus verbs -- resume
    # duty language ("assisted", "increased") is filler, not an actual skill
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
    job_embedding = get_embedding(job_description)  # fixed reference point while LIME perturbs the resume
    words_to_strip = get_words_to_strip(resume_text)

    def predict(texts):
        # called repeatedly by LIME on hundreds of perturbed resume versions
        # (words removed) -- has to return the real model's similarity score
        # each time, or this isn't a faithful explanation, just a guess
        embeddings = get_embeddings(texts)
        similarities = cosine_similarity(embeddings, [job_embedding])[:, 0]

        # cosine similarity can dip slightly negative; clip to a clean 0-1 so
        # LIME's binary-classifier framing (match/not-match) makes sense
        match_prob = np.clip(similarities, 0, 1)
        not_match_prob = 1 - match_prob
        return np.column_stack([not_match_prob, match_prob])

    explainer = LimeTextExplainer(
        class_names=["Not Match", "Match"],
        split_expression=TOKEN_SPLIT_PATTERN,
        random_state=random_state,
        bow=True
    )

    # ask for more features than needed since stopwords get filtered after
    explanation = explainer.explain_instance(
        resume_text, predict, num_features=max(20, top_n * 3), num_samples=num_samples
    )

    raw_factors = explanation.as_list()
    filtered_factors = [
        (word, weight) for word, weight in raw_factors
        if word.lower() not in ENGLISH_STOP_WORDS
        and word.lower() not in RESUME_BOILERPLATE
        and word.lower() not in words_to_strip
        and word.lower() not in US_STATE_ABBREVIATIONS
        and word.lower() not in MONTH_ABBREVIATIONS
        and not word.isdigit()
        and len(word) > 1
    ]

    return filtered_factors[:top_n]
