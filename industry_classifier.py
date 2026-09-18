import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from model import get_embeddings

# Deliberately broad, non-tech-biased label set — this is what keeps
# classification industry-neutral instead of assuming every resume is a
# software one.
INDUSTRY_LABELS = [
    "Information Technology & Software",
    "Healthcare & Medical",
    "Finance & Banking",
    "Education & Teaching",
    "Sales & Marketing",
    "Human Resources",
    "Engineering & Manufacturing",
    "Hospitality & Tourism",
    "Legal",
    "Retail & Customer Service",
    "Construction & Real Estate",
    "Media & Communications",
    "Logistics & Supply Chain",
    "Government & Public Sector",
]

# Computed once at import time and reused for every resume — avoids
# re-embedding the same fixed label list on every single upload.
_LABEL_EMBEDDINGS = get_embeddings(INDUSTRY_LABELS)


def classify_industry(resume_text, confidence_threshold=0.15):
    """
    Returns the best-matching industry label for a resume, or "" if no
    label is a confident enough match. Uses the same embedding model as
    ranking.py, so it's consistent with how the rest of the system
    understands text.
    """

    if not resume_text or not resume_text.strip():
        return ""

    resume_embedding = get_embeddings([resume_text])

    similarities = cosine_similarity(
        resume_embedding,
        _LABEL_EMBEDDINGS
    )[0]

    best_index = int(np.argmax(similarities))
    best_score = float(similarities[best_index])

    if best_score < confidence_threshold:
        return ""

    return INDUSTRY_LABELS[best_index]