import pickle

from sklearn.metrics.pairwise import cosine_similarity

from database import fetch_all
from model import get_embedding
from keyword_matching import keyword_overlap_score

# Raw cosine similarity between a job description and a resume tends to sit
# in a narrow band (rarely above ~0.6 with this embedding model). The cosine
# is rescaled linearly from [CALIBRATION_LOW, CALIBRATION_HIGH] to [0, 1] and
# clipped, and this happens BEFORE the weighted blend below. The rescaling
# therefore stretches the cosine's range by a factor of 2, so its effective
# weight in the final score is 0.7 x 2 = 1.4 (before clipping), not 0.7.
# It is not cosmetic: it changes how the semantic and keyword terms trade
# off in the final ranking.
CALIBRATION_LOW = 0.05
CALIBRATION_HIGH = 0.55

# Semantic similarity picks up meaning but gets fooled by generically
# "technical-sounding" resumes (VPN experience matching a Python/ML role).
# Keyword overlap is blunter but checks whether required terms are actually
# present. Blending both beat either alone in testing.
SEMANTIC_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3


def calibrate_score(raw_similarity):
    stretched = (raw_similarity - CALIBRATION_LOW) / (CALIBRATION_HIGH - CALIBRATION_LOW)
    return max(0.0, min(1.0, stretched))


def rank_candidates(job_description):
    candidates = fetch_all()
    if len(candidates) == 0:
        return []

    job_embedding = get_embedding(job_description)
    ranked_candidates = []

    for candidate in candidates:
        try:
            resume_embedding = pickle.loads(candidate["embedding"])
        except Exception:
            continue

        similarity = cosine_similarity([job_embedding], [resume_embedding])[0][0]
        semantic_score = calibrate_score(float(similarity))

        resume_text = candidate["text"] if "text" in candidate.keys() else ""
        kw_score, matched_keywords = keyword_overlap_score(
            job_description, resume_text or candidate["skills"] or ""
        )

        combined_score = (SEMANTIC_WEIGHT * semantic_score) + (KEYWORD_WEIGHT * kw_score)

        ranked_candidates.append({
            "id": candidate["id"],
            "name": candidate["name"],
            "email": candidate["email"],
            "phone": candidate["phone"],
            "industry": candidate["industry"],
            "job_role": candidate["job_role"],
            "experience": candidate["experience"],
            "education": candidate["education"],
            "skills": candidate["skills"],
            "status": candidate["status"],
            "score": round(combined_score, 4),
            "raw_score": round(float(similarity), 4),
            "semantic_score": round(semantic_score, 4),
            "keyword_score": round(kw_score, 4),
            "matched_keywords": matched_keywords,
        })

    ranked_candidates.sort(key=lambda x: x["score"], reverse=True)
    return ranked_candidates[:50]
