import pickle

from sklearn.metrics.pairwise import cosine_similarity

from database import fetch_all

from model import get_embedding
from keyword_matching import keyword_overlap_score

# Raw cosine similarity between two independent texts (job description vs.
# resume) tends to sit in a narrow band even for genuinely strong matches —
# it rarely climbs above ~0.6 with this embedding model. These anchors
# stretch that narrow band onto a more human-readable 0-100% scale for
# DISPLAY only. This is a monotonic transform: it never changes who ranks
# above whom, only how the number looks. Tune these two numbers against
# your own data if real matches still look too low/high once you have more
# resumes uploaded to compare against.
CALIBRATION_LOW = 0.05
CALIBRATION_HIGH = 0.55

# How much weight semantic similarity vs. literal keyword overlap gets in
# the final score. Semantic similarity understands meaning/context but can
# be swayed by generically "technical-sounding" text (see: VPN showing up
# for a Python/ML job). Keyword overlap is blunter but catches whether the
# job's actual required terms are literally present. Blending both is more
# robust than either alone.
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

            resume_embedding = pickle.loads(

                candidate["embedding"]

            )

        except Exception:

            continue

        similarity = cosine_similarity(

            [job_embedding],

            [resume_embedding]

        )[0][0]

        semantic_score = calibrate_score(float(similarity))

        resume_text = candidate["text"] if "text" in candidate.keys() else ""

        kw_score, matched_keywords = keyword_overlap_score(

            job_description,

            resume_text or candidate["skills"] or ""

        )

        combined_score = (

            SEMANTIC_WEIGHT * semantic_score

        ) + (

            KEYWORD_WEIGHT * kw_score

        )

        ranked_candidates.append(

            {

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

                "score": round(

                    combined_score,

                    4

                ),

                "raw_score": round(

                    float(similarity),

                    4

                ),

                "semantic_score": round(

                    semantic_score,

                    4

                ),

                "keyword_score": round(

                    kw_score,

                    4

                ),

                "matched_keywords": matched_keywords

            }

        )

    ranked_candidates.sort(

        key=lambda x: x["score"],

        reverse=True

    )

    return ranked_candidates[:50]
