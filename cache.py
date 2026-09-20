# In-memory cache for LIME explanations and bias audits -- both are
# deterministic given (candidate_id, job_description), so caching avoids
# re-running ~150 embeddings (LIME) or 16 (bias audit) every time a
# recruiter re-opens a panel. Just a bounded dict, not Redis -- fine at
# this scale, and it resetting on restart doesn't lose anything real
# since results are always re-derivable.

import hashlib

MAX_CACHE_ENTRIES = 500

_cache = {}
_cache_order = []  # tracks insertion order for simple FIFO eviction


def _make_key(prefix, candidate_id, job_description):
    # Hash the job description so cache keys stay a fixed, short size
    # regardless of how long the pasted job description is.
    jd_hash = hashlib.sha256(job_description.strip().encode("utf-8")).hexdigest()
    return f"{prefix}:{candidate_id}:{jd_hash}"


def cache_get(prefix, candidate_id, job_description):
    key = _make_key(prefix, candidate_id, job_description)
    return _cache.get(key)


def cache_set(prefix, candidate_id, job_description, value):
    key = _make_key(prefix, candidate_id, job_description)

    if key not in _cache and len(_cache_order) >= MAX_CACHE_ENTRIES:
        # Evict the oldest entry to keep memory bounded
        oldest_key = _cache_order.pop(0)
        _cache.pop(oldest_key, None)

    if key not in _cache:
        _cache_order.append(key)

    _cache[key] = value


def cache_clear():
    """Useful for tests, or if a candidate's resume gets re-uploaded/edited
    and stale cached explanations need to be invalidated."""
    _cache.clear()
    _cache_order.clear()