"""
Simple in-memory cache for expensive, deterministic computations (LIME
explanations, bias audits). Both depend only on (candidate_id, job
description) — the same pair always produces the same result, since
neither reads live external state. Caching avoids re-running ~150
embeddings (LIME) or 16 embeddings (bias audit) every time a recruiter
re-opens a panel they already looked at.

This is intentionally simple — a bounded in-memory dict, not Redis —
appropriate for this project's scale. It resets on server restart,
which is fine: results are always re-derivable, nothing is lost.
"""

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