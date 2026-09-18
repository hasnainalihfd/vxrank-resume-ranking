from fastapi import FastAPI, Body, Query, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi import UploadFile, File, Form, Request
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from pydantic import BaseModel
from resume_uploader import upload_resume
import shutil
import os
from collections import Counter
from database import (
    fetch_all,
    fetch_candidate_by_id,
    update_candidate_status,
    delete_resume,
    create_table,
    create_users_table,
    fetch_resumes_by_name,
    create_user,
    get_user_by_name,
    update_user_password,
    get_dashboard_stats,
    get_monthly_application_counts
)
from ranking import rank_candidates
from lime_explainer import generate_lime_explanation
from bias_audit import run_bias_audit
from cache import cache_get, cache_set
from auth import hash_password, verify_password, create_access_token, get_current_user, require_recruiter, require_candidate


class StatusUpdate(BaseModel):
    status: str


class SignupRequest(BaseModel):
    name: str
    password: str


class LoginRequest(BaseModel):
    name: str
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


ALLOWED_STATUSES = {"Uploaded", "Shortlisted", "Rejected", "Interview", "Review"}


def row_to_dict(row):
    """Convert a sqlite3.Row into a JSON-safe dict, dropping the raw embedding blob."""
    d = dict(row)
    d.pop("embedding", None)
    return d


app = FastAPI()

# Rate limiting — keyed by client IP. The expensive endpoints (/rank,
# /explain, /bias-audit) each trigger real embedding-model computation,
# so without a limit here a single client could cheaply exhaust server
# resources by hammering them in a loop.
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

create_table()
create_users_table()


@app.post("/rank")
@limiter.limit("20/minute")
def rank(request: Request, job_description: str, current_user: dict = Depends(require_recruiter)):

    if not job_description.strip():

        return {
            "error":
            "Job description cannot be empty"
        }

    results = rank_candidates(job_description)

    return results

MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB — generous for a text-based resume PDF


@app.post("/upload")
@limiter.limit("10/minute")
def upload_candidate(

    request: Request,
    email: str = Form(...),
    resume: UploadFile = File(...),
    current_user: dict = Depends(require_candidate)

):

    # Read into memory first so we can enforce a real size limit and
    # validate the actual file content — trusting only the filename
    # extension or the client-supplied Content-Type header is not safe,
    # since both can be spoofed by whoever is sending the request.
    contents = resume.file.read()

    if len(contents) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Resume file is too large. Maximum allowed size is "
                    f"{MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB."
        )

    if not contents.startswith(b"%PDF"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file does not appear to be a valid PDF."
        )

    os.makedirs("uploads", exist_ok=True)

    safe_filename = os.path.basename(resume.filename)  # strip any path components

    pdf_path = os.path.join(

        "uploads",

        safe_filename

    )

    with open(pdf_path, "wb") as buffer:

        buffer.write(contents)

    # Name always comes from the logged-in account, never from the form,
    # so a candidate's status lookup reliably matches their own uploads.
    return upload_resume(

        pdf_path,

        current_user["name"],

        email

    )


@app.get("/my-status")
def my_status(current_user: dict = Depends(require_candidate)):
    rows = fetch_resumes_by_name(current_user["name"])
    return [row_to_dict(row) for row in rows]


@app.post("/signup")
@limiter.limit("5/minute")
def signup(request: Request, payload: SignupRequest):
    name = payload.name.strip()
    password = payload.password

    if not name or not password:
        raise HTTPException(
            status_code=400,
            detail="Name and password are required"
        )

    if len(password) < 6:
        raise HTTPException(
            status_code=400,
            detail="Password must be at least 6 characters"
        )

    if get_user_by_name(name):
        raise HTTPException(
            status_code=409,
            detail="That name is already taken"
        )

    # Signup always creates a Candidate account.
    # The single Recruiter account is seeded separately (see seed_recruiter.py),
    # never through this public endpoint.
    password_hash = hash_password(password)
    create_user(name, password_hash, role="Candidate")

    return {"message": "Account created", "name": name, "role": "Candidate"}


@app.post("/login")
@limiter.limit("10/minute")
def login(request: Request, payload: LoginRequest):
    user = get_user_by_name(payload.name.strip())

    if user is None or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid name or password")

    token = create_access_token(name=user["name"], role=user["role"])

    return {
        "access_token": token,
        "token_type": "bearer",
        "name": user["name"],
        "role": user["role"]
    }


@app.get("/me")
def read_current_user(current_user: dict = Depends(get_current_user)):
    return current_user


@app.post("/me/change-password")
def change_password(
    payload: ChangePasswordRequest,
    current_user: dict = Depends(get_current_user)
):
    user = get_user_by_name(current_user["name"])

    if user is None or not verify_password(payload.current_password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Current password is incorrect")

    if len(payload.new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters")

    new_hash = hash_password(payload.new_password)
    update_user_password(current_user["name"], new_hash)

    return {"message": "Password updated successfully"}


@app.get("/candidates")
def get_candidates(current_user: dict = Depends(require_recruiter)):
    rows = fetch_all()
    return [row_to_dict(row) for row in rows]


@app.get("/candidate/{candidate_id}")
def get_candidate(candidate_id: int, current_user: dict = Depends(require_recruiter)):
    row = fetch_candidate_by_id(candidate_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return row_to_dict(row)


@app.get("/explain/{candidate_id}")
@limiter.limit("15/minute")
def explain_candidate(
    request: Request,
    candidate_id: int,
    job_description: str,
    current_user: dict = Depends(require_recruiter)
):
    row = fetch_candidate_by_id(candidate_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Candidate not found")

    candidate = dict(row)
    resume_text = candidate.get("text") or ""

    if not job_description.strip() or not resume_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Both a job description and resume text are required to explain"
        )

    cached = cache_get("explain", candidate_id, job_description)
    if cached is not None:
        return cached

    explanation = generate_lime_explanation(job_description, resume_text)

    # explanation is a list of (word, weight) tuples;
    # positive weight = pushed toward "Match", negative = pushed away
    factors = [
        {"word": word, "weight": round(float(weight), 4)}
        for word, weight in explanation
    ]

    result = {
        "candidate_id": candidate_id,
        "name": candidate.get("name"),
        "factors": factors
    }

    cache_set("explain", candidate_id, job_description, result)

    return result


@app.get("/bias-audit/{candidate_id}")
@limiter.limit("15/minute")
def bias_audit_candidate(
    request: Request,
    candidate_id: int,
    job_description: str,
    current_user: dict = Depends(require_recruiter)
):
    row = fetch_candidate_by_id(candidate_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Candidate not found")

    candidate = dict(row)
    resume_text = candidate.get("text") or ""
    candidate_name = candidate.get("name") or ""

    if not job_description.strip() or not resume_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Both a job description and resume text are required to run a bias audit"
        )

    cached = cache_get("bias-audit", candidate_id, job_description)
    if cached is not None:
        return cached

    result = run_bias_audit(resume_text, candidate_name, job_description)

    response = {
        "candidate_id": candidate_id,
        "original_name": candidate_name,
        **result
    }

    cache_set("bias-audit", candidate_id, job_description, response)

    return response


@app.post("/candidate/{candidate_id}/status")
def set_candidate_status(candidate_id: int, payload: StatusUpdate, current_user: dict = Depends(require_recruiter)):
    if payload.status not in ALLOWED_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status. Must be one of {sorted(ALLOWED_STATUSES)}"
        )

    existing = fetch_candidate_by_id(candidate_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Candidate not found")

    update_candidate_status(candidate_id, payload.status)
    return {"id": candidate_id, "status": payload.status}


@app.delete("/candidate/{candidate_id}")
def remove_candidate(candidate_id: int, current_user: dict = Depends(require_recruiter)):
    existing = fetch_candidate_by_id(candidate_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Candidate not found")

    delete_resume(candidate_id)
    return {"id": candidate_id, "deleted": True}


@app.get("/dashboard/stats")
def dashboard_stats(current_user: dict = Depends(require_recruiter)):
    return get_dashboard_stats()


@app.get("/dashboard/monthly-applications")
def monthly_applications(current_user: dict = Depends(require_recruiter)):
    return get_monthly_application_counts()