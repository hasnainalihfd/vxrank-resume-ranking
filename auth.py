import bcrypt
import jwt
import os
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
from fastapi import Header, HTTPException, Depends

load_dotenv()

SECRET_KEY = os.getenv("JWT_SECRET_KEY")

if not SECRET_KEY:
    # Falls back to a generated key so the app still runs locally without
    # a .env file, but every restart invalidates existing login tokens.
    # For anything beyond local development, set JWT_SECRET_KEY in .env.
    import secrets
    SECRET_KEY = secrets.token_hex(32)
    print(
        "WARNING: JWT_SECRET_KEY not set in environment/.env — using a "
        "temporary generated key. All existing login sessions will be "
        "invalidated on every server restart. Set JWT_SECRET_KEY in a "
        ".env file for consistent sessions."
    )

ALGORITHM = "HS256"
TOKEN_EXPIRE_HOURS = 12


def hash_password(password):
    password_bytes = password.encode("utf-8")
    hashed = bcrypt.hashpw(password_bytes, bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain_password, password_hash):
    password_bytes = plain_password.encode("utf-8")
    hash_bytes = password_hash.encode("utf-8")
    return bcrypt.checkpw(password_bytes, hash_bytes)


def create_access_token(name, role):
    expire = datetime.now(timezone.utc) + timedelta(hours=TOKEN_EXPIRE_HOURS)
    payload = {
        "sub": name,
        "role": role,
        "exp": expire
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return token


def decode_access_token(token):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Session expired, please log in again")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid session token")


def get_current_user(authorization: str = Header(None)):
    """
    FastAPI dependency: reads the 'Authorization: Bearer <token>' header,
    validates it, and returns {"name": ..., "role": ...}.
    Use this on any route that needs to know who's asking.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")

    token = authorization.split(" ", 1)[1]
    payload = decode_access_token(token)
    return {"name": payload["sub"], "role": payload["role"]}


def require_recruiter(current_user: dict = Depends(get_current_user)):
    """
    FastAPI dependency for recruiter-only routes.
    Use like: def route(user: dict = Depends(require_recruiter)):
    Raises 403 if the logged-in user isn't the Recruiter.
    """
    if current_user["role"] != "Recruiter":
        raise HTTPException(status_code=403, detail="Recruiter access only")
    return current_user


def require_candidate(current_user: dict = Depends(get_current_user)):
    """Same idea, for routes only a logged-in Candidate should use."""
    if current_user["role"] != "Candidate":
        raise HTTPException(status_code=403, detail="Candidate access only")
    return current_user