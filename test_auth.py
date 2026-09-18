"""
Basic tests for password hashing and JWT token handling.
Run with: pytest test_auth.py -v
"""

import pytest
from auth import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token,
)


def test_password_hash_is_not_plaintext():
    hashed = hash_password("mypassword123")
    assert hashed != "mypassword123"
    assert len(hashed) > 20


def test_correct_password_verifies():
    hashed = hash_password("mypassword123")
    assert verify_password("mypassword123", hashed) is True


def test_wrong_password_fails():
    hashed = hash_password("mypassword123")
    assert verify_password("wrongpassword", hashed) is False


def test_token_roundtrip_contains_correct_claims():
    token = create_access_token(name="Hasnain", role="Candidate")
    payload = decode_access_token(token)

    assert payload["sub"] == "Hasnain"
    assert payload["role"] == "Candidate"


def test_tampered_token_is_rejected():
    token = create_access_token(name="Hasnain", role="Candidate")
    tampered = token[:-2] + "xx"

    with pytest.raises(Exception):
        decode_access_token(tampered)