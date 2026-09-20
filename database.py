# SQLite access layer: schema, inserts, lookups, status updates, dashboard queries.

import sqlite3
import pickle

DATABASE = "data/resumes.db"


def get_connection():
    conn = sqlite3.connect(DATABASE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def create_table():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS resumes(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT UNIQUE,
            phone TEXT,
            industry TEXT,
            job_role TEXT,
            experience TEXT,
            education TEXT,
            skills TEXT,
            text TEXT,
            embedding BLOB,
            status TEXT DEFAULT 'Uploaded',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # If this database already existed before this field was added, add it
    # now without losing existing data. Check explicitly instead of just
    # catching-and-assuming on any OperationalError, which could silently
    # swallow a real failure and leave the column missing.
    cursor.execute("PRAGMA table_info(resumes)")
    existing_columns = [row["name"] for row in cursor.fetchall()]

    if "created_at" not in existing_columns:
        # Note: SQLite's ALTER TABLE ADD COLUMN rejects CURRENT_TIMESTAMP
        # as a default (only allowed in CREATE TABLE). No default needed
        # here anyway -- insert_resume() sets created_at explicitly on
        # every new upload via datetime('now'). Old rows just get NULL,
        # which the monthly-applications query already skips.
        cursor.execute("ALTER TABLE resumes ADD COLUMN created_at TEXT")

    conn.commit()
    conn.close()


def create_users_table():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'Candidate'
        )
    """)
    conn.commit()
    conn.close()


def create_user(name, password_hash, role="Candidate"):
    # used to check an `email` var that this function never took as an
    # arg (leftover from copy-pasting insert_resume's dupe check) -- now
    # checks name uniqueness instead, which users already enforces via UNIQUE
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT id FROM users WHERE name=?", (name,))
    if cursor.fetchone():
        conn.close()
        return False

    cursor.execute(
        "INSERT INTO users(name, password_hash, role) VALUES(?,?,?)",
        (name, password_hash, role)
    )
    conn.commit()
    conn.close()
    return True


def get_user_by_name(name):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE name=?", (name,))
    row = cursor.fetchone()
    conn.close()
    return row


def update_user_password(name, new_password_hash):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE users SET password_hash=? WHERE name=?",
        (new_password_hash, name)
    )
    conn.commit()
    conn.close()


def insert_resume(name, email, phone, industry, job_role, experience,
                   education, skills, text, embedding):
    conn = get_connection()
    cursor = conn.cursor()

    if email:
        cursor.execute("SELECT id FROM resumes WHERE email=?", (email,))
        if cursor.fetchone():
            conn.close()
            return False

    cursor.execute(
        """
        INSERT INTO resumes(
            name, email, phone, industry, job_role, experience,
            education, skills, text, embedding, status, created_at
        )
        VALUES(?,?,?,?,?,?,?,?,?,?,?,datetime('now'))
        """,
        (name, email, phone, industry, job_role, experience, education,
         skills, text, pickle.dumps(embedding), "Uploaded")
    )
    conn.commit()
    conn.close()
    return True


def fetch_all():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM resumes")
    rows = cursor.fetchall()
    conn.close()
    return rows


def fetch_candidate_by_id(candidate_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM resumes WHERE id=?", (candidate_id,))
    row = cursor.fetchone()
    conn.close()
    return row


def update_candidate_status(candidate_id, status):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE resumes SET status=? WHERE id=?", (status, candidate_id)
    )
    conn.commit()
    conn.close()


def fetch_candidate_status(candidate_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT status FROM resumes WHERE id=?", (candidate_id,)
    )
    row = cursor.fetchone()
    conn.close()
    if row:
        return row["status"]
    return None


def delete_resume(candidate_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM resumes WHERE id=?", (candidate_id,))
    conn.commit()
    conn.close()


def get_dashboard_stats():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) AS c FROM resumes")
    total = cursor.fetchone()["c"]

    cursor.execute("SELECT COUNT(*) AS c FROM resumes WHERE status='Shortlisted'")
    shortlisted = cursor.fetchone()["c"]

    cursor.execute("SELECT COUNT(*) AS c FROM resumes WHERE status='Rejected'")
    rejected = cursor.fetchone()["c"]

    cursor.execute("SELECT COUNT(*) AS c FROM resumes WHERE status='Uploaded'")
    uploaded = cursor.fetchone()["c"]

    cursor.execute("SELECT COUNT(*) AS c FROM resumes WHERE status='Interview'")
    interview = cursor.fetchone()["c"]

    conn.close()

    return {
        "total": total,
        "uploaded": uploaded,
        "shortlisted": shortlisted,
        "rejected": rejected,
        "interview": interview
    }


def get_monthly_application_counts():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT strftime('%Y-%m', created_at) AS month, COUNT(*) AS c
        FROM resumes
        WHERE created_at IS NOT NULL
        GROUP BY month
        ORDER BY month ASC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [
        {"month": row["month"], "applications": row["c"]}
        for row in rows
    ]


def fetch_resumes_by_name(name):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM resumes WHERE name=? ORDER BY id DESC", (name,)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


# removed fetch_candidate_by_email() -- unused, and despite the name it
# only ever returned False/None, not candidate data. leftover scaffolding.