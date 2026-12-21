"""Python password hashing and revocable, expiring API sessions."""

import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import pbkdf2_hmac, sha256
from time import time

from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, SecretStr, field_validator

from src import storage

PASSWORD_ROUNDS = 600_000
SESSION_SECONDS = 12 * 60 * 60
USERNAME = re.compile(r"[a-z0-9][a-z0-9_.-]{2,31}")
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
bearer = HTTPBearer(auto_error=False)
BROWSER_COOKIE = 'knowledgeops_session'


class Credentials(BaseModel):
    username: str
    password: SecretStr = Field(min_length=10, max_length=128)

    @field_validator("username")
    @classmethod
    def normalize_username(cls, username: str) -> str:
        username = username.strip().lower()
        if not USERNAME.fullmatch(username):
            raise ValueError("Use 3–32 letters, digits, dots, hyphens, or underscores. Start with a letter or digit.")
        return username


@dataclass(frozen=True)
class Session:
    user_id: int
    username: str
    token_hash: str


@contextmanager
def _accounts():
    with storage.database(storage.DATA_DIR / "accounts.sqlite3") as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE,
                salt BLOB NOT NULL, password_hash BLOB NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
                expires_at INTEGER NOT NULL
            )
        """)
        yield connection


def _password_hash(password: SecretStr, salt: bytes) -> bytes:
    return pbkdf2_hmac("sha256", password.get_secret_value().encode("utf-8"), salt, PASSWORD_ROUNDS)


def _token_hash(token: str) -> str:
    return sha256(token.encode("ascii")).hexdigest()


def _unauthorized(detail: str = "Sign in to continue.") -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def register(credentials: Credentials) -> dict:
    salt = secrets.token_bytes(16)
    password_hash = _password_hash(credentials.password, salt)
    with _accounts() as connection:
        try:
            connection.execute(
                "INSERT INTO users (username, salt, password_hash) VALUES (?, ?, ?)",
                (credentials.username, salt, password_hash),
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="That username is already in use.") from exc
    return {"username": credentials.username}


def login(credentials: Credentials) -> dict:
    with _accounts() as connection:
        user = connection.execute("SELECT * FROM users WHERE username = ?", (credentials.username,)).fetchone()
        salt = user["salt"] if user is not None else bytes(16)
        expected = user["password_hash"] if user is not None else bytes(32)
        matches = secrets.compare_digest(_password_hash(credentials.password, salt), expected)
        if user is None or not matches:
            raise _unauthorized("Invalid username or password.")
        token = secrets.token_urlsafe(32)
        now = int(time())
        connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        connection.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_token_hash(token), user["id"], now + SESSION_SECONDS),
        )
    return {"access_token": token, "token_type": "bearer", "expires_in": SESSION_SECONDS}


def browser_login(credentials: Credentials, request: Request, response: Response) -> dict:
    require_browser_header(request)
    session = login(credentials)
    response.set_cookie(BROWSER_COOKIE, session["access_token"], max_age=SESSION_SECONDS, httponly=True,
                        secure=request.url.scheme == "https" or os.getenv("KNOWLEDGEOPS_SECURE_COOKIE") == "1",
                        samesite="strict", path="/api")
    response.headers["Cache-Control"] = "no-store"
    return {"username": credentials.username}


def require_browser_header(request: Request) -> None:
    if request.headers.get("x-knowledgeops-client") != "react" or request.headers.get(
        "sec-fetch-site"
    ) in {"cross-site", "same-site"}:
        raise HTTPException(403, "Use the same-origin KnowledgeOps interface.")


def require_session(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Session:
    token = credentials.credentials if credentials else request.cookies.get(BROWSER_COOKIE, "")
    if not TOKEN.fullmatch(token):
        raise _unauthorized()
    if credentials is None and request.method not in {"GET", "HEAD", "OPTIONS"}:
        require_browser_header(request)
    token_hash = _token_hash(token)
    with _accounts() as connection:
        user = connection.execute(
            """SELECT users.id, users.username FROM sessions JOIN users ON users.id = sessions.user_id
               WHERE sessions.token_hash = ? AND sessions.expires_at > ?""",
            (token_hash, int(time())),
        ).fetchone()
    if user is None:
        raise _unauthorized()
    return Session(user["id"], user["username"], token_hash)


def logout(session: Session) -> dict:
    with _accounts() as connection:
        connection.execute("DELETE FROM sessions WHERE token_hash = ?", (session.token_hash,))
    return {"signed_out": True}
