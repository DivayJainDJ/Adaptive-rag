"""Local storage shared by the account database and private libraries."""

import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

DATA_DIR = Path(os.getenv(
    "ADAPTIVE_RAG_DATA_DIR", Path(__file__).resolve().parents[1] / "app_data",
))


def user_library(user_id: int) -> Path:
    return DATA_DIR / "users" / str(user_id)


@contextmanager
def database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
