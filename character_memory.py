"""Small persistent character-description store for the Syrok Artist experiment."""
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone

DB_PATH = os.getenv("ARTIST_CHARACTER_DB", "/app/data/characters.sqlite3")


def _connect():
    if DB_PATH != ":memory:":
        os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS characters (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def list_characters():
    with closing(_connect()) as conn:
        return [dict(row) for row in conn.execute(
            "SELECT id, name, description, created_at, updated_at FROM characters ORDER BY created_at DESC"
        )]


def get_character(character_id):
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, name, description, created_at, updated_at FROM characters WHERE id=?",
            (character_id,),
        ).fetchone()
        return dict(row) if row else None


def save_character(name, description, character_id=None):
    now = datetime.now(timezone.utc).isoformat()
    character_id = character_id or str(uuid.uuid4())
    with _connect() as conn:
        exists = conn.execute("SELECT 1 FROM characters WHERE id=?", (character_id,)).fetchone()
        if exists:
            conn.execute(
                "UPDATE characters SET name=?, description=?, updated_at=? WHERE id=?",
                (name, description, now, character_id),
            )
        else:
            conn.execute(
                "INSERT INTO characters (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (character_id, name, description, now, now),
            )
        conn.commit()
    return get_character(character_id)


def delete_character(character_id):
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM characters WHERE id=?", (character_id,))
        conn.commit()
        return cursor.rowcount > 0
