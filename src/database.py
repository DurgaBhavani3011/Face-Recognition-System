
import sqlite3
import json
from pathlib import Path


DATABASE_PATH = (
    Path(__file__).resolve().parent.parent
    / "database"
    / "face_database.db"
)


def initialize_database():
    """Create the face embeddings table if it does not exist."""

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)


def person_exists(person_name):
    """Check whether a person is already registered."""

    with sqlite3.connect(DATABASE_PATH) as connection:
        result = connection.execute(
            """
            SELECT 1 FROM face_embeddings
            WHERE person_name = ?
            LIMIT 1
            """,
            (person_name,)
        ).fetchone()

    return result is not None


def save_embeddings(person_name, embeddings):
    """Save multiple facial embeddings for one person."""

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.executemany(
            """
            INSERT INTO face_embeddings
            (person_name, embedding)
            VALUES (?, ?)
            """,
            [
                (person_name, json.dumps(embedding))
                for embedding in embeddings
            ]
        )


def get_all_embeddings():
    """Retrieve all registered facial embeddings."""

    with sqlite3.connect(DATABASE_PATH) as connection:
        records = connection.execute(
            """
            SELECT person_name, embedding
            FROM face_embeddings
            """
        ).fetchall()

    return [
        (name, json.loads(embedding))
        for name, embedding in records
    ]


def get_registered_people():
    """Return all registered names."""

    with sqlite3.connect(DATABASE_PATH) as connection:
        records = connection.execute(
            """
            SELECT DISTINCT person_name
            FROM face_embeddings
            ORDER BY person_name
            """
        ).fetchall()

    return [record[0] for record in records]

def get_registration_details():
    with sqlite3.connect(DATABASE_PATH) as connection:
        records = connection.execute("""
            SELECT person_name, COUNT(*)
            FROM face_embeddings
            GROUP BY person_name
            ORDER BY person_name
        """).fetchall()

    return records

