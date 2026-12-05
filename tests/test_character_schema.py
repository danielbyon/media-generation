import sqlite3

import pytest

from media_generation.store import (
    SQLiteStore,
    _WRITER_EPOCH,
    _WRITER_EPOCH_FUNCTION,
)


def test_fresh_store_creates_character_revision_schema_v14(tmp_path) -> None:
    database = tmp_path / "characters.sqlite3"

    SQLiteStore(database)

    with sqlite3.connect(database) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

    assert version == 14
    assert {
        "characters",
        "character_revisions",
        "character_revision_references",
        "project_characters",
    } <= tables


def test_revision_and_reference_rows_reject_mutations_after_creation(tmp_path) -> None:
    database = tmp_path / "characters.sqlite3"
    SQLiteStore(database)
    with sqlite3.connect(database) as connection:
        connection.create_function(
            _WRITER_EPOCH_FUNCTION, 0, lambda: _WRITER_EPOCH
        )
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute(
            """INSERT INTO character_revision_references (
                revision_id, ordinal, artifact_id, publication_project_id,
                artifact_digest, label, preprocessing_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                "revision-1",
                0,
                "artifact-1",
                "project-a",
                "c" * 64,
                "reference",
                "{}",
            ),
        )
        connection.execute(
            """INSERT INTO character_revisions (
                revision_id, character_id, revision_number,
                predecessor_revision_id, creation_project_id, created_at,
                attributes_json, snapshot_digest, operation_key, operation_kind,
                mutation_request_digest
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "revision-1",
                "character-1",
                1,
                None,
                "project-a",
                "2026-12-04T12:00:00Z",
                "[]",
                "a" * 64,
                "operation-1",
                "create",
                "b" * 64,
            ),
        )
        connection.commit()

        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute(
                "UPDATE character_revisions SET attributes_json = '[]'"
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("DELETE FROM character_revisions")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute(
                "UPDATE character_revision_references SET label = 'other'"
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("DELETE FROM character_revision_references")

    with sqlite3.connect(database) as connection:
        connection.create_function(_WRITER_EPOCH_FUNCTION, 0, lambda: _WRITER_EPOCH)
        with pytest.raises(
            sqlite3.IntegrityError,
            match="character revision references are immutable",
        ):
            connection.execute(
                """INSERT INTO character_revision_references (
                    revision_id, ordinal, artifact_id, publication_project_id,
                    artifact_digest, role, label, preprocessing_json
                )
                SELECT revision_id, ordinal + 1, 'late-artifact', publication_project_id,
                       artifact_digest, role, label, preprocessing_json
                FROM character_revision_references
                LIMIT 1"""
            )
