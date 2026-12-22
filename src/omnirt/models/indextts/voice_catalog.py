"""Resolve LiveTalk voice IDs against its read-only SQLite catalog."""

from __future__ import annotations

from contextlib import closing
import os
from pathlib import Path
import sqlite3
from uuid import UUID


def resolve_livetalk_prompt(voice_id: str, material_type: str) -> str:
    identifier = UUID(voice_id)
    database = os.environ.get("OMNIRT_LIVETALK_SQLITE_PATH", "").strip()
    if not database:
        raise OSError("Set OMNIRT_LIVETALK_SQLITE_PATH to resolve LiveTalk voice IDs.")
    database_path = Path(database).expanduser().resolve()
    media_root = Path(os.environ.get("OMNIRT_LIVETALK_MEDIA_ROOT") or database_path.parent).expanduser().resolve()
    with closing(sqlite3.connect(f"{database_path.as_uri()}?mode=ro", uri=True)) as connection:
        record = connection.execute(
            "SELECT wav_file FROM digital_human_voice WHERE id IN (?, ?) AND status = 1 AND material_type = ?",
            (identifier.hex, str(identifier), material_type),
        ).fetchone()
    if not record or not record[0]:
        raise FileNotFoundError(f"LiveTalk {material_type} audio was not found for {voice_id}.")
    prompt = (media_root / record[0]).resolve()
    if not prompt.is_relative_to(media_root) or not prompt.is_file():
        raise FileNotFoundError(f"LiveTalk {material_type} audio file was not found for {voice_id}.")
    return str(prompt)
