"""Read existing LiveTalk avatar, audio, and motion assets from shared storage."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
from uuid import UUID


@dataclass(frozen=True)
class LiveTalkAssets:
    avatar: Path | None
    audio: Path
    sequences: dict[UUID, Path]
    static_ids: list[UUID]


def load_livetalk_assets(avatar_id: UUID, audio_id: UUID, motion_ids: set[UUID]) -> LiveTalkAssets:
    database = os.environ.get("OMNIRT_LIVETALK_SQLITE_PATH", "").strip()
    if not database:
        raise OSError("Set OMNIRT_LIVETALK_SQLITE_PATH to resolve LiveTalk avatar and audio IDs.")
    database_path = Path(database).expanduser().resolve()
    root = Path(os.environ.get("OMNIRT_LIVETALK_MEDIA_ROOT") or database_path.parent).expanduser().resolve()

    def media_path(value: str | None) -> Path | None:
        if value:
            path = (root / value).resolve()
            if path.is_relative_to(root) and path.is_file():
                return path
        return None

    with closing(sqlite3.connect(f"{database_path.as_uri()}?mode=ro", uri=True)) as connection:
        avatar_record = connection.execute(
            "SELECT video_file FROM digital_human_avatar WHERE id IN (?, ?) AND status = 1",
            (avatar_id.hex, str(avatar_id)),
        ).fetchone()
        if avatar_record is None:
            raise FileNotFoundError(f"LiveTalk avatar {avatar_id} was not found.")
        audio_record = connection.execute(
            "SELECT audio_file FROM digital_human_audio WHERE id IN (?, ?) AND status = 1",
            (audio_id.hex, str(audio_id)),
        ).fetchone()
        audio = media_path(audio_record[0]) if audio_record else None
        if audio is None:
            raise FileNotFoundError(f"LiveTalk audio file for {audio_id} was not found.")
        records = connection.execute(
            "SELECT id, video_file, isstatic FROM digital_human_framesequence "
            "WHERE avatar_id IN (?, ?) AND status = 1 ORDER BY id",
            (avatar_id.hex, str(avatar_id)),
        ).fetchall()

    avatar = media_path(avatar_record[0])
    sequences = {}
    static_ids = []
    for sequence_id, video_file, is_static in records:
        identifier = UUID(sequence_id)
        if is_static or identifier in motion_ids:
            path = media_path(video_file)
            if path is not None:
                sequences[identifier] = path
                if is_static:
                    static_ids.append(identifier)
    missing = motion_ids.difference(sequences)
    if missing:
        raise FileNotFoundError(f"FrameSequence files are unavailable for this avatar: {', '.join(map(str, sorted(missing)))}.")
    if avatar is None and not sequences:
        raise FileNotFoundError(f"LiveTalk avatar video for {avatar_id} was not found.")
    return LiveTalkAssets(avatar, audio, sequences, static_ids)
