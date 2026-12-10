from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import stat
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import cast
from uuid import uuid4

import sqlite_vec  # type: ignore[import-untyped]

from context_server import platform_support
from context_server.embeddings import EMBEDDING_DIMENSIONS

_SCHEMA_VERSION = 6
LOCAL_MACHINE = "local"
# The machine a call acts for. The MCP server sets it from the caller's credential for each
# tool call; code that opens the database directly (tests, maintenance commands) acts as the
# hub's own machine. Sessions belong to one machine, and every lookup of a session by ID
# matches it, so a credential from one machine cannot act as another machine's sessions.
ACTING_MACHINE: ContextVar[str] = ContextVar("polygentic_acting_machine", default=LOCAL_MACHINE)
_ENROLLMENT_ALPHABET = "ABCDEFGHJKMNPQRSTVWXYZ23456789"
_ENROLLMENT_CODE_LENGTH = 12
_PROVIDER_ID = re.compile(r"^[a-z][a-z0-9-]{1,31}$")
_MACHINE_NAME = re.compile(r"^[a-z][a-z0-9-]{1,31}$")
_MAX_TOP_K = 50
MAX_REQUEST_HOPS = 3
MAX_OPEN_REQUESTS_PER_TARGET = 50
MAX_OPEN_REQUESTS_PER_SENDER = 50
MAX_OPEN_REQUESTS_PER_PAIR = 5
MAX_INVITED_REQUESTS_PER_TARGET = 20
_OPEN_REQUEST_STATUSES = ("pending", "claimed")
_FINAL_REQUEST_STATUSES = ("completed", "declined", "cancelled", "expired")


class MemoryStorageError(RuntimeError):
    """Raised when the persistent memory store cannot safely serve a request."""


class MemoryConflictError(RuntimeError):
    """Raised when an idempotency key or expected revision conflicts."""


class MemoryNotFoundError(RuntimeError):
    """Raised when a session or context record is not available to the caller."""


class MemoryAccessError(RuntimeError):
    """Raised when a caller attempts to write outside its owned spaces."""


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    provider: str
    label: str
    provider_space_id: str
    session_space_id: str
    created_at: str
    last_seen_at: str
    machine: str = LOCAL_MACHINE


@dataclass(frozen=True)
class WriteReceipt:
    document_id: str
    revision: int
    head_revision: int | None = None
    space_id: str | None = None


@dataclass(frozen=True)
class SupersessionReceipt:
    newer_document_id: str
    superseded_document_ids: tuple[str, ...]


@dataclass(frozen=True)
class SpaceMemberInfo:
    session_id: str
    provider: str
    role: str


@dataclass(frozen=True)
class SpaceInfo:
    space_id: str
    kind: str
    name: str
    project_space_id: str | None
    owner_session_id: str
    owner_provider: str
    archived_at: str | None
    members: tuple[SpaceMemberInfo, ...]


@dataclass(frozen=True)
class SpaceInvitationInfo:
    invitation_id: str
    space_id: str
    space_name: str
    owner_session_id: str
    inviter_session_id: str
    invited_session_id: str
    status: str
    created_at: str


@dataclass(frozen=True)
class RegisteredSessionInfo:
    session_id: str
    provider: str
    machine: str = LOCAL_MACHINE


@dataclass(frozen=True)
class MachineCredential:
    """An active machine credential, as the token verifier sees it."""

    credential_id: str
    machine: str
    provider: str
    last_used_at: str | None


@dataclass(frozen=True)
class EnrollmentCode:
    code: str
    machine: str
    provider: str
    expires_at: str


@dataclass(frozen=True)
class IssuedMachineToken:
    token: str
    machine: str
    provider: str


@dataclass(frozen=True)
class MachineProviderInfo:
    provider: str
    created_at: str
    last_used_at: str | None


@dataclass(frozen=True)
class MachineInfo:
    machine: str
    created_at: str | None
    revoked_at: str | None
    providers: tuple[MachineProviderInfo, ...]
    sessions: int
    pending_enrollments: int


@dataclass(frozen=True)
class MachineRevocation:
    machine: str
    revoked_credentials: int
    cancelled_requests: int


@dataclass(frozen=True)
class CollabRequestInfo:
    request_id: str
    space_id: str
    space_name: str
    from_session_id: str
    from_provider: str
    to_session_id: str
    to_provider: str
    kind: str
    title: str | None
    body: str | None
    record_ids: tuple[str, ...] | None
    content_available: bool
    wake: str
    status: str
    chain_id: str
    hop: int
    parent_request_id: str | None
    invitation_id: str | None
    created_at: str
    updated_at: str
    expires_at: str
    seen_at: str | None
    claim_expires_at: str | None
    result_document_id: str | None
    response_note: str | None


@dataclass(frozen=True)
class ResponseRecordInput:
    """The context record that stores a completed request's answer."""

    document_id: str
    content: str
    record_type: str
    metadata_json: str
    chunks: Sequence[ChunkInput]
    vectors: Sequence[Sequence[float]]
    embedding_model: str


@dataclass(frozen=True)
class InboxCount:
    session_id: str
    label: str
    open_requests: int
    invited_requests: int
    answered_requests: int


@dataclass(frozen=True)
class RequestDigestInfo:
    """Requests to show a session, and how many wait behind an unaccepted invitation."""

    open_requests: list[CollabRequestInfo]
    open_request_count: int
    invited_request_count: int
    answered_requests: list[CollabRequestInfo]
    answered_request_count: int


@dataclass(frozen=True)
class ChunkInput:
    text: str
    char_start: int
    char_end: int
    content_hash: str


@dataclass(frozen=True)
class RecordSnapshot:
    document_id: str
    space_id: str
    revision: int
    title: str
    content: str
    record_type: str
    metadata_json: str
    source_ref: str | None
    author_provider: str
    author_session_id: str
    created_at: str
    task_id: str | None
    status: str
    supersedes: tuple[str, ...] = ()
    superseded_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckpointSnapshot:
    head_revision: int
    record: RecordSnapshot


@dataclass(frozen=True)
class SearchCandidate:
    document_id: str
    space_id: str
    revision: int
    title: str
    record_type: str
    metadata_json: str
    source_ref: str | None
    author_provider: str
    author_session_id: str
    created_at: str
    chunk_text: str
    char_start: int
    char_end: int
    metric: float
    status: str
    supersedes: tuple[str, ...]
    superseded_by: tuple[str, ...]


class MemoryDatabase:
    def __init__(self, data_dir: Path | None = None) -> None:
        self._lock = RLock()
        self._closed = False
        self._database_path: Path | None = None
        if data_dir is None:
            database = ":memory:"
        else:
            self._prepare_data_dir(data_dir)
            self._database_path = data_dir / "context.sqlite3"
            if self._database_path.is_symlink():
                raise MemoryStorageError("Memory database must not be a symbolic link")
            database = str(self._database_path)

        try:
            self._connection = sqlite3.connect(
                database,
                timeout=10,
                check_same_thread=False,
                isolation_level=None,
            )
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA busy_timeout = 10000")
            if not hasattr(self._connection, "enable_load_extension"):
                # sqlite3.Connection only grows this method when CPython is
                # built with --enable-loadable-sqlite-extensions. Without it
                # sqlite-vec cannot load and there is no vector search, so
                # say which interpreter is at fault rather than letting an
                # AttributeError surface from the next line. Some macOS
                # Python builds ship with the support disabled, including the
                # one preinstalled on GitHub's macOS runner images.
                raise MemoryStorageError(
                    "This Python cannot load SQLite extensions, which sqlite-vec needs "
                    "for vector search. Use an interpreter built with loadable SQLite "
                    "extension support; check one with: python -c \"import sqlite3; "
                    "print(hasattr(sqlite3.connect(':memory:'), 'enable_load_extension'))\""
                )
            self._connection.enable_load_extension(True)
            sqlite_vec.load(self._connection)
            self._connection.enable_load_extension(False)
            if self._database_path is not None:
                journal_mode = self._connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]
                if journal_mode.lower() != "wal":
                    raise MemoryStorageError("SQLite could not enable WAL journaling")
                self._connection.execute("PRAGMA synchronous = FULL")
            self._initialize_schema()
            if self._database_path is not None:
                platform_support.restrict_to_owner(self._database_path, 0o600)
        except Exception:
            if hasattr(self, "_connection"):
                self._connection.close()
            raise

    @staticmethod
    def _prepare_data_dir(data_dir: Path) -> None:
        if data_dir.is_symlink():
            raise MemoryStorageError("Memory data directory must not be a symbolic link")
        data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not data_dir.is_dir():
            raise MemoryStorageError("Memory data path must be a directory")
        directory_stat = data_dir.stat()
        if not platform_support.owned_by_current_user(directory_stat):
            raise MemoryStorageError("Memory data directory must be owned by the service user")
        if platform_support.is_group_or_world_accessible(directory_stat):
            raise MemoryStorageError("Memory data directory permissions must be owner-only")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def validate_embedding_model(self, model_name: str) -> None:
        if not model_name.strip():
            raise MemoryStorageError("Embedding model name cannot be empty")
        with self._lock:
            self._ensure_open()
            stored_models = tuple(
                row[0]
                for row in self._connection.execute(
                    "SELECT DISTINCT model_name FROM chunks ORDER BY model_name"
                )
            )
        if len(stored_models) > 1:
            raise MemoryStorageError(
                "Memory database contains mixed embedding models; run context-reindex"
            )
        if stored_models and stored_models[0] != model_name:
            raise MemoryStorageError(
                f"Memory database uses embedding model '{stored_models[0]}', not "
                f"'{model_name}'; run context-reindex before starting the server"
            )

    def chunks_for_reindex(self) -> list[tuple[int, str]]:
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute(
                "SELECT id, chunk_text FROM chunks ORDER BY id"
            ).fetchall()
            return [(int(row["id"]), str(row["chunk_text"])) for row in rows]

    def replace_chunk_embeddings(
        self,
        embeddings: Sequence[tuple[int, Sequence[float]]],
        model_name: str,
    ) -> None:
        if not model_name.strip():
            raise MemoryStorageError("Embedding model name cannot be empty")
        chunk_ids = tuple(chunk_id for chunk_id, _ in embeddings)
        if len(set(chunk_ids)) != len(chunk_ids):
            raise MemoryStorageError("Reindex result contains duplicate chunk identifiers")
        for _, vector in embeddings:
            if len(vector) != EMBEDDING_DIMENSIONS or not all(
                math.isfinite(value) for value in vector
            ):
                raise MemoryStorageError("Reindex produced an incompatible embedding vector")

        with self._transaction() as connection:
            stored_ids = tuple(
                int(row["id"]) for row in connection.execute("SELECT id FROM chunks ORDER BY id")
            )
            if stored_ids != tuple(sorted(chunk_ids)):
                raise MemoryConflictError(
                    "Chunk set changed during reindex; stop the server and retry"
                )
            connection.execute("DELETE FROM chunk_vectors")
            for chunk_id, vector in embeddings:
                connection.execute(
                    "INSERT INTO chunk_vectors(rowid, embedding) VALUES (?, ?)",
                    (chunk_id, sqlite_vec.serialize_float32(vector)),
                )
            connection.execute("UPDATE chunks SET model_name = ?", (model_name,))
            vector_count = int(
                connection.execute("SELECT count(*) FROM chunk_vectors").fetchone()[0]
            )
            if vector_count != len(stored_ids):
                raise MemoryStorageError("Reindex did not rebuild every chunk embedding")

    @classmethod
    def require_stopped(cls, data_dir: Path) -> None:
        database_path = data_dir / "context.sqlite3"
        if not database_path.exists():
            return
        try:
            current = sqlite3.connect(database_path)
            try:
                checkpoint = current.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                if checkpoint is None or checkpoint[0] != 0:
                    raise MemoryConflictError(
                        "Unable to checkpoint database; stop all server processes"
                    )
            finally:
                current.close()
        except sqlite3.Error as exc:
            raise MemoryStorageError(
                "Unable to prepare database; stop all server processes"
            ) from exc
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{database_path}{suffix}")
            if sidecar.is_symlink():
                raise MemoryStorageError("Database sidecars must not be symbolic links")
            if sidecar.exists():
                raise MemoryConflictError("Database sidecars remain; stop all server processes")

    def backup_to(self, destination: Path, *, overwrite: bool = False) -> Path:
        if self._database_path is None:
            raise MemoryStorageError("An in-memory database cannot be backed up to a file")
        backup_path = destination.expanduser().absolute()
        if backup_path.resolve() == self._database_path.resolve():
            raise MemoryStorageError("Backup destination must differ from the live database")
        if backup_path.is_symlink():
            raise MemoryStorageError("Backup destination must not be a symbolic link")
        if backup_path.exists():
            backup_stat = backup_path.stat()
            if not stat.S_ISREG(backup_stat.st_mode):
                raise MemoryStorageError("Backup destination must be a regular file")
            if not platform_support.owned_by_current_user(backup_stat):
                raise MemoryStorageError("Backup destination must be owned by the service user")
            if not overwrite:
                raise MemoryConflictError(
                    "Backup destination already exists; pass overwrite=True to replace it"
                )

        parent = backup_path.parent
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if parent.is_symlink() or not parent.is_dir():
            raise MemoryStorageError("Backup destination parent must be a directory")
        if not platform_support.owned_by_current_user(parent.stat()):
            raise MemoryStorageError("Backup destination parent must be owned by the service user")

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{backup_path.name}.",
                suffix=".tmp",
                dir=parent,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                platform_support.restrict_to_owner(temporary.fileno(), 0o600)
            with self._lock:
                self._ensure_open()
                target = sqlite3.connect(temporary_path)
                try:
                    self._connection.backup(target)
                    target.enable_load_extension(True)
                    sqlite_vec.load(target)
                    target.enable_load_extension(False)
                    check = target.execute("PRAGMA quick_check").fetchone()
                    if check is None or check[0] != "ok":
                        raise MemoryStorageError("Database backup failed its integrity check")
                    if target.execute("PRAGMA foreign_key_check").fetchone() is not None:
                        raise MemoryStorageError("Database backup contains foreign-key violations")
                finally:
                    target.close()
            platform_support.fsync_file(temporary_path)
            os.replace(temporary_path, backup_path)
            temporary_path = None
            platform_support.fsync_directory(parent)
            return backup_path
        except sqlite3.Error as exc:
            raise MemoryStorageError("Unable to create a consistent SQLite backup") from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def restore_from_backup(
        cls,
        source: Path,
        data_dir: Path,
        *,
        overwrite: bool = False,
    ) -> Path:
        backup_path = source.expanduser()
        if backup_path.is_symlink():
            raise MemoryStorageError("Backup source must not be a symbolic link")
        try:
            source_stat = backup_path.stat()
        except OSError as exc:
            raise MemoryStorageError("Unable to read database backup") from exc
        if not stat.S_ISREG(source_stat.st_mode):
            raise MemoryStorageError("Backup source must be a regular file")
        if not platform_support.owned_by_current_user(source_stat):
            raise MemoryStorageError("Backup source must be owned by the service user")
        if platform_support.is_group_or_world_accessible(source_stat):
            raise MemoryStorageError("Backup source permissions must be owner-only")

        resolved_source = backup_path.resolve()
        cls._prepare_data_dir(data_dir)
        database_path = data_dir / "context.sqlite3"
        if resolved_source == database_path.resolve():
            raise MemoryStorageError("Restore source must differ from the destination database")
        if database_path.is_symlink():
            raise MemoryStorageError("Destination database must not be a symbolic link")
        if database_path.exists():
            database_stat = database_path.stat()
            if not stat.S_ISREG(database_stat.st_mode):
                raise MemoryStorageError("Destination database must be a regular file")
            if not platform_support.owned_by_current_user(database_stat):
                raise MemoryStorageError("Destination database must be owned by the service user")
            if not overwrite:
                raise MemoryConflictError(
                    "Destination database already exists; pass overwrite=True to replace it"
                )

        try:
            with tempfile.TemporaryDirectory(
                prefix=".context-restore-", dir=data_dir
            ) as temporary_dir:
                stage_dir = Path(temporary_dir)
                cls._prepare_data_dir(stage_dir)
                staged_path = stage_dir / "context.sqlite3"
                ready_path = stage_dir / "restored.sqlite3"
                source_connection = sqlite3.connect(
                    f"{resolved_source.as_uri()}?mode=ro", uri=True
                )
                try:
                    schema_version = int(
                        source_connection.execute("PRAGMA user_version").fetchone()[0]
                    )
                    if not 1 <= schema_version <= _SCHEMA_VERSION:
                        raise MemoryStorageError("Backup has an unsupported database schema")
                    source_connection.enable_load_extension(True)
                    sqlite_vec.load(source_connection)
                    source_connection.enable_load_extension(False)
                    if source_connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                        raise MemoryStorageError("Backup failed its integrity check")
                    if (
                        source_connection.execute("PRAGMA foreign_key_check").fetchone()
                        is not None
                    ):
                        raise MemoryStorageError("Backup contains foreign-key violations")
                    staged_connection = sqlite3.connect(staged_path)
                    try:
                        source_connection.backup(staged_connection)
                    finally:
                        staged_connection.close()
                finally:
                    source_connection.close()

                staged = cls(stage_dir)
                try:
                    check = staged._connection.execute("PRAGMA quick_check").fetchone()
                    if check is None or check[0] != "ok":
                        raise MemoryStorageError("Restored database failed its integrity check")
                    if (
                        staged._connection.execute("PRAGMA foreign_key_check").fetchone()
                        is not None
                    ):
                        raise MemoryStorageError(
                            "Restored database contains foreign-key violations"
                        )
                    ready = sqlite3.connect(ready_path)
                    try:
                        staged._connection.backup(ready)
                        ready.enable_load_extension(True)
                        sqlite_vec.load(ready)
                        ready.enable_load_extension(False)
                        if ready.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                            raise MemoryStorageError(
                                "Final restored database failed its integrity check"
                            )
                    finally:
                        ready.close()
                finally:
                    staged.close()

                # sqlite3.connect created ready_path at the umask's mode.
                # Restrict it before the rename, so the database never sits
                # under its final name with group or world access.
                platform_support.restrict_to_owner(ready_path, 0o600)
                cls.require_stopped(data_dir)
                os.replace(ready_path, database_path)
                platform_support.fsync_directory(data_dir)
        except sqlite3.DatabaseError as exc:
            raise MemoryStorageError("Backup is not a valid SQLite database") from exc
        except sqlite3.Error as exc:
            raise MemoryStorageError("Unable to validate or restore the database backup") from exc
        return database_path

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._ensure_open()
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except Exception:
                self._connection.rollback()
                raise
            else:
                self._connection.commit()

    def _ensure_open(self) -> None:
        if self._closed:
            raise MemoryStorageError("Memory database is closed")

    def _initialize_schema(self) -> None:
        current_version = int(self._connection.execute("PRAGMA user_version").fetchone()[0])
        if current_version > _SCHEMA_VERSION:
            raise MemoryStorageError(
                f"Memory database schema {current_version} is newer than supported "
                f"schema {_SCHEMA_VERSION}"
            )
        if current_version == _SCHEMA_VERSION:
            return
        if current_version == 1:
            self._migrate_v1_to_v2()
            self._migrate_v2_to_v3()
            self._migrate_v3_to_v4()
            self._migrate_v4_to_v5()
            self._migrate_v5_to_v6()
            return
        if current_version == 2:
            self._migrate_v2_to_v3()
            self._migrate_v3_to_v4()
            self._migrate_v4_to_v5()
            self._migrate_v5_to_v6()
            return
        if current_version == 3:
            self._migrate_v3_to_v4()
            self._migrate_v4_to_v5()
            self._migrate_v5_to_v6()
            return
        if current_version == 4:
            self._migrate_v4_to_v5()
            self._migrate_v5_to_v6()
            return
        if current_version == 5:
            self._migrate_v5_to_v6()
            return
        self._connection.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE spaces (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL CHECK (kind IN ('provider', 'session')),
                provider TEXT NOT NULL,
                owner_session_id TEXT,
                created_at TEXT NOT NULL,
                CHECK (
                    (kind = 'provider' AND owner_session_id IS NULL) OR
                    (kind = 'session' AND owner_session_id IS NOT NULL)
                )
            );
            CREATE UNIQUE INDEX provider_space_owner
                ON spaces(provider) WHERE kind = 'provider';
            CREATE UNIQUE INDEX session_space_owner
                ON spaces(owner_session_id) WHERE kind = 'session';

            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                label TEXT NOT NULL,
                provider_space_id TEXT NOT NULL REFERENCES spaces(id),
                session_space_id TEXT NOT NULL REFERENCES spaces(id),
                registration_key TEXT NOT NULL,
                registration_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                UNIQUE(provider, registration_key)
            );
            CREATE INDEX sessions_by_provider
                ON sessions(provider, last_seen_at DESC);

            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                space_id TEXT NOT NULL REFERENCES spaces(id),
                current_revision INTEGER NOT NULL CHECK (current_revision > 0),
                status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'deleted')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE document_revisions (
                document_id TEXT NOT NULL REFERENCES documents(id),
                revision INTEGER NOT NULL CHECK (revision > 0),
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                record_type TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                source_ref TEXT,
                author_provider TEXT NOT NULL,
                author_session_id TEXT NOT NULL REFERENCES sessions(id),
                task_id TEXT,
                created_at TEXT NOT NULL,
                PRIMARY KEY(document_id, revision)
            );
            CREATE INDEX document_revisions_by_author
                ON document_revisions(author_provider, author_session_id, created_at DESC);
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                char_start INTEGER NOT NULL CHECK (char_start >= 0),
                char_end INTEGER NOT NULL CHECK (char_end >= char_start),
                chunk_text TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                model_name TEXT NOT NULL,
                UNIQUE(document_id, revision, chunk_index),
                FOREIGN KEY(document_id, revision)
                    REFERENCES document_revisions(document_id, revision)
            );
            CREATE VIRTUAL TABLE chunk_fts USING fts5(title, chunk_text, tokenize = 'unicode61');
            CREATE VIRTUAL TABLE chunk_vectors
                USING vec0(embedding float[384]);

            CREATE TABLE write_requests (
                provider TEXT NOT NULL,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                idempotency_key TEXT NOT NULL,
                operation TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                document_id TEXT NOT NULL REFERENCES documents(id),
                space_id TEXT NOT NULL REFERENCES spaces(id),
                document_revision INTEGER NOT NULL,
                head_revision INTEGER,
                created_at TEXT NOT NULL,
                PRIMARY KEY(provider, session_id, idempotency_key)
            );
            CREATE TABLE checkpoint_heads (
                session_id TEXT NOT NULL REFERENCES sessions(id),
                task_id TEXT NOT NULL,
                head_revision INTEGER NOT NULL CHECK (head_revision > 0),
                document_id TEXT NOT NULL,
                document_revision INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(session_id, task_id),
                FOREIGN KEY(document_id, document_revision)
                    REFERENCES document_revisions(document_id, revision)
            );
            PRAGMA user_version = 1;
            COMMIT;
            """
        )
        self._migrate_v1_to_v2()
        self._migrate_v2_to_v3()
        self._migrate_v3_to_v4()
        self._migrate_v4_to_v5()
        self._migrate_v5_to_v6()

    def _migrate_v1_to_v2(self) -> None:
        self._connection.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS supersession_edges (
                newer_document_id TEXT NOT NULL REFERENCES documents(id),
                older_document_id TEXT NOT NULL REFERENCES documents(id),
                created_by_provider TEXT NOT NULL,
                created_by_session_id TEXT NOT NULL REFERENCES sessions(id),
                created_at TEXT NOT NULL,
                PRIMARY KEY(newer_document_id, older_document_id),
                CHECK (newer_document_id <> older_document_id)
            );
            CREATE INDEX IF NOT EXISTS supersession_edges_by_older
                ON supersession_edges(older_document_id, newer_document_id);

            CREATE TABLE IF NOT EXISTS document_status_events (
                id INTEGER PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(id),
                content_revision INTEGER NOT NULL,
                prior_status TEXT NOT NULL CHECK (prior_status IN ('active', 'superseded')),
                new_status TEXT NOT NULL CHECK (new_status IN ('superseded', 'deleted')),
                actor_provider TEXT NOT NULL,
                actor_session_id TEXT NOT NULL REFERENCES sessions(id),
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS document_status_events_by_document
                ON document_status_events(document_id, id);

            CREATE TABLE IF NOT EXISTS supersession_requests (
                provider TEXT NOT NULL,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                idempotency_key TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(provider, session_id, idempotency_key)
            );
            PRAGMA user_version = 2;
            COMMIT;
            """
        )

    def _migrate_v2_to_v3(self) -> None:
        self._connection.executescript(
            """
            BEGIN IMMEDIATE;
            ALTER TABLE spaces ADD COLUMN space_type TEXT NOT NULL DEFAULT 'session'
                CHECK (space_type IN ('provider', 'session', 'project', 'shared'));
            ALTER TABLE spaces ADD COLUMN name TEXT NOT NULL DEFAULT '';
            ALTER TABLE spaces ADD COLUMN archived_at TEXT;
            ALTER TABLE spaces ADD COLUMN project_space_id TEXT REFERENCES spaces(id)
                CHECK (project_space_id IS NULL OR space_type = 'shared');
            UPDATE spaces SET space_type = 'provider' WHERE kind = 'provider';
            DROP INDEX session_space_owner;
            CREATE UNIQUE INDEX session_space_owner
                ON spaces(owner_session_id) WHERE space_type = 'session';

            CREATE TABLE space_memberships (
                space_id TEXT NOT NULL REFERENCES spaces(id),
                session_id TEXT NOT NULL REFERENCES sessions(id),
                role TEXT NOT NULL CHECK (role IN ('owner', 'member')),
                added_by_session_id TEXT NOT NULL REFERENCES sessions(id),
                created_at TEXT NOT NULL,
                PRIMARY KEY(space_id, session_id)
            );
            CREATE INDEX space_memberships_by_session
                ON space_memberships(session_id, space_id);

            CREATE TABLE space_invitations (
                id TEXT PRIMARY KEY,
                space_id TEXT NOT NULL REFERENCES spaces(id),
                invited_session_id TEXT NOT NULL REFERENCES sessions(id),
                invited_by_session_id TEXT NOT NULL REFERENCES sessions(id),
                status TEXT NOT NULL CHECK (status IN ('pending', 'accepted', 'revoked', 'left')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX one_pending_space_invitation
                ON space_invitations(space_id, invited_session_id)
                WHERE status = 'pending';
            CREATE INDEX space_invitations_by_target
                ON space_invitations(invited_session_id, status, created_at DESC);
            CREATE INDEX space_invitations_by_inviter
                ON space_invitations(invited_by_session_id, status, created_at DESC);

            CREATE TABLE space_membership_events (
                id INTEGER PRIMARY KEY,
                space_id TEXT NOT NULL REFERENCES spaces(id),
                subject_session_id TEXT NOT NULL REFERENCES sessions(id),
                actor_session_id TEXT NOT NULL REFERENCES sessions(id),
                event TEXT NOT NULL CHECK (
                    event IN ('created', 'invited', 'accepted', 'revoked', 'left', 'archived')
                ),
                created_at TEXT NOT NULL
            );
            CREATE INDEX space_membership_events_by_space
                ON space_membership_events(space_id, id);

            CREATE TABLE space_creation_requests (
                provider TEXT NOT NULL,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                idempotency_key TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                space_id TEXT NOT NULL REFERENCES spaces(id),
                created_at TEXT NOT NULL,
                PRIMARY KEY(provider, session_id, idempotency_key)
            );
            PRAGMA user_version = 3;
            COMMIT;
            """
        )

    def _migrate_v3_to_v4(self) -> None:
        self._connection.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE collab_requests (
                id TEXT PRIMARY KEY,
                space_id TEXT NOT NULL REFERENCES spaces(id),
                from_session_id TEXT NOT NULL REFERENCES sessions(id),
                to_session_id TEXT NOT NULL REFERENCES sessions(id),
                invitation_id TEXT REFERENCES space_invitations(id),
                kind TEXT NOT NULL CHECK (kind IN ('question', 'review', 'task', 'handoff')),
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                record_ids_json TEXT NOT NULL,
                wake TEXT NOT NULL CHECK (wake IN ('none', 'if_idle', 'now')),
                status TEXT NOT NULL CHECK (
                    status IN (
                        'pending', 'claimed', 'completed', 'declined', 'cancelled', 'expired'
                    )
                ),
                chain_id TEXT NOT NULL,
                hop INTEGER NOT NULL CHECK (hop >= 0),
                parent_request_id TEXT REFERENCES collab_requests(id),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                seen_at TEXT,
                claim_expires_at TEXT,
                result_document_id TEXT REFERENCES documents(id),
                response_note TEXT,
                response_hash TEXT,
                sender_seen_at TEXT,
                CHECK (from_session_id <> to_session_id)
            );
            CREATE INDEX collab_requests_by_target
                ON collab_requests(to_session_id, status, created_at DESC);
            CREATE INDEX collab_requests_by_sender
                ON collab_requests(from_session_id, status, created_at DESC);
            CREATE INDEX collab_requests_by_chain
                ON collab_requests(chain_id, hop);
            CREATE INDEX collab_requests_by_expiry
                ON collab_requests(status, expires_at);

            CREATE TABLE collab_request_events (
                id INTEGER PRIMARY KEY,
                request_id TEXT NOT NULL REFERENCES collab_requests(id),
                actor_session_id TEXT REFERENCES sessions(id),
                event TEXT NOT NULL CHECK (
                    event IN (
                        'created', 'seen', 'claimed', 'released', 'completed',
                        'declined', 'cancelled', 'expired'
                    )
                ),
                created_at TEXT NOT NULL
            );
            CREATE INDEX collab_request_events_by_request
                ON collab_request_events(request_id, id);

            CREATE TABLE collab_request_creations (
                provider TEXT NOT NULL,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                idempotency_key TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                request_id TEXT NOT NULL REFERENCES collab_requests(id),
                created_at TEXT NOT NULL,
                PRIMARY KEY(provider, session_id, idempotency_key)
            );
            PRAGMA user_version = 4;
            COMMIT;
            """
        )

    def _migrate_v4_to_v5(self) -> None:
        # The activity log is written by triggers on the tables that already record each
        # change, so a row lands in the same transaction as its change and no write path
        # can forget it. Rows name what changed by id; the operator view joins titles in
        # when it serves them, so the log itself never holds request bodies or record text.
        self._connection.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE activity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                actor_kind TEXT NOT NULL CHECK (actor_kind IN ('session', 'system', 'operator')),
                actor_session_id TEXT,
                verb TEXT NOT NULL,
                space_id TEXT,
                subject_session_id TEXT,
                request_id TEXT,
                document_id TEXT,
                detail_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX activity_by_time ON activity(created_at);
            CREATE INDEX activity_by_actor_verb ON activity(actor_session_id, verb, created_at);

            INSERT INTO activity(
                created_at, actor_kind, actor_session_id, verb, space_id,
                subject_session_id, request_id, document_id, detail_json
            )
            SELECT created_at, actor_kind, actor_session_id, verb, space_id,
                   subject_session_id, request_id, document_id, detail_json
            FROM (
                SELECT created_at, 0 AS source, rowid AS source_id, 'session' AS actor_kind,
                       id AS actor_session_id, 'session_registered' AS verb,
                       NULL AS space_id, NULL AS subject_session_id, NULL AS request_id,
                       NULL AS document_id, '{}' AS detail_json
                FROM sessions
                UNION ALL
                SELECT created_at, 1, id, 'session', actor_session_id, 'space_' || event,
                       space_id, subject_session_id, NULL, NULL, '{}'
                FROM space_membership_events
                UNION ALL
                SELECT r.created_at, 2, r.rowid, 'session', r.author_session_id,
                       CASE r.record_type WHEN 'checkpoint' THEN 'checkpoint_put'
                           ELSE 'record_put' END,
                       d.space_id, NULL, NULL, r.document_id,
                       json_object('revision', r.revision, 'record_type', r.record_type)
                FROM document_revisions AS r JOIN documents AS d ON d.id = r.document_id
                UNION ALL
                SELECT created_at, 3, id, 'session', actor_session_id, 'record_' || new_status,
                       (SELECT space_id FROM documents WHERE id = document_id), NULL, NULL,
                       document_id, '{}'
                FROM document_status_events
                UNION ALL
                SELECT e.created_at, 4, e.id,
                       CASE WHEN e.actor_session_id IS NULL THEN 'system' ELSE 'session' END,
                       e.actor_session_id, 'request_' || e.event, q.space_id, q.to_session_id,
                       e.request_id, NULL, '{}'
                FROM collab_request_events AS e JOIN collab_requests AS q ON q.id = e.request_id
            )
            ORDER BY created_at, source, source_id;

            CREATE TRIGGER activity_session_registered AFTER INSERT ON sessions
            BEGIN
                INSERT INTO activity(created_at, actor_kind, actor_session_id, verb)
                VALUES (NEW.created_at, 'session', NEW.id, 'session_registered');
            END;
            CREATE TRIGGER activity_session_resumed AFTER UPDATE OF last_seen_at ON sessions
            WHEN NEW.last_seen_at <> OLD.last_seen_at
            BEGIN
                INSERT INTO activity(created_at, actor_kind, actor_session_id, verb)
                VALUES (NEW.last_seen_at, 'session', NEW.id, 'session_resumed');
            END;
            CREATE TRIGGER activity_space_event AFTER INSERT ON space_membership_events
            BEGIN
                INSERT INTO activity(
                    created_at, actor_kind, actor_session_id, verb, space_id, subject_session_id
                )
                VALUES (
                    NEW.created_at, 'session', NEW.actor_session_id, 'space_' || NEW.event,
                    NEW.space_id, NEW.subject_session_id
                );
            END;
            CREATE TRIGGER activity_record_revision AFTER INSERT ON document_revisions
            BEGIN
                INSERT INTO activity(
                    created_at, actor_kind, actor_session_id, verb, space_id, document_id,
                    detail_json
                )
                VALUES (
                    NEW.created_at, 'session', NEW.author_session_id,
                    CASE NEW.record_type WHEN 'checkpoint' THEN 'checkpoint_put'
                        ELSE 'record_put' END,
                    (SELECT space_id FROM documents WHERE id = NEW.document_id),
                    NEW.document_id,
                    json_object('revision', NEW.revision, 'record_type', NEW.record_type)
                );
            END;
            CREATE TRIGGER activity_record_status AFTER INSERT ON document_status_events
            BEGIN
                INSERT INTO activity(
                    created_at, actor_kind, actor_session_id, verb, space_id, document_id
                )
                VALUES (
                    NEW.created_at, 'session', NEW.actor_session_id, 'record_' || NEW.new_status,
                    (SELECT space_id FROM documents WHERE id = NEW.document_id),
                    NEW.document_id
                );
            END;
            CREATE TRIGGER activity_request_event AFTER INSERT ON collab_request_events
            BEGIN
                INSERT INTO activity(
                    created_at, actor_kind, actor_session_id, verb, space_id,
                    subject_session_id, request_id
                )
                VALUES (
                    NEW.created_at,
                    CASE WHEN NEW.actor_session_id IS NULL THEN 'system' ELSE 'session' END,
                    NEW.actor_session_id, 'request_' || NEW.event,
                    (SELECT space_id FROM collab_requests WHERE id = NEW.request_id),
                    (SELECT to_session_id FROM collab_requests WHERE id = NEW.request_id),
                    NEW.request_id
                );
            END;
            PRAGMA user_version = 5;
            COMMIT;
            """
        )

    def _migrate_v5_to_v6(self) -> None:
        # Machines: every session belongs to the machine whose credential registered it.
        # Sessions that existed before machines did were all registered on the hub, so they
        # belong to the local machine. Remote machines and their credentials live here, not
        # in the credential file, so the operator can issue and revoke them while the server
        # runs. Only digests of tokens and enrollment codes are stored.
        self._connection.executescript(
            f"""
            BEGIN IMMEDIATE;
            ALTER TABLE sessions ADD COLUMN machine TEXT NOT NULL DEFAULT '{LOCAL_MACHINE}';
            CREATE INDEX sessions_by_machine
                ON sessions(machine, provider, last_seen_at DESC);

            CREATE TABLE machines (
                name TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                revoked_at TEXT
            );

            CREATE TABLE machine_credentials (
                id TEXT PRIMARY KEY,
                machine TEXT NOT NULL REFERENCES machines(name),
                provider TEXT NOT NULL,
                token_sha256 TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                last_used_at TEXT,
                revoked_at TEXT
            );
            CREATE UNIQUE INDEX machine_credentials_active
                ON machine_credentials(machine, provider) WHERE revoked_at IS NULL;

            CREATE TABLE machine_enrollments (
                code_sha256 TEXT PRIMARY KEY,
                machine TEXT NOT NULL REFERENCES machines(name),
                provider TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used_at TEXT
            );
            PRAGMA user_version = 6;
            COMMIT;
            """
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat(timespec="microseconds")

    @staticmethod
    def _session_info(row: sqlite3.Row) -> SessionInfo:
        return SessionInfo(
            session_id=row["id"],
            provider=row["provider"],
            label=row["label"],
            provider_space_id=row["provider_space_id"],
            session_space_id=row["session_space_id"],
            created_at=row["created_at"],
            last_seen_at=row["last_seen_at"],
            machine=row["machine"],
        )

    def _get_session(
        self, connection: sqlite3.Connection, provider: str, session_id: str
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM sessions WHERE id = ? AND provider = ? AND machine = ?",
            (session_id, provider, ACTING_MACHINE.get()),
        ).fetchone()
        if row is None:
            raise MemoryNotFoundError("Session not found for authenticated provider")
        return cast(sqlite3.Row, row)

    def register_session(self, provider: str, label: str, idempotency_key: str) -> SessionInfo:
        registration_hash = hashlib.sha256(
            json.dumps({"label": label}, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        machine = ACTING_MACHINE.get()
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM sessions WHERE provider = ? AND registration_key = ?",
                (provider, idempotency_key),
            ).fetchone()
            if existing is not None:
                if (
                    existing["registration_hash"] != registration_hash
                    or existing["machine"] != machine
                ):
                    raise MemoryConflictError("Registration idempotency key was reused")
                return self._session_info(existing)

            provider_space = connection.execute(
                "SELECT id FROM spaces WHERE provider = ? AND kind = 'provider'",
                (provider,),
            ).fetchone()
            provider_space_id = (
                str(provider_space["id"]) if provider_space is not None else str(uuid4())
            )
            session_id = str(uuid4())
            session_space_id = str(uuid4())
            now = self._now()
            if provider_space is None:
                connection.execute(
                    "INSERT INTO spaces(id, kind, provider, space_type, created_at) "
                    "VALUES (?, 'provider', ?, 'provider', ?)",
                    (provider_space_id, provider, now),
                )
            connection.execute(
                "INSERT INTO spaces(id, kind, provider, owner_session_id, created_at) "
                "VALUES (?, 'session', ?, ?, ?)",
                (session_space_id, provider, session_id, now),
            )
            connection.execute(
                """
                INSERT INTO sessions(
                    id, provider, label, provider_space_id, session_space_id,
                    registration_key, registration_hash, created_at, last_seen_at, machine
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    provider,
                    label,
                    provider_space_id,
                    session_space_id,
                    idempotency_key,
                    registration_hash,
                    now,
                    now,
                    machine,
                ),
            )
            return SessionInfo(
                session_id=session_id,
                provider=provider,
                label=label,
                provider_space_id=provider_space_id,
                session_space_id=session_space_id,
                created_at=now,
                last_seen_at=now,
                machine=machine,
            )

    def list_sessions(self, provider: str) -> list[SessionInfo]:
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute(
                "SELECT * FROM sessions WHERE provider = ? AND machine = ? "
                "ORDER BY last_seen_at DESC, id",
                (provider, ACTING_MACHINE.get()),
            ).fetchall()
            return [self._session_info(row) for row in rows]

    def resume_session(self, provider: str, session_id: str) -> SessionInfo:
        with self._transaction() as connection:
            row = self._get_session(connection, provider, session_id)
            now = self._now()
            connection.execute(
                "UPDATE sessions SET last_seen_at = ? WHERE id = ?",
                (now, session_id),
            )
            updated = dict(row)
            updated["last_seen_at"] = now
            return SessionInfo(
                session_id=str(updated["id"]),
                provider=str(updated["provider"]),
                label=str(updated["label"]),
                provider_space_id=str(updated["provider_space_id"]),
                session_space_id=str(updated["session_space_id"]),
                created_at=str(updated["created_at"]),
                last_seen_at=now,
                machine=str(updated["machine"]),
            )

    def session_space(self, provider: str, session_id: str) -> str:
        with self._lock:
            self._ensure_open()
            row = self._get_session(self._connection, provider, session_id)
            return str(row["session_space_id"])

    @staticmethod
    def _space_info(
        connection: sqlite3.Connection, row: sqlite3.Row
    ) -> SpaceInfo:
        members = connection.execute(
            """
            SELECT m.session_id, s.provider, m.role
            FROM space_memberships AS m
            JOIN sessions AS s ON s.id = m.session_id
            WHERE m.space_id = ?
            ORDER BY CASE m.role WHEN 'owner' THEN 0 ELSE 1 END, m.session_id
            """,
            (row["id"],),
        ).fetchall()
        return SpaceInfo(
            space_id=str(row["id"]),
            kind=str(row["space_type"]),
            name=str(row["name"]),
            project_space_id=row["project_space_id"],
            owner_session_id=str(row["owner_session_id"]),
            owner_provider=str(row["provider"]),
            archived_at=row["archived_at"],
            members=tuple(
                SpaceMemberInfo(
                    session_id=str(member["session_id"]),
                    provider=str(member["provider"]),
                    role=str(member["role"]),
                )
                for member in members
            ),
        )

    @staticmethod
    def _invitation_info(row: sqlite3.Row) -> SpaceInvitationInfo:
        return SpaceInvitationInfo(
            invitation_id=str(row["id"]),
            space_id=str(row["space_id"]),
            space_name=str(row["name"]),
            owner_session_id=str(row["owner_session_id"]),
            inviter_session_id=str(row["invited_by_session_id"]),
            invited_session_id=str(row["invited_session_id"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
        )

    def list_registered_sessions(self) -> list[RegisteredSessionInfo]:
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute(
                "SELECT id, provider, machine FROM sessions ORDER BY provider, machine, id"
            ).fetchall()
            return [
                RegisteredSessionInfo(
                    session_id=str(row["id"]),
                    provider=str(row["provider"]),
                    machine=str(row["machine"]),
                )
                for row in rows
            ]

    def create_space(
        self,
        provider: str,
        session_id: str,
        kind: str,
        name: str,
        idempotency_key: str,
        payload_hash: str,
        project_space_id: str | None = None,
    ) -> SpaceInfo:
        if kind not in {"project", "shared"}:
            raise ValueError("Shared space kind must be project or shared")
        if project_space_id is not None and kind != "shared":
            raise ValueError("Only ad-hoc shared spaces can reference a project space")
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            request = connection.execute(
                """
                SELECT payload_hash, space_id FROM space_creation_requests
                WHERE provider = ? AND session_id = ? AND idempotency_key = ?
                """,
                (provider, session_id, idempotency_key),
            ).fetchone()
            if request is not None:
                if request["payload_hash"] != payload_hash:
                    raise MemoryConflictError(
                        "Space creation idempotency key was reused with a different request"
                    )
                existing_space = connection.execute(
                    "SELECT * FROM spaces WHERE id = ?", (request["space_id"],)
                ).fetchone()
                if existing_space is None:
                    raise MemoryStorageError("Created shared space could not be read")
                return self._space_info(connection, existing_space)
            if project_space_id is not None:
                project = connection.execute(
                    """
                    SELECT 1 FROM spaces AS s
                    WHERE s.id = ? AND s.space_type = 'project' AND s.archived_at IS NULL
                      AND (
                        s.owner_session_id = ?
                        OR EXISTS (
                            SELECT 1 FROM space_memberships AS m
                            WHERE m.space_id = s.id AND m.session_id = ?
                        )
                      )
                    """,
                    (project_space_id, session_id, session_id),
                ).fetchone()
                if project is None:
                    raise MemoryNotFoundError("Project space not found")
            space_id = str(uuid4())
            now = self._now()
            connection.execute(
                """
                INSERT INTO spaces(
                    id, kind, provider, owner_session_id, space_type, name,
                    project_space_id, created_at
                ) VALUES (?, 'session', ?, ?, ?, ?, ?, ?)
                """,
                (
                    space_id,
                    provider,
                    session_id,
                    kind,
                    name,
                    project_space_id,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO space_memberships(
                    space_id, session_id, role, added_by_session_id, created_at
                ) VALUES (?, ?, 'owner', ?, ?)
                """,
                (space_id, session_id, session_id, now),
            )
            connection.execute(
                """
                INSERT INTO space_membership_events(
                    space_id, subject_session_id, actor_session_id, event, created_at
                ) VALUES (?, ?, ?, 'created', ?)
                """,
                (space_id, session_id, session_id, now),
            )
            connection.execute(
                """
                INSERT INTO space_creation_requests(
                    provider, session_id, idempotency_key, payload_hash, space_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (provider, session_id, idempotency_key, payload_hash, space_id, now),
            )
            row = connection.execute(
                "SELECT * FROM spaces WHERE id = ?", (space_id,)
            ).fetchone()
            if row is None:
                raise MemoryStorageError("Created shared space could not be read")
            return self._space_info(connection, row)

    def list_spaces(self, provider: str, session_id: str) -> list[SpaceInfo]:
        with self._lock:
            self._ensure_open()
            self._get_session(self._connection, provider, session_id)
            rows = self._connection.execute(
                """
                SELECT s.*
                FROM spaces AS s
                WHERE s.space_type IN ('project', 'shared')
                  AND (
                    (s.archived_at IS NULL AND EXISTS (
                        SELECT 1 FROM space_memberships AS m
                        WHERE m.space_id = s.id AND m.session_id = ?
                    ))
                    OR s.owner_session_id = ?
                  )
                ORDER BY s.name COLLATE NOCASE, s.id
                """,
                (session_id, session_id),
            ).fetchall()
            return [self._space_info(self._connection, row) for row in rows]

    def get_space(
        self, provider: str, session_id: str, space_id: str
    ) -> SpaceInfo:
        with self._lock:
            self._ensure_open()
            self._get_session(self._connection, provider, session_id)
            row = self._connection.execute(
                """
                SELECT s.*
                FROM spaces AS s
                WHERE s.id = ? AND s.space_type IN ('project', 'shared')
                  AND (
                    s.owner_session_id = ?
                    OR (s.archived_at IS NULL AND EXISTS (
                        SELECT 1 FROM space_memberships AS m
                        WHERE m.space_id = s.id AND m.session_id = ?
                    ))
                  )
                """,
                (space_id, session_id, session_id),
            ).fetchone()
            if row is None:
                raise MemoryNotFoundError("Shared space not found")
            return self._space_info(self._connection, row)

    def invite_session(
        self, provider: str, session_id: str, space_id: str, target_session_id: str
    ) -> SpaceInvitationInfo:
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            space = connection.execute(
                """
                SELECT * FROM spaces
                WHERE id = ? AND space_type IN ('project', 'shared')
                  AND owner_session_id = ? AND archived_at IS NULL
                """,
                (space_id, session_id),
            ).fetchone()
            if space is None:
                raise MemoryNotFoundError("Shared space not found")
            target = connection.execute(
                f"SELECT id FROM sessions WHERE id = ? AND {self._LIVE_MACHINE}",
                (target_session_id,),
            ).fetchone()
            if target is None:
                raise MemoryNotFoundError("Invitation target session not found")
            member = connection.execute(
                "SELECT 1 FROM space_memberships WHERE space_id = ? AND session_id = ?",
                (space_id, target_session_id),
            ).fetchone()
            if member is not None:
                raise MemoryConflictError("Session is already a space member")
            invitation_id = self._pending_invitation(
                connection, space_id, target_session_id, session_id, self._now()
            )
            row = connection.execute(
                "SELECT * FROM space_invitations WHERE id = ?", (invitation_id,)
            ).fetchone()
            if row is None:
                raise MemoryStorageError("Created invitation could not be read")
            return self._invitation_info(self._join_invitation_space(connection, row))

    @staticmethod
    def _pending_invitation(
        connection: sqlite3.Connection,
        space_id: str,
        target_session_id: str,
        inviter_session_id: str,
        now: str,
    ) -> str:
        """Return the target's pending invitation to a space, creating it if needed."""
        existing = connection.execute(
            """
            SELECT id FROM space_invitations
            WHERE space_id = ? AND invited_session_id = ? AND status = 'pending'
            """,
            (space_id, target_session_id),
        ).fetchone()
        if existing is not None:
            return str(existing["id"])
        invitation_id = str(uuid4())
        connection.execute(
            """
            INSERT INTO space_invitations(
                id, space_id, invited_session_id, invited_by_session_id,
                status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'pending', ?, ?)
            """,
            (invitation_id, space_id, target_session_id, inviter_session_id, now, now),
        )
        connection.execute(
            """
            INSERT INTO space_membership_events(
                space_id, subject_session_id, actor_session_id, event, created_at
            ) VALUES (?, ?, ?, 'invited', ?)
            """,
            (space_id, target_session_id, inviter_session_id, now),
        )
        return invitation_id

    @staticmethod
    def _join_invitation_space(
        connection: sqlite3.Connection, invitation: sqlite3.Row
    ) -> sqlite3.Row:
        row = connection.execute(
            """
            SELECT i.*, s.name, s.owner_session_id
            FROM space_invitations AS i
            JOIN spaces AS s ON s.id = i.space_id
            WHERE i.id = ?
            """,
            (invitation["id"],),
        ).fetchone()
        if row is None:
            raise MemoryStorageError("Invitation space could not be read")
        return cast(sqlite3.Row, row)

    def list_invitations(
        self, provider: str, session_id: str
    ) -> list[SpaceInvitationInfo]:
        with self._lock:
            self._ensure_open()
            self._get_session(self._connection, provider, session_id)
            rows = self._connection.execute(
                """
                SELECT i.*, s.name, s.owner_session_id
                FROM space_invitations AS i
                JOIN spaces AS s ON s.id = i.space_id
                WHERE i.invited_session_id = ? OR i.invited_by_session_id = ?
                ORDER BY i.created_at DESC, i.id
                """,
                (session_id, session_id),
            ).fetchall()
            return [self._invitation_info(row) for row in rows]

    def accept_invitation(
        self, provider: str, session_id: str, invitation_id: str
    ) -> SpaceInfo:
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            invitation = connection.execute(
                """
                SELECT i.space_id, i.status, s.archived_at
                FROM space_invitations AS i
                JOIN spaces AS s ON s.id = i.space_id
                WHERE i.id = ? AND i.invited_session_id = ?
                """,
                (invitation_id, session_id),
            ).fetchone()
            if invitation is None or invitation["archived_at"] is not None:
                raise MemoryNotFoundError("Pending invitation not found")
            space_id = str(invitation["space_id"])
            if invitation["status"] == "accepted":
                member = connection.execute(
                    """
                    SELECT 1 FROM space_memberships
                    WHERE space_id = ? AND session_id = ?
                    """,
                    (space_id, session_id),
                ).fetchone()
                if member is None:
                    raise MemoryNotFoundError("Pending invitation not found")
                row = connection.execute(
                    "SELECT * FROM spaces WHERE id = ?", (space_id,)
                ).fetchone()
                if row is None:
                    raise MemoryStorageError("Accepted invitation space could not be read")
                return self._space_info(connection, row)
            if invitation["status"] != "pending":
                raise MemoryNotFoundError("Pending invitation not found")
            now = self._now()
            connection.execute(
                """
                INSERT INTO space_memberships(
                    space_id, session_id, role, added_by_session_id, created_at
                ) VALUES (?, ?, 'member', ?, ?)
                """,
                (space_id, session_id, session_id, now),
            )
            connection.execute(
                """
                UPDATE space_invitations
                SET status = 'accepted', updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (now, invitation_id),
            )
            connection.execute(
                """
                INSERT INTO space_membership_events(
                    space_id, subject_session_id, actor_session_id, event, created_at
                ) VALUES (?, ?, ?, 'accepted', ?)
                """,
                (space_id, session_id, session_id, now),
            )
            row = connection.execute(
                "SELECT * FROM spaces WHERE id = ?", (space_id,)
            ).fetchone()
            if row is None:
                raise MemoryStorageError("Accepted invitation space could not be read")
            return self._space_info(connection, row)

    def revoke_membership(
        self,
        provider: str,
        session_id: str,
        space_id: str,
        member_session_id: str,
    ) -> None:
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            space = connection.execute(
                """
                SELECT owner_session_id FROM spaces
                WHERE id = ? AND space_type IN ('project', 'shared')
                  AND owner_session_id = ? AND archived_at IS NULL
                """,
                (space_id, session_id),
            ).fetchone()
            if space is None:
                raise MemoryNotFoundError("Shared space not found")
            if member_session_id == session_id:
                raise MemoryConflictError("The owner cannot revoke their own membership")
            deleted = connection.execute(
                "DELETE FROM space_memberships WHERE space_id = ? AND session_id = ?",
                (space_id, member_session_id),
            )
            if deleted.rowcount != 1:
                raise MemoryNotFoundError("Space membership not found")
            now = self._now()
            connection.execute(
                """
                UPDATE space_invitations SET status = 'revoked', updated_at = ?
                WHERE space_id = ? AND invited_session_id = ? AND status = 'accepted'
                """,
                (now, space_id, member_session_id),
            )
            connection.execute(
                """
                INSERT INTO space_membership_events(
                    space_id, subject_session_id, actor_session_id, event, created_at
                ) VALUES (?, ?, ?, 'revoked', ?)
                """,
                (space_id, member_session_id, session_id, now),
            )
            self._cancel_space_requests(
                connection, space_id, member_session_id, session_id, now
            )

    def leave_space(self, provider: str, session_id: str, space_id: str) -> None:
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            space = connection.execute(
                """
                SELECT owner_session_id FROM spaces
                WHERE id = ? AND space_type IN ('project', 'shared')
                  AND archived_at IS NULL
                """,
                (space_id,),
            ).fetchone()
            if space is None:
                raise MemoryNotFoundError("Shared space not found")
            if space["owner_session_id"] == session_id:
                raise MemoryConflictError("Space owner cannot leave their space")
            deleted = connection.execute(
                "DELETE FROM space_memberships WHERE space_id = ? AND session_id = ?",
                (space_id, session_id),
            )
            if deleted.rowcount != 1:
                raise MemoryNotFoundError("Space membership not found")
            now = self._now()
            connection.execute(
                """
                UPDATE space_invitations SET status = 'left', updated_at = ?
                WHERE space_id = ? AND invited_session_id = ? AND status = 'accepted'
                """,
                (now, space_id, session_id),
            )
            connection.execute(
                """
                INSERT INTO space_membership_events(
                    space_id, subject_session_id, actor_session_id, event, created_at
                ) VALUES (?, ?, ?, 'left', ?)
                """,
                (space_id, session_id, session_id, now),
            )
            self._cancel_space_requests(connection, space_id, session_id, session_id, now)

    def archive_space(self, provider: str, session_id: str, space_id: str) -> str:
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            space = connection.execute(
                """
                SELECT * FROM spaces
                WHERE id = ? AND space_type IN ('project', 'shared')
                  AND owner_session_id = ?
                """,
                (space_id, session_id),
            ).fetchone()
            if space is None:
                raise MemoryNotFoundError("Shared space not found")
            if space["archived_at"] is not None:
                return str(space["archived_at"])
            now = self._now()
            pending_invites = connection.execute(
                """
                SELECT invited_session_id FROM space_invitations
                WHERE space_id = ? AND status = 'pending'
                """,
                (space_id,),
            ).fetchall()
            connection.execute(
                """
                UPDATE space_invitations SET status = 'revoked', updated_at = ?
                WHERE space_id = ? AND status = 'pending'
                """,
                (now, space_id),
            )
            for invitation in pending_invites:
                connection.execute(
                    """
                    INSERT INTO space_membership_events(
                        space_id, subject_session_id, actor_session_id, event, created_at
                    ) VALUES (?, ?, ?, 'revoked', ?)
                    """,
                    (space_id, invitation["invited_session_id"], session_id, now),
                )
            connection.execute(
                "UPDATE spaces SET archived_at = ? WHERE id = ?", (now, space_id)
            )
            self._cancel_space_requests(connection, space_id, None, session_id, now)
            connection.execute(
                """
                INSERT INTO space_membership_events(
                    space_id, subject_session_id, actor_session_id, event, created_at
                ) VALUES (?, ?, ?, 'archived', ?)
                """,
                (space_id, session_id, session_id, now),
            )
            return now

    # Collaboration requests -------------------------------------------------

    # Each row carries its effective status at the time passed for both `?`
    # parameters, so read paths never need to write expiry or lease releases,
    # and whether each party is still a member of the (unarchived) space.
    _REQUESTS_VIEW = """
        SELECT * FROM (
            SELECT r.*, s.name AS space_name, fs.provider AS from_provider,
                   ts.provider AS to_provider,
                   CASE
                       WHEN r.status IN ('pending', 'claimed') AND r.expires_at <= ?
                           THEN 'expired'
                       WHEN r.status = 'claimed' AND r.claim_expires_at <= ?
                           THEN 'pending'
                       ELSE r.status
                   END AS effective_status,
                   (s.archived_at IS NULL AND EXISTS (
                       SELECT 1 FROM space_memberships AS m
                       WHERE m.space_id = r.space_id AND m.session_id = r.to_session_id
                   )) AS to_is_member,
                   (s.archived_at IS NULL AND EXISTS (
                       SELECT 1 FROM space_memberships AS m
                       WHERE m.space_id = r.space_id AND m.session_id = r.from_session_id
                   )) AS from_is_member
            FROM collab_requests AS r
            JOIN spaces AS s ON s.id = r.space_id
            JOIN sessions AS fs ON fs.id = r.from_session_id
            JOIN sessions AS ts ON ts.id = r.to_session_id
        ) AS q
    """

    @staticmethod
    def _timestamp_after(seconds: int) -> str:
        return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat(
            timespec="microseconds"
        )

    @staticmethod
    def _request_event(
        connection: sqlite3.Connection,
        request_id: str,
        actor_session_id: str | None,
        event: str,
        now: str,
    ) -> None:
        connection.execute(
            """
            INSERT INTO collab_request_events(request_id, actor_session_id, event, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (request_id, actor_session_id, event, now),
        )

    def _sweep_requests(self, connection: sqlite3.Connection, now: str) -> None:
        """Expire overdue requests and release lapsed claims before a state change."""
        expired = connection.execute(
            """
            SELECT id FROM collab_requests
            WHERE status IN ('pending', 'claimed') AND expires_at <= ?
            """,
            (now,),
        ).fetchall()
        for row in expired:
            connection.execute(
                """
                UPDATE collab_requests
                SET status = 'expired', claim_expires_at = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, row["id"]),
            )
            self._request_event(connection, str(row["id"]), None, "expired", now)
        released = connection.execute(
            """
            SELECT id FROM collab_requests
            WHERE status = 'claimed' AND claim_expires_at <= ?
            """,
            (now,),
        ).fetchall()
        for row in released:
            connection.execute(
                """
                UPDATE collab_requests
                SET status = 'pending', claim_expires_at = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, row["id"]),
            )
            self._request_event(connection, str(row["id"]), None, "released", now)

    def _cancel_space_requests(
        self,
        connection: sqlite3.Connection,
        space_id: str,
        removed_session_id: str | None,
        actor_session_id: str,
        now: str,
    ) -> None:
        """Cancel open requests in a space, or only those involving one removed session."""
        if removed_session_id is None:
            rows = connection.execute(
                """
                SELECT id FROM collab_requests
                WHERE space_id = ? AND status IN ('pending', 'claimed')
                """,
                (space_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT id FROM collab_requests
                WHERE space_id = ? AND status IN ('pending', 'claimed')
                  AND (from_session_id = ? OR to_session_id = ?)
                """,
                (space_id, removed_session_id, removed_session_id),
            ).fetchall()
        for row in rows:
            connection.execute(
                """
                UPDATE collab_requests
                SET status = 'cancelled', claim_expires_at = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, row["id"]),
            )
            self._request_event(connection, str(row["id"]), actor_session_id, "cancelled", now)

    @staticmethod
    def _is_space_member(
        connection: sqlite3.Connection, space_id: str, session_id: str
    ) -> bool:
        row = connection.execute(
            """
            SELECT 1 FROM spaces AS s
            JOIN space_memberships AS m ON m.space_id = s.id AND m.session_id = ?
            WHERE s.id = ? AND s.archived_at IS NULL
              AND s.space_type IN ('project', 'shared')
            """,
            (session_id, space_id),
        ).fetchone()
        return row is not None

    def _read_request(
        self,
        connection: sqlite3.Connection,
        request_id: str,
        viewer_session_id: str,
        *,
        include_body: bool,
    ) -> CollabRequestInfo:
        now = self._now()
        row = connection.execute(
            self._REQUESTS_VIEW + " WHERE q.id = ?", (now, now, request_id)
        ).fetchone()
        if row is None:
            raise MemoryStorageError("Collaboration request could not be read")
        return self._request_info(row, viewer_session_id, include_body=include_body)

    @staticmethod
    def _request_info(
        row: sqlite3.Row, viewer_session_id: str, *, include_body: bool
    ) -> CollabRequestInfo:
        # A target sees a request's title, body and links only while it is a member of
        # the space; until then they are another session's unconsented words.
        content_available = viewer_session_id == row["from_session_id"] or bool(
            row["to_is_member"]
        )
        with_body = include_body and content_available
        status = str(row["effective_status"])
        return CollabRequestInfo(
            request_id=str(row["id"]),
            space_id=str(row["space_id"]),
            space_name=str(row["space_name"]),
            from_session_id=str(row["from_session_id"]),
            from_provider=str(row["from_provider"]),
            to_session_id=str(row["to_session_id"]),
            to_provider=str(row["to_provider"]),
            kind=str(row["kind"]),
            title=str(row["title"]) if content_available else None,
            body=str(row["body"]) if with_body else None,
            record_ids=tuple(json.loads(row["record_ids_json"])) if with_body else None,
            content_available=content_available,
            wake=str(row["wake"]),
            status=status,
            chain_id=str(row["chain_id"]),
            hop=int(row["hop"]),
            parent_request_id=row["parent_request_id"],
            invitation_id=row["invitation_id"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            expires_at=str(row["expires_at"]),
            seen_at=row["seen_at"],
            claim_expires_at=row["claim_expires_at"] if status == "claimed" else None,
            result_document_id=row["result_document_id"],
            response_note=row["response_note"] if content_available else None,
        )

    def _participant_request(
        self, connection: sqlite3.Connection, request_id: str, session_id: str
    ) -> sqlite3.Row:
        row = connection.execute(
            """
            SELECT * FROM collab_requests
            WHERE id = ? AND (from_session_id = ? OR to_session_id = ?)
            """,
            (request_id, session_id, session_id),
        ).fetchone()
        if row is None:
            raise MemoryNotFoundError("Collaboration request not found")
        return cast(sqlite3.Row, row)

    @staticmethod
    def _open_request_count(
        connection: sqlite3.Connection, where: str, parameters: Sequence[object]
    ) -> int:
        return int(
            connection.execute(
                "SELECT COUNT(*) FROM collab_requests AS r "
                f"WHERE r.status IN ('pending', 'claimed') AND {where}",
                parameters,
            ).fetchone()[0]
        )

    def create_request(
        self,
        *,
        provider: str,
        session_id: str,
        space_id: str,
        target_session_id: str,
        kind: str,
        title: str,
        body: str,
        record_ids: Sequence[str],
        wake: str,
        expires_in_seconds: int,
        invite: bool,
        parent_request_id: str | None,
        idempotency_key: str,
        payload_hash: str,
    ) -> CollabRequestInfo:
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            replay = connection.execute(
                """
                SELECT payload_hash, request_id FROM collab_request_creations
                WHERE provider = ? AND session_id = ? AND idempotency_key = ?
                """,
                (provider, session_id, idempotency_key),
            ).fetchone()
            if replay is not None:
                if replay["payload_hash"] != payload_hash:
                    raise MemoryConflictError(
                        "Request idempotency key was reused with a different request"
                    )
                return self._read_request(
                    connection, str(replay["request_id"]), session_id, include_body=True
                )
            now = self._now()
            self._sweep_requests(connection, now)
            if not self._is_space_member(connection, space_id, session_id):
                raise MemoryNotFoundError("Shared space not found")
            space = connection.execute(
                "SELECT owner_session_id FROM spaces WHERE id = ?", (space_id,)
            ).fetchone()
            target = connection.execute(
                f"SELECT id FROM sessions WHERE id = ? AND {self._LIVE_MACHINE}",
                (target_session_id,),
            ).fetchone()
            if space is None or target is None:
                raise MemoryNotFoundError("Request target session not found")
            unique_record_ids = sorted(set(record_ids))
            if unique_record_ids:
                placeholders = ",".join("?" for _ in unique_record_ids)
                linked = connection.execute(
                    f"""
                    SELECT COUNT(*) FROM documents
                    WHERE space_id = ? AND status = 'active' AND id IN ({placeholders})
                    """,
                    (space_id, *unique_record_ids),
                ).fetchone()[0]
                if linked != len(unique_record_ids):
                    raise MemoryNotFoundError("Linked context record not found in this space")

            invitation_id: str | None = None
            target_is_member = self._is_space_member(connection, space_id, target_session_id)
            if not target_is_member:
                if not invite:
                    raise MemoryAccessError(
                        "Target session is not a member of this space; the space owner "
                        "can send the request with invite=true"
                    )
                if space["owner_session_id"] != session_id:
                    raise MemoryAccessError("Only the space owner can invite with a request")

            chain_id = str(uuid4())
            hop = 0
            if parent_request_id is not None:
                parent = connection.execute(
                    """
                    SELECT chain_id, hop FROM collab_requests
                    WHERE id = ? AND space_id = ?
                      AND (from_session_id = ? OR to_session_id = ?)
                    """,
                    (parent_request_id, space_id, session_id, session_id),
                ).fetchone()
                if parent is None:
                    raise MemoryNotFoundError("Parent collaboration request not found")
                chain_id = str(parent["chain_id"])
                hop = int(parent["hop"]) + 1
                if hop > MAX_REQUEST_HOPS:
                    raise MemoryConflictError(
                        f"Request chain depth limit of {MAX_REQUEST_HOPS} follow-ups reached; "
                        "ask the user before continuing"
                    )

            # Requests from spaces the target has joined and requests that arrive with an
            # invitation have separate caps, so a flood of invitations from strangers can
            # never block requests from the target's own collaborators.
            member_clause = """EXISTS (
                SELECT 1 FROM space_memberships AS m
                WHERE m.space_id = r.space_id AND m.session_id = r.to_session_id
            )"""
            if target_is_member:
                if self._open_request_count(
                    connection, f"r.to_session_id = ? AND {member_clause}", (target_session_id,)
                ) >= MAX_OPEN_REQUESTS_PER_TARGET:
                    raise MemoryConflictError("Target session has too many open requests")
            elif self._open_request_count(
                connection, f"r.to_session_id = ? AND NOT {member_clause}", (target_session_id,)
            ) >= MAX_INVITED_REQUESTS_PER_TARGET:
                raise MemoryConflictError(
                    "Target session has too many open requests from spaces it has not joined"
                )
            if self._open_request_count(
                connection,
                "r.from_session_id = ? AND r.to_session_id = ?",
                (session_id, target_session_id),
            ) >= MAX_OPEN_REQUESTS_PER_PAIR:
                raise MemoryConflictError(
                    "This session already has too many open requests to the target"
                )
            if self._open_request_count(
                connection, "r.from_session_id = ?", (session_id,)
            ) >= MAX_OPEN_REQUESTS_PER_SENDER:
                raise MemoryConflictError("This session has too many open requests")
            duplicate = connection.execute(
                """
                SELECT 1 FROM collab_requests
                WHERE from_session_id = ? AND to_session_id = ? AND space_id = ?
                  AND title = ? AND body = ? AND status IN ('pending', 'claimed')
                """,
                (session_id, target_session_id, space_id, title, body),
            ).fetchone()
            if duplicate is not None:
                raise MemoryConflictError("An identical request is already open")
            if not target_is_member:
                invitation_id = self._pending_invitation(
                    connection, space_id, target_session_id, session_id, now
                )

            request_id = str(uuid4())
            connection.execute(
                """
                INSERT INTO collab_requests(
                    id, space_id, from_session_id, to_session_id, invitation_id, kind,
                    title, body, record_ids_json, wake, status, chain_id, hop,
                    parent_request_id, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    space_id,
                    session_id,
                    target_session_id,
                    invitation_id,
                    kind,
                    title,
                    body,
                    json.dumps(unique_record_ids),
                    wake,
                    chain_id,
                    hop,
                    parent_request_id,
                    now,
                    now,
                    self._timestamp_after(expires_in_seconds),
                ),
            )
            self._request_event(connection, request_id, session_id, "created", now)
            connection.execute(
                """
                INSERT INTO collab_request_creations(
                    provider, session_id, idempotency_key, payload_hash, request_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (provider, session_id, idempotency_key, payload_hash, request_id, now),
            )
            return self._read_request(connection, request_id, session_id, include_body=True)

    def list_requests(
        self,
        provider: str,
        session_id: str,
        box: str,
        statuses: Sequence[str],
        limit: int,
    ) -> list[CollabRequestInfo]:
        if box not in {"inbox", "outbox"}:
            raise ValueError("box must be inbox or outbox")
        column = "to_session_id" if box == "inbox" else "from_session_id"
        with self._lock:
            self._ensure_open()
            self._get_session(self._connection, provider, session_id)
            now = self._now()
            parameters: list[object] = [now, now, session_id]
            status_filter = ""
            if statuses:
                status_filter = (
                    f" AND q.effective_status IN ({','.join('?' for _ in statuses)})"
                )
                parameters.extend(statuses)
            parameters.append(limit)
            rows = self._connection.execute(
                self._REQUESTS_VIEW
                + f" WHERE q.{column} = ?{status_filter} ORDER BY q.created_at DESC, q.id LIMIT ?",
                parameters,
            ).fetchall()
            return [self._request_info(row, session_id, include_body=False) for row in rows]

    def get_request(
        self, provider: str, session_id: str, request_id: str
    ) -> CollabRequestInfo:
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            now = self._now()
            self._sweep_requests(connection, now)
            row = self._participant_request(connection, request_id, session_id)
            if row["from_session_id"] == session_id:
                if row["status"] in _FINAL_REQUEST_STATUSES and row["sender_seen_at"] is None:
                    connection.execute(
                        "UPDATE collab_requests SET sender_seen_at = ? WHERE id = ?",
                        (now, request_id),
                    )
            elif row["seen_at"] is None and self._is_space_member(
                connection, str(row["space_id"]), session_id
            ):
                connection.execute(
                    "UPDATE collab_requests SET seen_at = ? WHERE id = ?", (now, request_id)
                )
                self._request_event(connection, request_id, session_id, "seen", now)
            return self._read_request(connection, request_id, session_id, include_body=True)

    def claim_request(
        self, provider: str, session_id: str, request_id: str, lease_seconds: int
    ) -> CollabRequestInfo:
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            now = self._now()
            self._sweep_requests(connection, now)
            row = self._participant_request(connection, request_id, session_id)
            if row["to_session_id"] != session_id:
                raise MemoryAccessError("Only the request's target session can claim it")
            if row["status"] not in _OPEN_REQUEST_STATUSES:
                raise MemoryConflictError(f"Request is already {row['status']}")
            if not self._is_space_member(connection, str(row["space_id"]), session_id):
                raise MemoryAccessError("Accept the space invitation before claiming the request")
            # A lease never outlives the request, so finished work is not refused as expired
            # merely because the lease ran past the request's own deadline.
            lease_until = min(self._timestamp_after(lease_seconds), str(row["expires_at"]))
            connection.execute(
                """
                UPDATE collab_requests
                SET status = 'claimed', claim_expires_at = ?, updated_at = ?,
                    seen_at = COALESCE(seen_at, ?)
                WHERE id = ?
                """,
                (lease_until, now, now, request_id),
            )
            self._request_event(connection, request_id, session_id, "claimed", now)
            return self._read_request(connection, request_id, session_id, include_body=True)

    def prepare_response(
        self,
        provider: str,
        session_id: str,
        request_id: str,
        outcome: str,
        response_hash: str,
    ) -> CollabRequestInfo | None:
        """Check that a response may be written; return the request if it is a replay."""
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            self._sweep_requests(connection, self._now())
            row = self._responding_request(
                connection, request_id, session_id, outcome, response_hash
            )
            if row is None:
                return self._read_request(connection, request_id, session_id, include_body=True)
            return None

    def _responding_request(
        self,
        connection: sqlite3.Connection,
        request_id: str,
        session_id: str,
        outcome: str,
        response_hash: str,
    ) -> sqlite3.Row | None:
        """Return the open request, or None when this exact response was already recorded.

        A target that has not joined the space may decline, so an unwanted invitation never
        forces it to join a stranger's space first; only a member may complete a request.
        """
        row = self._participant_request(connection, request_id, session_id)
        if row["to_session_id"] != session_id:
            raise MemoryAccessError("Only the request's target session can respond to it")
        if row["status"] in {"completed", "declined"}:
            if row["response_hash"] == response_hash:
                return None
            raise MemoryConflictError(f"Request was already {row['status']}")
        if row["status"] not in _OPEN_REQUEST_STATUSES:
            raise MemoryConflictError(f"Request is already {row['status']}")
        if outcome == "completed" and not self._is_space_member(
            connection, str(row["space_id"]), session_id
        ):
            raise MemoryAccessError("Accept the space invitation before completing the request")
        return row

    def respond_to_request(
        self,
        *,
        provider: str,
        session_id: str,
        request_id: str,
        outcome: str,
        response_hash: str,
        response_note: str | None,
        record: ResponseRecordInput | None,
    ) -> CollabRequestInfo:
        """Complete or decline a request; a completion stores its answer as a context record."""
        if outcome not in {"completed", "declined"}:
            raise ValueError("outcome must be completed or declined")
        if (outcome == "completed") != (record is not None):
            raise ValueError("A completion needs a record and a decline must not have one")
        with self._transaction() as connection:
            session = self._get_session(connection, provider, session_id)
            now = self._now()
            self._sweep_requests(connection, now)
            row = self._responding_request(
                connection, request_id, session_id, outcome, response_hash
            )
            if row is None:
                return self._read_request(connection, request_id, session_id, include_body=True)
            result_document_id: str | None = None
            if record is not None:
                space_id = self._write_space(
                    connection, provider, session, str(row["space_id"])
                )
                connection.execute(
                    "INSERT INTO documents(id, space_id, current_revision, status, created_at, "
                    "updated_at) VALUES (?, ?, 1, 'active', ?, ?)",
                    (record.document_id, space_id, now, now),
                )
                self._insert_revision(
                    connection,
                    document_id=record.document_id,
                    revision=1,
                    title=f"Response: {row['title']}"[:256],
                    content=record.content,
                    record_type=record.record_type,
                    metadata_json=record.metadata_json,
                    source_ref=f"polygentic:request:{request_id}",
                    provider=provider,
                    session_id=session_id,
                    task_id=None,
                    chunks=record.chunks,
                    vectors=record.vectors,
                    embedding_model=record.embedding_model,
                    created_at=now,
                )
                result_document_id = record.document_id
            connection.execute(
                """
                UPDATE collab_requests
                SET status = ?, claim_expires_at = NULL, updated_at = ?,
                    result_document_id = ?, response_note = ?, response_hash = ?
                WHERE id = ?
                """,
                (
                    outcome,
                    now,
                    result_document_id,
                    response_note,
                    response_hash,
                    request_id,
                ),
            )
            self._request_event(connection, request_id, session_id, outcome, now)
            return self._read_request(connection, request_id, session_id, include_body=True)

    def cancel_request(
        self, provider: str, session_id: str, request_id: str
    ) -> CollabRequestInfo:
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            now = self._now()
            self._sweep_requests(connection, now)
            row = self._participant_request(connection, request_id, session_id)
            if row["from_session_id"] != session_id:
                raise MemoryAccessError("Only the request's sender can cancel it")
            if row["status"] in _OPEN_REQUEST_STATUSES:
                connection.execute(
                    """
                    UPDATE collab_requests
                    SET status = 'cancelled', claim_expires_at = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (now, request_id),
                )
                self._request_event(connection, request_id, session_id, "cancelled", now)
            elif row["status"] != "cancelled":
                raise MemoryConflictError(f"Request is already {row['status']}")
            return self._read_request(connection, request_id, session_id, include_body=True)

    _OPEN_FOR_TARGET = (
        " WHERE q.to_session_id = ? AND q.effective_status IN ('pending', 'claimed')"
    )
    _ANSWERED_FOR_SENDER = (
        " WHERE q.from_session_id = ? AND q.from_is_member"
        " AND q.status IN ('completed', 'declined') AND q.sender_seen_at IS NULL"
    )

    def request_digest(self, provider: str, session_id: str, limit: int) -> RequestDigestInfo:
        """Open requests to a session and unread answers to requests it sent.

        Requests waiting behind an invitation the session has not accepted are only
        counted, so a stranger's words never reach its context before it joins.
        """
        with self._lock:
            self._ensure_open()
            self._get_session(self._connection, provider, session_id)
            now = self._now()

            def rows(where: str) -> list[sqlite3.Row]:
                return cast(
                    list[sqlite3.Row],
                    self._connection.execute(
                        self._REQUESTS_VIEW + where + " ORDER BY q.updated_at, q.id LIMIT ?",
                        (now, now, session_id, limit),
                    ).fetchall(),
                )

            def count(where: str) -> int:
                return int(
                    self._connection.execute(
                        "SELECT COUNT(*) FROM (" + self._REQUESTS_VIEW + where + ")",
                        (now, now, session_id),
                    ).fetchone()[0]
                )

            joined = self._OPEN_FOR_TARGET + " AND q.to_is_member"
            invited = self._OPEN_FOR_TARGET + " AND NOT q.to_is_member"
            return RequestDigestInfo(
                open_requests=[
                    self._request_info(row, session_id, include_body=False)
                    for row in rows(joined)
                ],
                open_request_count=count(joined),
                invited_request_count=count(invited),
                answered_requests=[
                    self._request_info(row, session_id, include_body=False)
                    for row in rows(self._ANSWERED_FOR_SENDER)
                ],
                answered_request_count=count(self._ANSWERED_FOR_SENDER),
            )

    def inbox_counts(self, provider: str) -> list[InboxCount]:
        """Per-session request counts for one provider, for prompt hooks."""
        with self._lock:
            self._ensure_open()
            now = self._now()
            sessions = self._connection.execute(
                "SELECT id, label FROM sessions WHERE provider = ? AND machine = ? "
                "ORDER BY last_seen_at DESC, id",
                (provider, ACTING_MACHINE.get()),
            ).fetchall()
            counts: list[InboxCount] = []
            for session in sessions:

                def count(where: str, session_id: str = str(session["id"])) -> int:
                    return int(
                        self._connection.execute(
                            "SELECT COUNT(*) FROM (" + self._REQUESTS_VIEW + where + ")",
                            (now, now, session_id),
                        ).fetchone()[0]
                    )

                entry = InboxCount(
                    session_id=str(session["id"]),
                    label=str(session["label"]),
                    open_requests=count(self._OPEN_FOR_TARGET + " AND q.to_is_member"),
                    invited_requests=count(
                        self._OPEN_FOR_TARGET + " AND NOT q.to_is_member"
                    ),
                    answered_requests=count(self._ANSWERED_FOR_SENDER),
                )
                if entry.open_requests or entry.invited_requests or entry.answered_requests:
                    counts.append(entry)
            return counts

    # Machines -----------------------------------------------------------------------------

    # A condition on a ``sessions`` row: its machine has not been revoked. Revoked machines'
    # sessions can no longer be invited or sent requests, since nothing could answer them.
    _LIVE_MACHINE = (
        "NOT EXISTS (SELECT 1 FROM machines AS lm "
        "WHERE lm.name = sessions.machine AND lm.revoked_at IS NOT NULL)"
    )

    @staticmethod
    def _secret_digest(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    @staticmethod
    def normalize_enrollment_code(code: str) -> str | None:
        """The canonical form of an enrollment code as typed, or None if it cannot be one."""
        if len(code) > 64:
            return None
        cleaned = "".join(code.split()).replace("-", "").upper()
        if len(cleaned) != _ENROLLMENT_CODE_LENGTH or any(
            character not in _ENROLLMENT_ALPHABET for character in cleaned
        ):
            return None
        return cleaned

    def create_enrollment(
        self, machine: str, provider: str, lifetime: timedelta, *, new_machine: bool
    ) -> EnrollmentCode:
        """Issue a one-time code that a machine exchanges for one provider's token.

        ``new_machine`` adds the machine and refuses a name already in use; otherwise the
        machine must exist and not be revoked, and the code rotates that provider's token:
        the old token keeps working until the new code is redeemed. Issuing a code ends any
        earlier unused code for the same machine and provider.
        """
        _validate_machine_name(machine)
        if not _PROVIDER_ID.fullmatch(provider):
            raise ValueError("Provider IDs must be 2-32 lowercase letters, digits, or hyphens")
        if not timedelta(minutes=1) <= lifetime <= timedelta(hours=24):
            raise ValueError("An enrollment code must last between 1 minute and 24 hours")
        code = "".join(
            secrets.choice(_ENROLLMENT_ALPHABET) for _ in range(_ENROLLMENT_CODE_LENGTH)
        )
        with self._transaction() as connection:
            now = self._now()
            row = connection.execute(
                "SELECT revoked_at FROM machines WHERE name = ?", (machine,)
            ).fetchone()
            if new_machine:
                if row is not None:
                    raise MemoryConflictError(f"Machine '{machine}' already exists")
                connection.execute(
                    "INSERT INTO machines(name, created_at) VALUES (?, ?)", (machine, now)
                )
            elif row is None:
                raise MemoryNotFoundError(f"No machine named '{machine}'")
            elif row["revoked_at"] is not None:
                raise MemoryAccessError(
                    f"Machine '{machine}' was revoked; add it again under a new name"
                )
            connection.execute(
                """
                UPDATE machine_enrollments SET expires_at = ?
                WHERE machine = ? AND provider = ? AND used_at IS NULL AND expires_at > ?
                """,
                (now, machine, provider, now),
            )
            expires_at = (datetime.fromisoformat(now) + lifetime).isoformat(
                timespec="microseconds"
            )
            connection.execute(
                """
                INSERT INTO machine_enrollments(
                    code_sha256, machine, provider, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (self._secret_digest(code), machine, provider, now, expires_at),
            )
        return EnrollmentCode(
            code=f"{code[:4]}-{code[4:8]}-{code[8:]}",
            machine=machine,
            provider=provider,
            expires_at=expires_at,
        )

    def redeem_enrollment(self, code: str) -> IssuedMachineToken | None:
        """Exchange an unused, unexpired code for a new token, or None if it is not one.

        The token is returned once and only its digest is kept. Redeeming revokes the
        machine's previous token for that provider.
        """
        normalized = self.normalize_enrollment_code(code)
        if normalized is None:
            return None
        with self._transaction() as connection:
            now = self._now()
            row = connection.execute(
                """
                SELECT e.machine, e.provider, e.expires_at, e.used_at, m.revoked_at
                FROM machine_enrollments AS e JOIN machines AS m ON m.name = e.machine
                WHERE e.code_sha256 = ?
                """,
                (self._secret_digest(normalized),),
            ).fetchone()
            if (
                row is None
                or row["used_at"] is not None
                or row["revoked_at"] is not None
                or row["expires_at"] <= now
            ):
                return None
            machine = str(row["machine"])
            provider = str(row["provider"])
            connection.execute(
                "UPDATE machine_enrollments SET used_at = ? WHERE code_sha256 = ?",
                (now, self._secret_digest(normalized)),
            )
            connection.execute(
                """
                UPDATE machine_credentials SET revoked_at = ?
                WHERE machine = ? AND provider = ? AND revoked_at IS NULL
                """,
                (now, machine, provider),
            )
            token = secrets.token_urlsafe(32)
            connection.execute(
                """
                INSERT INTO machine_credentials(
                    id, machine, provider, token_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (str(uuid4()), machine, provider, self._secret_digest(token), now),
            )
        return IssuedMachineToken(token=token, machine=machine, provider=provider)

    def machine_credential(self, token: str) -> MachineCredential | None:
        """The active credential a token belongs to, or None if it is unknown or revoked."""
        with self._lock:
            self._ensure_open()
            row = self._connection.execute(
                """
                SELECT c.id, c.machine, c.provider, c.last_used_at
                FROM machine_credentials AS c JOIN machines AS m ON m.name = c.machine
                WHERE c.token_sha256 = ? AND c.revoked_at IS NULL AND m.revoked_at IS NULL
                """,
                (self._secret_digest(token),),
            ).fetchone()
        if row is None:
            return None
        return MachineCredential(
            credential_id=str(row["id"]),
            machine=str(row["machine"]),
            provider=str(row["provider"]),
            last_used_at=row["last_used_at"],
        )

    def touch_machine_credential(self, credential_id: str) -> None:
        with self._transaction() as connection:
            connection.execute(
                "UPDATE machine_credentials SET last_used_at = ? WHERE id = ?",
                (self._now(), credential_id),
            )

    def revoke_machine(self, machine: str) -> MachineRevocation:
        """Revoke every credential and unused code of a machine, and cancel its open requests.

        Its sessions stay, with their records, but no credential can act as them again.
        Revoking a machine twice changes nothing the second time.
        """
        if machine == LOCAL_MACHINE:
            raise MemoryAccessError(
                "The hub's own machine uses the credential file; rotate tokens there instead"
            )
        with self._transaction() as connection:
            now = self._now()
            row = connection.execute(
                "SELECT revoked_at FROM machines WHERE name = ?", (machine,)
            ).fetchone()
            if row is None:
                raise MemoryNotFoundError(f"No machine named '{machine}'")
            if row["revoked_at"] is not None:
                return MachineRevocation(machine, 0, 0)
            connection.execute(
                "UPDATE machines SET revoked_at = ? WHERE name = ?", (now, machine)
            )
            revoked = connection.execute(
                """
                UPDATE machine_credentials SET revoked_at = ?
                WHERE machine = ? AND revoked_at IS NULL
                """,
                (now, machine),
            ).rowcount
            connection.execute(
                """
                UPDATE machine_enrollments SET expires_at = ?
                WHERE machine = ? AND used_at IS NULL AND expires_at > ?
                """,
                (now, machine, now),
            )
            self._sweep_requests(connection, now)
            requests = connection.execute(
                """
                SELECT id FROM collab_requests
                WHERE status IN ('pending', 'claimed')
                  AND (
                    from_session_id IN (SELECT id FROM sessions WHERE machine = ?)
                    OR to_session_id IN (SELECT id FROM sessions WHERE machine = ?)
                  )
                """,
                (machine, machine),
            ).fetchall()
            for request in requests:
                connection.execute(
                    """
                    UPDATE collab_requests
                    SET status = 'cancelled', claim_expires_at = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (now, request["id"]),
                )
                self._request_event(connection, str(request["id"]), None, "cancelled", now)
            # Pending invitations to or from its sessions can never be accepted or acted on.
            connection.execute(
                """
                UPDATE space_invitations SET status = 'revoked', updated_at = ?
                WHERE status = 'pending'
                  AND (
                    invited_session_id IN (SELECT id FROM sessions WHERE machine = ?)
                    OR invited_by_session_id IN (SELECT id FROM sessions WHERE machine = ?)
                  )
                """,
                (now, machine, machine),
            )
        return MachineRevocation(machine, revoked, len(requests))

    def list_machines(self) -> list[MachineInfo]:
        """The hub's own machine first, then every added machine by name."""
        with self._lock:
            self._ensure_open()
            now = self._now()
            connection = self._connection

            def session_count(machine: str) -> int:
                return int(
                    connection.execute(
                        "SELECT COUNT(*) FROM sessions WHERE machine = ?", (machine,)
                    ).fetchone()[0]
                )

            machines = [
                MachineInfo(
                    machine=LOCAL_MACHINE,
                    created_at=None,
                    revoked_at=None,
                    providers=(),
                    sessions=session_count(LOCAL_MACHINE),
                    pending_enrollments=0,
                )
            ]
            for row in connection.execute("SELECT * FROM machines ORDER BY name").fetchall():
                name = str(row["name"])
                providers = tuple(
                    MachineProviderInfo(
                        provider=str(credential["provider"]),
                        created_at=str(credential["created_at"]),
                        last_used_at=credential["last_used_at"],
                    )
                    for credential in connection.execute(
                        """
                        SELECT provider, created_at, last_used_at FROM machine_credentials
                        WHERE machine = ? AND revoked_at IS NULL ORDER BY provider
                        """,
                        (name,),
                    ).fetchall()
                )
                pending = int(
                    connection.execute(
                        """
                        SELECT COUNT(*) FROM machine_enrollments
                        WHERE machine = ? AND used_at IS NULL AND expires_at > ?
                        """,
                        (name, now),
                    ).fetchone()[0]
                )
                machines.append(
                    MachineInfo(
                        machine=name,
                        created_at=str(row["created_at"]),
                        revoked_at=row["revoked_at"],
                        providers=providers,
                        sessions=session_count(name),
                        pending_enrollments=pending,
                    )
                )
            return machines

    def _write_space(
        self,
        connection: sqlite3.Connection,
        provider: str,
        session: sqlite3.Row,
        requested_space_id: str | None,
    ) -> str:
        space_id = requested_space_id or str(session["session_space_id"])
        row = connection.execute(
            "SELECT * FROM spaces WHERE id = ?",
            (space_id,),
        ).fetchone()
        if row is None or row["archived_at"] is not None:
            raise MemoryAccessError("Write access to the requested space is not allowed")
        if row["space_type"] == "provider":
            # A provider space is shared by that provider's sessions on every machine, and
            # its records reach the hub's agents. Only the hub's own sessions write to it;
            # other machines write to their session spaces or to shared spaces.
            if row["provider"] != provider or session["machine"] != LOCAL_MACHINE:
                raise MemoryAccessError("Write access to the requested space is not allowed")
            return space_id
        if row["space_type"] == "session":
            if row["owner_session_id"] != session["id"]:
                raise MemoryAccessError("Write access to the requested space is not allowed")
            return space_id
        member = connection.execute(
            "SELECT 1 FROM space_memberships WHERE space_id = ? AND session_id = ?",
            (space_id, session["id"]),
        ).fetchone()
        if member is None:
            raise MemoryAccessError("Write access to the requested space is not allowed")
        return space_id

    def _idempotent_receipt(
        self,
        connection: sqlite3.Connection,
        provider: str,
        session_id: str,
        idempotency_key: str,
        operation: str,
        payload_hash: str,
    ) -> WriteReceipt | None:
        row = connection.execute(
            """
            SELECT operation, payload_hash, document_id, document_revision, head_revision, space_id
            FROM write_requests
            WHERE provider = ? AND session_id = ? AND idempotency_key = ?
            """,
            (provider, session_id, idempotency_key),
        ).fetchone()
        supersession_request = connection.execute(
            """
            SELECT 1 FROM supersession_requests
            WHERE provider = ? AND session_id = ? AND idempotency_key = ?
            """,
            (provider, session_id, idempotency_key),
        ).fetchone()
        if supersession_request is not None:
            raise MemoryConflictError("Write idempotency key was reused for another operation")
        if row is None:
            return None
        if row["operation"] != operation or row["payload_hash"] != payload_hash:
            raise MemoryConflictError("Write idempotency key was reused with a different request")
        return WriteReceipt(
            document_id=row["document_id"],
            revision=row["document_revision"],
            head_revision=row["head_revision"],
            space_id=row["space_id"],
        )

    def prepare_put(
        self,
        provider: str,
        session_id: str,
        requested_space_id: str | None,
        document_id: str | None,
        expected_revision: int | None,
        idempotency_key: str,
        payload_hash: str,
    ) -> tuple[str | None, WriteReceipt | None]:
        with self._lock:
            self._ensure_open()
            session = self._get_session(self._connection, provider, session_id)
            receipt = self._idempotent_receipt(
                self._connection,
                provider,
                session_id,
                idempotency_key,
                "put_context",
                payload_hash,
            )
            if receipt is not None:
                return None, receipt

            if document_id is None:
                if expected_revision is not None:
                    raise MemoryConflictError("A new record cannot specify an expected revision")
                return self._write_space(
                    self._connection, provider, session, requested_space_id
                ), None

            document = self._connection.execute(
                "SELECT space_id, current_revision, status FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if document is None or document["status"] != "active":
                raise MemoryNotFoundError("Context record not found")
            resolved_space = self._write_space(
                self._connection, provider, session, str(document["space_id"])
            )
            if requested_space_id is not None and requested_space_id != resolved_space:
                raise MemoryConflictError("A context record cannot move between spaces")
            if expected_revision is None or expected_revision != document["current_revision"]:
                raise MemoryConflictError("Context record revision is stale")
            return resolved_space, None

    def put_context(
        self,
        *,
        provider: str,
        session_id: str,
        space_id: str,
        document_id: str,
        is_new: bool,
        expected_revision: int | None,
        idempotency_key: str,
        payload_hash: str,
        title: str,
        content: str,
        record_type: str,
        metadata_json: str,
        source_ref: str | None,
        chunks: Sequence[ChunkInput],
        vectors: Sequence[Sequence[float]],
        embedding_model: str,
    ) -> WriteReceipt:
        with self._transaction() as connection:
            session = self._get_session(connection, provider, session_id)
            receipt = self._idempotent_receipt(
                connection, provider, session_id, idempotency_key, "put_context", payload_hash
            )
            if receipt is not None:
                return receipt
            self._write_space(connection, provider, session, space_id)
            if is_new:
                if expected_revision is not None:
                    raise MemoryConflictError("A new record cannot specify an expected revision")
                revision = 1
                now = self._now()
                connection.execute(
                    "INSERT INTO documents(id, space_id, current_revision, status, created_at, "
                    "updated_at) VALUES (?, ?, 1, 'active', ?, ?)",
                    (document_id, space_id, now, now),
                )
            else:
                existing = connection.execute(
                    "SELECT space_id, current_revision, status FROM documents WHERE id = ?",
                    (document_id,),
                ).fetchone()
                if existing is None or existing["status"] != "active":
                    raise MemoryNotFoundError("Context record not found")
                if existing["space_id"] != space_id:
                    raise MemoryConflictError("A context record cannot move between spaces")
                if (
                    expected_revision is None
                    or existing["current_revision"] != expected_revision
                ):
                    raise MemoryConflictError("Context record revision is stale")
                revision = int(existing["current_revision"]) + 1
                now = self._now()
                connection.execute(
                    "UPDATE documents SET current_revision = ?, updated_at = ? WHERE id = ?",
                    (revision, now, document_id),
                )
            self._insert_revision(
                connection,
                document_id=document_id,
                revision=revision,
                title=title,
                content=content,
                record_type=record_type,
                metadata_json=metadata_json,
                source_ref=source_ref,
                provider=provider,
                session_id=session_id,
                task_id=None,
                chunks=chunks,
                vectors=vectors,
                embedding_model=embedding_model,
                created_at=now,
            )
            connection.execute(
                """
                INSERT INTO write_requests(
                    provider, session_id, idempotency_key, operation, payload_hash,
                    document_id, space_id, document_revision, created_at
                ) VALUES (?, ?, ?, 'put_context', ?, ?, ?, ?, ?)
                """,
                (
                    provider,
                    session_id,
                    idempotency_key,
                    payload_hash,
                    document_id,
                    space_id,
                    revision,
                    now,
                ),
            )
            return WriteReceipt(document_id, revision, space_id=space_id)

    def prepare_checkpoint(
        self,
        provider: str,
        session_id: str,
        task_id: str,
        expected_head_revision: int,
        idempotency_key: str,
        payload_hash: str,
    ) -> tuple[str | None, WriteReceipt | None]:
        with self._lock:
            self._ensure_open()
            session = self._get_session(self._connection, provider, session_id)
            receipt = self._idempotent_receipt(
                self._connection,
                provider,
                session_id,
                idempotency_key,
                "put_checkpoint",
                payload_hash,
            )
            if receipt is not None:
                return None, receipt
            row = self._connection.execute(
                "SELECT head_revision FROM checkpoint_heads WHERE session_id = ? AND task_id = ?",
                (session_id, task_id),
            ).fetchone()
            actual_revision = int(row["head_revision"]) if row is not None else 0
            if actual_revision != expected_head_revision:
                raise MemoryConflictError("Checkpoint head revision is stale")
            return str(session["session_space_id"]), None

    def put_checkpoint(
        self,
        *,
        provider: str,
        session_id: str,
        task_id: str,
        expected_head_revision: int,
        document_id: str,
        idempotency_key: str,
        payload_hash: str,
        title: str,
        content: str,
        metadata_json: str,
        chunks: Sequence[ChunkInput],
        vectors: Sequence[Sequence[float]],
        embedding_model: str,
    ) -> WriteReceipt:
        with self._transaction() as connection:
            session = self._get_session(connection, provider, session_id)
            receipt = self._idempotent_receipt(
                connection, provider, session_id, idempotency_key, "put_checkpoint", payload_hash
            )
            if receipt is not None:
                return receipt
            current = connection.execute(
                "SELECT head_revision FROM checkpoint_heads WHERE session_id = ? AND task_id = ?",
                (session_id, task_id),
            ).fetchone()
            actual_revision = int(current["head_revision"]) if current is not None else 0
            if actual_revision != expected_head_revision:
                raise MemoryConflictError("Checkpoint head revision is stale")

            now = self._now()
            connection.execute(
                "INSERT INTO documents(id, space_id, current_revision, status, created_at, "
                "updated_at) VALUES (?, ?, 1, 'active', ?, ?)",
                (document_id, session["session_space_id"], now, now),
            )
            self._insert_revision(
                connection,
                document_id=document_id,
                revision=1,
                title=title,
                content=content,
                record_type="checkpoint",
                metadata_json=metadata_json,
                source_ref=None,
                provider=provider,
                session_id=session_id,
                task_id=task_id,
                chunks=chunks,
                vectors=vectors,
                embedding_model=embedding_model,
                created_at=now,
            )
            head_revision = actual_revision + 1
            connection.execute(
                """
                INSERT INTO checkpoint_heads(
                    session_id, task_id, head_revision, document_id, document_revision, updated_at
                ) VALUES (?, ?, ?, ?, 1, ?)
                ON CONFLICT(session_id, task_id) DO UPDATE SET
                    head_revision = excluded.head_revision,
                    document_id = excluded.document_id,
                    document_revision = excluded.document_revision,
                    updated_at = excluded.updated_at
                """,
                (session_id, task_id, head_revision, document_id, now),
            )
            connection.execute(
                """
                INSERT INTO write_requests(
                    provider, session_id, idempotency_key, operation, payload_hash,
                    document_id, space_id, document_revision, head_revision, created_at
                ) VALUES (?, ?, ?, 'put_checkpoint', ?, ?, ?, 1, ?, ?)
                """,
                (
                    provider,
                    session_id,
                    idempotency_key,
                    payload_hash,
                    document_id,
                    session["session_space_id"],
                    head_revision,
                    now,
                ),
            )
            return WriteReceipt(
                document_id,
                1,
                head_revision,
                str(session["session_space_id"]),
            )

    def supersede_context(
        self,
        *,
        provider: str,
        session_id: str,
        newer_document_id: str,
        older_document_ids: Sequence[str],
        expected_revisions: dict[str, int],
        idempotency_key: str,
        payload_hash: str,
    ) -> SupersessionReceipt:
        if not older_document_ids or len(older_document_ids) > _MAX_TOP_K:
            raise ValueError(f"older_document_ids must contain 1-{_MAX_TOP_K} documents")
        if len(set(older_document_ids)) != len(older_document_ids):
            raise ValueError("older_document_ids must be unique")
        if set(expected_revisions) != set(older_document_ids):
            raise ValueError("An expected revision is required for every superseded document")
        if newer_document_id in older_document_ids:
            raise ValueError("A document cannot supersede itself")

        with self._transaction() as connection:
            session = self._get_session(connection, provider, session_id)
            existing = connection.execute(
                """
                SELECT payload_hash, result_json FROM supersession_requests
                WHERE provider = ? AND session_id = ? AND idempotency_key = ?
                """,
                (provider, session_id, idempotency_key),
            ).fetchone()
            write_request = connection.execute(
                """
                SELECT 1 FROM write_requests
                WHERE provider = ? AND session_id = ? AND idempotency_key = ?
                """,
                (provider, session_id, idempotency_key),
            ).fetchone()
            if write_request is not None:
                raise MemoryConflictError("Write idempotency key was reused for another operation")
            if existing is not None:
                if existing["payload_hash"] != payload_hash:
                    raise MemoryConflictError(
                        "Supersession idempotency key was reused with a different request"
                    )
                try:
                    result = json.loads(existing["result_json"])
                    return SupersessionReceipt(
                        newer_document_id=result["newer_document_id"],
                        superseded_document_ids=tuple(result["superseded_document_ids"]),
                    )
                except (KeyError, TypeError, json.JSONDecodeError) as exc:
                    raise MemoryStorageError("Stored supersession result is invalid") from exc

            newer = connection.execute(
                """
                SELECT d.space_id, d.status, r.record_type
                FROM documents AS d
                JOIN document_revisions AS r
                  ON r.document_id = d.id AND r.revision = d.current_revision
                WHERE d.id = ?
                """,
                (newer_document_id,),
            ).fetchone()
            if newer is None or newer["status"] == "deleted":
                raise MemoryNotFoundError("Replacement context record not found")
            if newer["record_type"] == "checkpoint":
                raise MemoryConflictError("Task checkpoints cannot participate in supersession")
            space_id = self._write_space(
                connection, provider, session, str(newer["space_id"])
            )

            older_rows: list[sqlite3.Row] = []
            for older_document_id in older_document_ids:
                older = connection.execute(
                    """
                    SELECT d.space_id, d.current_revision, d.status, r.record_type
                    FROM documents AS d
                    JOIN document_revisions AS r
                      ON r.document_id = d.id AND r.revision = d.current_revision
                    WHERE d.id = ?
                    """,
                    (older_document_id,),
                ).fetchone()
                if older is None or older["status"] == "deleted":
                    raise MemoryNotFoundError("Superseded context record not found")
                if older["record_type"] == "checkpoint":
                    raise MemoryConflictError("Task checkpoints cannot participate in supersession")
                older_space = self._write_space(
                    connection, provider, session, str(older["space_id"])
                )
                if older_space != space_id:
                    raise MemoryConflictError("Supersession records must be in the same space")
                if expected_revisions[older_document_id] != older["current_revision"]:
                    raise MemoryConflictError("Superseded record revision is stale")
                edge_exists = connection.execute(
                    """
                    SELECT 1 FROM supersession_edges
                    WHERE newer_document_id = ? AND older_document_id = ?
                    """,
                    (newer_document_id, older_document_id),
                ).fetchone()
                if edge_exists is not None:
                    raise MemoryConflictError("Supersession edge already exists")
                cycle = connection.execute(
                    """
                    WITH RECURSIVE reachable(document_id) AS (
                        SELECT ?
                        UNION
                        SELECT edge.older_document_id
                        FROM supersession_edges AS edge
                        JOIN reachable ON edge.newer_document_id = reachable.document_id
                    )
                    SELECT 1 FROM reachable WHERE document_id = ? LIMIT 1
                    """,
                    (older_document_id, newer_document_id),
                ).fetchone()
                if cycle is not None:
                    raise MemoryConflictError("Supersession would create a cycle")
                older_rows.append(older)

            now = self._now()
            for older_document_id, older in zip(older_document_ids, older_rows, strict=True):
                connection.execute(
                    """
                    INSERT INTO supersession_edges(
                        newer_document_id, older_document_id, created_by_provider,
                        created_by_session_id, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (newer_document_id, older_document_id, provider, session_id, now),
                )
                if older["status"] == "active":
                    connection.execute(
                        "UPDATE documents SET status = 'superseded', updated_at = ? WHERE id = ?",
                        (now, older_document_id),
                    )
                    connection.execute(
                        """
                        INSERT INTO document_status_events(
                            document_id, content_revision, prior_status, new_status,
                            actor_provider, actor_session_id, created_at
                        ) VALUES (?, ?, 'active', 'superseded', ?, ?, ?)
                        """,
                        (
                            older_document_id,
                            older["current_revision"],
                            provider,
                            session_id,
                            now,
                        ),
                    )

            receipt = SupersessionReceipt(
                newer_document_id=newer_document_id,
                superseded_document_ids=tuple(older_document_ids),
            )
            result_json = json.dumps(
                {
                    "newer_document_id": receipt.newer_document_id,
                    "superseded_document_ids": receipt.superseded_document_ids,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
            connection.execute(
                """
                INSERT INTO supersession_requests(
                    provider, session_id, idempotency_key, payload_hash, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (provider, session_id, idempotency_key, payload_hash, result_json, now),
            )
            return receipt

    def _insert_revision(
        self,
        connection: sqlite3.Connection,
        *,
        document_id: str,
        revision: int,
        title: str,
        content: str,
        record_type: str,
        metadata_json: str,
        source_ref: str | None,
        provider: str,
        session_id: str,
        task_id: str | None,
        chunks: Sequence[ChunkInput],
        vectors: Sequence[Sequence[float]],
        embedding_model: str,
        created_at: str,
    ) -> None:
        if len(chunks) != len(vectors) or not chunks:
            raise MemoryStorageError("Every stored chunk must have exactly one embedding")
        if not embedding_model.strip():
            raise MemoryStorageError("Embedding model name cannot be empty")
        connection.execute(
            """
            INSERT INTO document_revisions(
                document_id, revision, title, content, record_type, metadata_json,
                source_ref, author_provider, author_session_id, task_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                revision,
                title,
                content,
                record_type,
                metadata_json,
                source_ref,
                provider,
                session_id,
                task_id,
                created_at,
            ),
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            cursor = connection.execute(
                """
                INSERT INTO chunks(
                    document_id, revision, chunk_index, char_start, char_end,
                    chunk_text, content_hash, model_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    revision,
                    index,
                    chunk.char_start,
                    chunk.char_end,
                    chunk.text,
                    chunk.content_hash,
                    embedding_model,
                ),
            )
            if cursor.lastrowid is None:
                raise MemoryStorageError("SQLite did not assign a chunk identifier")
            chunk_id = cursor.lastrowid
            connection.execute(
                "INSERT INTO chunk_fts(rowid, title, chunk_text) VALUES (?, ?, ?)",
                (chunk_id, title, chunk.text),
            )
            connection.execute(
                "INSERT INTO chunk_vectors(rowid, embedding) VALUES (?, ?)",
                (chunk_id, sqlite_vec.serialize_float32(vector)),
            )

    def get_record(
        self,
        provider: str,
        session_id: str,
        document_id: str,
        include_superseded: bool = False,
    ) -> RecordSnapshot:
        with self._lock:
            self._ensure_open()
            self._get_session(self._connection, provider, session_id)
            status_filter = (
                "d.status IN ('active', 'superseded')"
                if include_superseded
                else "d.status = 'active'"
            )
            row = self._connection.execute(
                f"""
                SELECT d.id, d.space_id, r.revision, r.title, r.content, r.record_type,
                       r.metadata_json, r.source_ref, r.author_provider, r.author_session_id,
                       r.created_at, r.task_id, d.status
                FROM documents AS d
                JOIN document_revisions AS r
                  ON r.document_id = d.id AND r.revision = d.current_revision
                JOIN spaces AS s ON s.id = d.space_id
                WHERE d.id = ? AND {status_filter}
                  AND s.archived_at IS NULL
                  AND (
                    s.space_type IN ('provider', 'session')
                    OR EXISTS (
                        SELECT 1 FROM space_memberships AS m
                        WHERE m.space_id = s.id AND m.session_id = ?
                    )
                  )
                """,
                (document_id, session_id),
            ).fetchone()
            if row is None:
                raise MemoryNotFoundError("Context record not found")
            snapshot = self._record_snapshot(row)
            supersedes, superseded_by = self._supersession_references(
                self._connection, document_id
            )
            return replace(
                snapshot,
                supersedes=supersedes,
                superseded_by=superseded_by,
            )

    def get_checkpoint(
        self, provider: str, session_id: str, task_id: str
    ) -> CheckpointSnapshot | None:
        with self._lock:
            self._ensure_open()
            self._get_session(self._connection, provider, session_id)
            row = self._connection.execute(
                """
                SELECT h.head_revision, d.status, d.space_id, d.id, r.revision, r.title, r.content,
                       r.record_type, r.metadata_json, r.source_ref, r.author_provider,
                       r.author_session_id, r.created_at, r.task_id
                FROM checkpoint_heads AS h
                JOIN documents AS d ON d.id = h.document_id AND d.status = 'active'
                JOIN document_revisions AS r
                  ON r.document_id = h.document_id AND r.revision = h.document_revision
                JOIN spaces AS s ON s.id = d.space_id
                WHERE h.session_id = ? AND h.task_id = ? AND s.space_type = 'session'
                """,
                (session_id, task_id),
            ).fetchone()
            if row is None:
                return None
            return CheckpointSnapshot(
                head_revision=int(row["head_revision"]),
                record=self._record_snapshot(row),
            )

    @staticmethod
    def _record_snapshot(row: sqlite3.Row) -> RecordSnapshot:
        return RecordSnapshot(
            document_id=row["id"],
            space_id=row["space_id"],
            revision=row["revision"],
            title=row["title"],
            content=row["content"],
            record_type=row["record_type"],
            metadata_json=row["metadata_json"],
            source_ref=row["source_ref"],
            author_provider=row["author_provider"],
            author_session_id=row["author_session_id"],
            created_at=row["created_at"],
            task_id=row["task_id"],
            status=row["status"],
        )

    @staticmethod
    def _supersession_references(
        connection: sqlite3.Connection, document_id: str
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        supersedes = connection.execute(
            "SELECT older_document_id FROM supersession_edges "
            "WHERE newer_document_id = ? ORDER BY older_document_id",
            (document_id,),
        ).fetchall()
        superseded_by = connection.execute(
            "SELECT newer_document_id FROM supersession_edges "
            "WHERE older_document_id = ? ORDER BY newer_document_id",
            (document_id,),
        ).fetchall()
        return (
            tuple(str(row["older_document_id"]) for row in supersedes),
            tuple(str(row["newer_document_id"]) for row in superseded_by),
        )

    def search_keyword(
        self,
        provider: str,
        session_id: str,
        match_query: str,
        limit: int,
        space_ids: Sequence[str] | None,
        record_types: Sequence[str] | None,
        include_superseded: bool = False,
    ) -> list[SearchCandidate]:
        if not match_query:
            return []
        with self._lock:
            self._ensure_open()
            self._get_session(self._connection, provider, session_id)
            where, filters = self._search_filters(space_ids, record_types)
            status_filter = (
                "d.status IN ('active', 'superseded')"
                if include_superseded
                else "d.status = 'active'"
            )
            sql = f"""
                SELECT c.id AS chunk_id, d.id AS document_id, d.space_id, r.revision,
                       r.title, r.record_type, r.metadata_json, r.source_ref,
                       r.author_provider, r.author_session_id, r.created_at,
                       c.chunk_text, c.char_start, c.char_end,
                       d.status,
                       (SELECT group_concat(edge.older_document_id, ',')
                        FROM supersession_edges AS edge
                        WHERE edge.newer_document_id = d.id) AS supersedes,
                       (SELECT group_concat(edge.newer_document_id, ',')
                        FROM supersession_edges AS edge
                        WHERE edge.older_document_id = d.id) AS superseded_by,
                       bm25(chunk_fts) AS metric
                FROM chunk_fts
                JOIN chunks AS c ON c.id = chunk_fts.rowid
                JOIN documents AS d ON d.id = c.document_id
                JOIN document_revisions AS r
                  ON r.document_id = c.document_id AND r.revision = c.revision
                JOIN spaces AS s ON s.id = d.space_id
                WHERE chunk_fts MATCH ? AND d.current_revision = c.revision
                  AND {status_filter} AND s.archived_at IS NULL
                  AND (
                    s.space_type IN ('provider', 'session')
                    OR EXISTS (
                        SELECT 1 FROM space_memberships AS m
                        WHERE m.space_id = s.id AND m.session_id = ?
                    )
                  )
                  AND {where}
                ORDER BY metric ASC, c.id ASC
                LIMIT ?
            """
            rows = self._connection.execute(
                sql, (match_query, session_id, *filters, limit * 20)
            ).fetchall()
            return self._deduplicate_candidates(rows, limit)

    def search_semantic(
        self,
        provider: str,
        session_id: str,
        query_vector: Sequence[float],
        limit: int,
        space_ids: Sequence[str] | None,
        record_types: Sequence[str] | None,
        include_superseded: bool = False,
    ) -> list[SearchCandidate]:
        if len(query_vector) != EMBEDDING_DIMENSIONS:
            raise MemoryStorageError("Query embedding has an incompatible dimension")
        with self._lock:
            self._ensure_open()
            self._get_session(self._connection, provider, session_id)
            where, filters = self._search_filters(space_ids, record_types)
            vector = sqlite_vec.serialize_float32(query_vector)
            status_filter = (
                "d.status IN ('active', 'superseded')"
                if include_superseded
                else "d.status = 'active'"
            )
            sql = f"""
                WITH distances AS (
                    SELECT c.id AS chunk_id, d.id AS document_id, d.space_id, r.revision,
                           r.title, r.record_type, r.metadata_json, r.source_ref,
                           r.author_provider, r.author_session_id, r.created_at,
                           c.chunk_text, c.char_start, c.char_end,
                           d.status,
                           (SELECT group_concat(edge.older_document_id, ',')
                            FROM supersession_edges AS edge
                            WHERE edge.newer_document_id = d.id) AS supersedes,
                           (SELECT group_concat(edge.newer_document_id, ',')
                            FROM supersession_edges AS edge
                            WHERE edge.older_document_id = d.id) AS superseded_by,
                           vec_distance_cosine(v.embedding, ?) AS metric
                    FROM chunk_vectors AS v
                    JOIN chunks AS c ON c.id = v.rowid
                    JOIN documents AS d ON d.id = c.document_id
                    JOIN document_revisions AS r
                      ON r.document_id = c.document_id AND r.revision = c.revision
                    JOIN spaces AS s ON s.id = d.space_id
                    WHERE d.current_revision = c.revision AND {status_filter}
                      AND s.archived_at IS NULL
                      AND (
                        s.space_type IN ('provider', 'session')
                        OR EXISTS (
                            SELECT 1 FROM space_memberships AS m
                            WHERE m.space_id = s.id AND m.session_id = ?
                        )
                      )
                      AND {where}
                ),
                ranked AS (
                    SELECT *, ROW_NUMBER() OVER (
                        PARTITION BY document_id ORDER BY metric ASC, chunk_id ASC
                    ) AS document_rank
                    FROM distances
                )
                SELECT * FROM ranked
                WHERE document_rank = 1
                ORDER BY metric ASC, document_id ASC
                LIMIT ?
            """
            rows = self._connection.execute(
                sql, (vector, session_id, *filters, limit)
            ).fetchall()
            return [self._search_candidate(row) for row in rows]

    @staticmethod
    def _search_filters(
        space_ids: Sequence[str] | None,
        record_types: Sequence[str] | None,
    ) -> tuple[str, tuple[object, ...]]:
        clauses: list[str] = []
        values: list[object] = []
        if space_ids is not None:
            if not space_ids:
                return "0", ()
            placeholders = ",".join("?" for _ in space_ids)
            clauses.append(f"d.space_id IN ({placeholders})")
            values.extend(space_ids)
        if record_types is None:
            clauses.append("r.record_type NOT IN ('checkpoint', 'handoff')")
        else:
            if not record_types:
                return "0", ()
            placeholders = ",".join("?" for _ in record_types)
            clauses.append(f"r.record_type IN ({placeholders})")
            values.extend(record_types)
        return " AND ".join(clauses) if clauses else "1", tuple(values)

    @classmethod
    def _deduplicate_candidates(
        cls, rows: Sequence[sqlite3.Row], limit: int
    ) -> list[SearchCandidate]:
        candidates: dict[str, SearchCandidate] = {}
        for row in rows:
            document_id = str(row["document_id"])
            if document_id not in candidates:
                candidates[document_id] = cls._search_candidate(row)
                if len(candidates) >= limit:
                    break
        return list(candidates.values())

    @staticmethod
    def _search_candidate(row: sqlite3.Row) -> SearchCandidate:
        return SearchCandidate(
            document_id=row["document_id"],
            space_id=row["space_id"],
            revision=row["revision"],
            title=row["title"],
            record_type=row["record_type"],
            metadata_json=row["metadata_json"],
            source_ref=row["source_ref"],
            author_provider=row["author_provider"],
            author_session_id=row["author_session_id"],
            created_at=row["created_at"],
            chunk_text=row["chunk_text"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            metric=float(row["metric"]),
            status=row["status"],
            supersedes=tuple(sorted((row["supersedes"] or "").split(",")))
            if row["supersedes"]
            else (),
            superseded_by=tuple(sorted((row["superseded_by"] or "").split(",")))
            if row["superseded_by"]
            else (),
        )

    # ---- Operator view -------------------------------------------------------------
    # Read paths for the control center. The operator is a separate principal that sees
    # every session and space, so none of these take a provider; the UI routes that call
    # them check the operator's own credential instead. Nothing here changes request state.

    _ACTIVITY_SELECT = """
        SELECT a.id, a.created_at, a.actor_kind, a.actor_session_id, a.verb, a.space_id,
               a.subject_session_id, a.request_id, a.document_id,
               actor.provider AS actor_provider, actor.label AS actor_label,
               subject.provider AS subject_provider, subject.label AS subject_label,
               sp.name AS space_name, sp.space_type AS space_type,
               q.kind AS request_kind, q.title AS request_title,
               q.from_session_id AS request_from, q.to_session_id AS request_to,
               q.expires_at AS request_expires_at,
               rev.title AS record_title, rev.record_type AS record_type,
               json_extract(a.detail_json, '$.revision') AS record_revision
        FROM activity AS a
        LEFT JOIN sessions AS actor ON actor.id = a.actor_session_id
        LEFT JOIN sessions AS subject ON subject.id = a.subject_session_id
        LEFT JOIN spaces AS sp ON sp.id = a.space_id
        LEFT JOIN collab_requests AS q ON q.id = a.request_id
        LEFT JOIN document_revisions AS rev
            ON rev.document_id = a.document_id
            AND rev.revision = json_extract(a.detail_json, '$.revision')
    """
    _READ_VERBS = frozenset({"context_read", "context_searched", "context_assembled"})
    READ_COALESCE_SECONDS = 10

    @staticmethod
    def _activity_row(row: sqlite3.Row) -> dict[str, object]:
        def session(prefix: str, session_id: object) -> dict[str, object] | None:
            if session_id is None:
                return None
            return {
                "id": session_id,
                "provider": row[f"{prefix}_provider"],
                "label": row[f"{prefix}_label"],
            }

        request = None
        if row["request_id"] is not None:
            request = {
                "id": row["request_id"],
                "kind": row["request_kind"],
                "title": row["request_title"],
                "from": row["request_from"],
                "to": row["request_to"],
                "expires_at": row["request_expires_at"],
            }
        record = None
        if row["document_id"] is not None:
            record = {
                "id": row["document_id"],
                "title": row["record_title"],
                "record_type": row["record_type"],
                "revision": row["record_revision"],
            }
        space = None
        if row["space_id"] is not None:
            space = {"id": row["space_id"], "name": row["space_name"], "type": row["space_type"]}
        return {
            "id": int(row["id"]),
            "at": row["created_at"],
            "actor_kind": row["actor_kind"],
            "actor": session("actor", row["actor_session_id"]),
            "verb": row["verb"],
            "space": space,
            "subject": session("subject", row["subject_session_id"]),
            "request": request,
            "record": record,
        }

    def latest_activity_id(self) -> int:
        with self._lock:
            self._ensure_open()
            row = self._connection.execute("SELECT COALESCE(MAX(id), 0) FROM activity").fetchone()
        return int(row[0])

    def activity_after(self, after_id: int, limit: int) -> list[dict[str, object]]:
        """Activity rows newer than after_id, oldest first."""
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute(
                self._ACTIVITY_SELECT + " WHERE a.id > ? ORDER BY a.id LIMIT ?",
                (after_id, limit),
            ).fetchall()
        return [self._activity_row(row) for row in rows]

    def activity_before(self, before_id: int, limit: int) -> list[dict[str, object]]:
        """The newest activity rows older than before_id, returned oldest first."""
        with self._lock:
            self._ensure_open()
            rows = self._connection.execute(
                self._ACTIVITY_SELECT + " WHERE a.id < ? ORDER BY a.id DESC LIMIT ?",
                (before_id, limit),
            ).fetchall()
        return [self._activity_row(row) for row in reversed(rows)]

    def log_read(
        self, provider: str, session_id: str, verb: str, space_id: str | None = None
    ) -> bool:
        """Note that a session read context; at most one row per session and verb a window."""
        if verb not in self._READ_VERBS:
            raise ValueError(f"Unknown read verb: {verb}")
        now = datetime.now(UTC)
        window_start = (now - timedelta(seconds=self.READ_COALESCE_SECONDS)).isoformat(
            timespec="microseconds"
        )
        with self._transaction() as connection:
            self._get_session(connection, provider, session_id)
            if space_id is not None and (
                connection.execute(
                    "SELECT 1 FROM space_memberships WHERE space_id = ? AND session_id = ?",
                    (space_id, session_id),
                ).fetchone()
                is None
            ):
                # The caller named a space it cannot read (search drops those silently), so
                # the log must not claim the session looked inside it.
                space_id = None
            recent = connection.execute(
                "SELECT 1 FROM activity WHERE actor_session_id = ? AND verb = ? "
                "AND created_at > ? LIMIT 1",
                (session_id, verb, window_start),
            ).fetchone()
            if recent is not None:
                return False
            connection.execute(
                "INSERT INTO activity(created_at, actor_kind, actor_session_id, verb, space_id) "
                "VALUES (?, 'session', ?, ?, ?)",
                (now.isoformat(timespec="microseconds"), session_id, verb, space_id),
            )
        return True

    def prune_activity(self, retain_days: int = 30) -> int:
        cutoff = (datetime.now(UTC) - timedelta(days=retain_days)).isoformat(
            timespec="microseconds"
        )
        with self._transaction() as connection:
            cursor = connection.execute("DELETE FROM activity WHERE created_at < ?", (cutoff,))
        return int(cursor.rowcount)

    def operator_world(self, closed_request_limit: int = 50) -> dict[str, object]:
        """A consistent snapshot of sessions, shared spaces and requests for the operator."""
        with self._lock:
            self._ensure_open()
            connection = self._connection
            now = self._now()
            as_of = int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM activity").fetchone()[0])
            sessions = [
                {
                    "id": row["id"],
                    "provider": row["provider"],
                    "label": row["label"],
                    "created_at": row["created_at"],
                    "last_seen_at": row["last_seen_at"],
                }
                for row in connection.execute(
                    "SELECT id, provider, label, created_at, last_seen_at FROM sessions "
                    "ORDER BY created_at, id"
                )
            ]
            spaces: list[dict[str, object]] = []
            for row in connection.execute(
                "SELECT id, name, space_type, owner_session_id, created_at, archived_at "
                "FROM spaces WHERE space_type IN ('project', 'shared') ORDER BY created_at, id"
            ).fetchall():
                space_id = row["id"]
                members = [
                    str(member["session_id"])
                    for member in connection.execute(
                        "SELECT session_id FROM space_memberships WHERE space_id = ? "
                        "ORDER BY created_at, session_id",
                        (space_id,),
                    )
                ]
                record_count = int(
                    connection.execute(
                        """
                        SELECT COUNT(*) FROM documents AS d
                        JOIN document_revisions AS r
                            ON r.document_id = d.id AND r.revision = d.current_revision
                        WHERE d.space_id = ? AND d.status = 'active'
                            AND r.record_type <> 'checkpoint'
                        """,
                        (space_id,),
                    ).fetchone()[0]
                )
                recent = [
                    {
                        "id": record["document_id"],
                        "title": record["title"],
                        "record_type": record["record_type"],
                        "author_session_id": record["author_session_id"],
                        "created_at": record["created_at"],
                    }
                    for record in connection.execute(
                        """
                        SELECT r.document_id, r.title, r.record_type, r.author_session_id,
                               r.created_at
                        FROM documents AS d
                        JOIN document_revisions AS r
                            ON r.document_id = d.id AND r.revision = d.current_revision
                        WHERE d.space_id = ? AND d.status = 'active'
                            AND r.record_type <> 'checkpoint'
                        ORDER BY r.created_at DESC LIMIT 6
                        """,
                        (space_id,),
                    )
                ]
                # Checkpoints live in each session's private space, so a room shows the
                # latest checkpoint written by any of its current members.
                checkpoint_row = connection.execute(
                    """
                    SELECT r.title, r.author_session_id, r.created_at
                    FROM document_revisions AS r
                    JOIN space_memberships AS m
                        ON m.session_id = r.author_session_id AND m.space_id = ?
                    WHERE r.record_type = 'checkpoint'
                    ORDER BY r.created_at DESC LIMIT 1
                    """,
                    (space_id,),
                ).fetchone()
                spaces.append(
                    {
                        "id": space_id,
                        "name": row["name"],
                        "type": row["space_type"],
                        "owner_session_id": row["owner_session_id"],
                        "created_at": row["created_at"],
                        "archived_at": row["archived_at"],
                        "members": members,
                        "record_count": record_count,
                        "recent_records": recent,
                        "checkpoint": None
                        if checkpoint_row is None
                        else {
                            "title": checkpoint_row["title"],
                            "author_session_id": checkpoint_row["author_session_id"],
                            "created_at": checkpoint_row["created_at"],
                        },
                    }
                )
            request_rows = connection.execute(
                self._REQUESTS_VIEW
                + " WHERE q.effective_status IN ('pending', 'claimed')"
                + " UNION ALL SELECT * FROM ("
                + self._REQUESTS_VIEW
                + " WHERE q.effective_status NOT IN ('pending', 'claimed')"
                + " ORDER BY q.updated_at DESC LIMIT ?)",
                (now, now, now, now, closed_request_limit),
            ).fetchall()
            requests = [self._operator_request_summary(row) for row in request_rows]
        return {"as_of": as_of, "sessions": sessions, "spaces": spaces, "requests": requests}

    @staticmethod
    def _operator_request_summary(row: sqlite3.Row) -> dict[str, object]:
        return {
            "id": row["id"],
            "space_id": row["space_id"],
            "from": row["from_session_id"],
            "to": row["to_session_id"],
            "kind": row["kind"],
            "title": row["title"],
            "status": row["effective_status"],
            "seen": row["seen_at"] is not None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "expires_at": row["expires_at"],
        }

    def operator_request(self, request_id: str) -> dict[str, object] | None:
        """One request in full for the operator. Unlike get_request, it does not mark it seen."""
        with self._lock:
            self._ensure_open()
            now = self._now()
            row = self._connection.execute(
                self._REQUESTS_VIEW + " WHERE q.id = ?", (now, now, request_id)
            ).fetchone()
        if row is None:
            return None
        detail = self._operator_request_summary(row)
        detail.update(
            {
                "body": row["body"],
                "record_ids": json.loads(row["record_ids_json"]),
                "response_note": row["response_note"],
                "result_document_id": row["result_document_id"],
                "parent_request_id": row["parent_request_id"],
                "hop": int(row["hop"]),
            }
        )
        return detail


def _validate_machine_name(machine: str) -> None:
    if not _MACHINE_NAME.fullmatch(machine):
        raise ValueError("Machine names must be 2-32 lowercase letters, digits, or hyphens")
    if machine == LOCAL_MACHINE:
        raise ValueError(f"'{LOCAL_MACHINE}' names the hub itself and cannot be added")
