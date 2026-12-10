from __future__ import annotations

import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

# Windows refuses symlink creation with this error when the account lacks
# SeCreateSymbolicLinkPrivilege.
_ERROR_PRIVILEGE_NOT_HELD = 1314


def _symlink_or_skip(link: Path, target: Path) -> None:
    """Point ``link`` at ``target``, or skip if Windows withholds the privilege.

    Windows permits symlink creation only for an account holding
    SeCreateSymbolicLinkPrivilege, which Developer Mode or elevation grants.
    ``Path.is_symlink()`` and ``os.lstat`` detect symlinks wherever they exist,
    so the symlink guards in this package are live code on Windows; guarding
    their tests on the platform discarded that coverage for every Windows
    machine, including one that can create them.

    That missing privilege is the only reason to skip. Any other failure, on
    any platform, is raised, so a broken test or a bad path fails visibly
    instead of passing as a skip.
    """
    try:
        link.symlink_to(target)
    except OSError as exc:
        if sys.platform == "win32" and exc.winerror == _ERROR_PRIVILEGE_NOT_HELD:
            pytest.skip(f"this Windows account may not create symbolic links: {exc}")
        raise


@pytest.fixture
def symlink_or_skip() -> Callable[[Path, Path], None]:
    """``symlink_or_skip(link, target)``: make a symlink, or skip if this account cannot."""
    return _symlink_or_skip


def _strip_v6_schema(connection: sqlite3.Connection) -> None:
    """Remove what schema 6 added (machines), so a test can rebuild an older database."""
    for table in ("machine_enrollments", "machine_credentials", "machines"):
        connection.execute(f"DROP TABLE {table}")
    connection.execute("DROP INDEX sessions_by_machine")
    connection.execute("ALTER TABLE sessions DROP COLUMN machine")


@pytest.fixture
def strip_v6_schema() -> Callable[[sqlite3.Connection], None]:
    """``strip_v6_schema(connection)``: undo schema 6 on an open database connection."""
    return _strip_v6_schema
