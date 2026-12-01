"""Cross-platform helpers for owner-only file handling.

POSIX ownership and permission bits are how this project keeps credential,
state, and database files confidential. Windows has no equivalent of
``st_uid``, ``os.fchmod``, or the POSIX-only ``os.open`` flags, so every check
that depends on them has to be POSIX-only.

Keeping those branches here means the rest of the package never reaches for a
POSIX-only attribute of ``os`` directly. That matters for more than tidiness:
``os.fchmod`` and ``os.getuid`` do not exist at all on Windows, so an
unguarded call is an ``AttributeError`` at run time rather than a graceful
degradation, and ``mypy`` reports one error per call site when it checks the
package for Windows.

The platform tests below compare ``sys.platform`` inline rather than consulting
a module-level flag because ``mypy`` narrows types on ``sys.platform`` literals
only. Checking a boolean derived from it would leave the POSIX-only calls
visible to the Windows type check, which is the problem this module exists to
solve.

On Windows the owner-only guarantee is simply not available through these APIs;
callers get a permissive answer rather than a false sense of enforcement.
Confidentiality there depends on the account's own profile ACLs.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

IS_POSIX = sys.platform != "win32"
"""False on Windows, True on every other platform.

For readability in callers that do not touch a POSIX-only attribute. Use an
inline ``sys.platform`` comparison when the guarded code does.
"""

O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
"""``os.O_NOFOLLOW`` where it exists, else 0 (a no-op in a bitwise or)."""

O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
"""``os.O_DIRECTORY`` where it exists, else 0 (a no-op in a bitwise or)."""

O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
"""``os.O_NONBLOCK`` where it exists, else 0 (a no-op in a bitwise or)."""


def owned_by_current_user(file_stat: os.stat_result) -> bool:
    """Whether a stat result belongs to the user running this process.

    Returns True on Windows, where ``st_uid`` is always 0 and carries no
    ownership information.
    """
    if sys.platform == "win32":
        return True
    return file_stat.st_uid == os.getuid()


def is_group_or_world_accessible(file_stat: os.stat_result) -> bool:
    """Whether a mode grants any group or other access.

    Returns False on Windows, where the POSIX mode bits are not enforced.
    """
    if sys.platform == "win32":
        return False
    return bool(stat.S_IMODE(file_stat.st_mode) & 0o077)


def restrict_to_owner(fd: int, mode: int) -> None:
    """Restrict a freshly created file to ``mode``, by descriptor.

    Uses the descriptor rather than the path so there is no window in which the
    file exists under its final name with a more permissive mode.

    Does nothing on Windows. There is no ``os.fchmod``, and the only part of a
    POSIX mode that ``os.chmod`` can express is the read-only attribute, which
    is not a confidentiality control and would make a file awaiting
    ``os.replace`` harder to rename. Confidentiality on Windows rests on the
    account's profile ACLs instead.
    """
    if sys.platform == "win32":
        return
    os.fchmod(fd, mode)


def require_posix_uid() -> int:
    """The current user's POSIX user ID.

    For callers that need the uid itself rather than a comparison, such as
    building a ``launchctl`` service target. Raises on Windows, which has no
    equivalent; every caller is already on a macOS-only path.
    """
    if sys.platform == "win32":
        raise RuntimeError("POSIX user IDs are unavailable on this platform")
    return os.getuid()


def fsync_file(path: Path) -> None:
    """Flush a closed file's contents to disk.

    Opens for update rather than reading: Windows implements ``os.fsync`` with
    ``_commit``, which needs a descriptor opened for writing and fails with
    ``OSError(EBADF)`` on a read-only one.
    """
    with path.open("rb+") as handle:
        handle.flush()
        os.fsync(handle.fileno())


def fsync_directory(path: Path) -> None:
    """Flush a directory entry so a rename survives a crash.

    A no-op on Windows, which cannot open a directory as a file descriptor and
    offers no equivalent guarantee through this interface.
    """
    if sys.platform == "win32":
        return
    directory_fd = os.open(path, os.O_RDONLY | O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
