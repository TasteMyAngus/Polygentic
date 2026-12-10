"""Tests for the platform branches in :mod:`context_server.platform_support`.

The module exists so that no other module touches a POSIX-only ``os``
attribute directly. That makes it the one place where a platform mistake is
both most likely and least visible, and until these tests it had no direct
coverage: the guarantees it provides -- an owner-only mode, a flushed file, a
flushed directory entry -- were asserted by nothing.

Several tests here call the real ``os.fsync`` and the real ``os.fchmod``
through rather than recording a fake. That is deliberate. A fake records that
a call was made; only the real call establishes that it succeeds on the
platform running the test, which is the whole question this module answers.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from context_server import platform_support

posix_only = pytest.mark.skipif(
    os.name != "posix", reason="POSIX mode bits are not enforced on Windows"
)


def test_fsync_file_fsyncs_a_closed_file_on_every_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``fsync_file`` must fsync, and must work off POSIX: two claims.

    The real call has to go through for the second one. Windows implements
    ``os.fsync`` with ``_commit``, which needs a descriptor opened for writing;
    a path opened ``"rb"`` raises ``OSError(EBADF)`` there while working fine
    on POSIX, and only the real call shows that.

    But the real call passing proves the open mode alone. Asserting on the
    contents afterwards would hold just as well with the ``os.fsync`` line
    deleted, because that is an assertion about the earlier ``write_bytes``.
    Recording the call and then letting it through is what covers both.
    """
    path = tmp_path / "payload.bin"
    path.write_bytes(b"durable contents")

    synced: list[int] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        synced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", recording_fsync)

    platform_support.fsync_file(path)

    assert len(synced) == 1, "fsync_file must actually fsync the descriptor"
    assert path.read_bytes() == b"durable contents"


def test_fsync_file_reports_a_missing_path_rather_than_passing(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        platform_support.fsync_file(tmp_path / "absent.bin")


def test_fsync_directory_syncs_on_posix_and_is_a_no_op_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pin the documented platform split, in both directions.

    On POSIX this goes red if the ``os.fsync`` call is dropped from
    ``fsync_directory``; on Windows it goes red if the early return is removed,
    because opening a directory as a descriptor fails there.
    """
    synced: list[int] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        synced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", recording_fsync)

    platform_support.fsync_directory(tmp_path)

    if sys.platform == "win32":
        assert synced == [], "fsync_directory must not touch a descriptor on Windows"
    else:
        assert len(synced) == 1, "fsync_directory must sync the directory on POSIX"


def test_restrict_to_owner_does_not_raise_on_any_platform(tmp_path: Path) -> None:
    """The portable half of requirement 1.

    ``os.fchmod`` does not exist on Windows. This is what goes red if the
    platform guard inside ``restrict_to_owner`` is removed, on the platform
    that lacks the attribute -- ``mypy`` catches a direct ``os.fchmod``
    reference statically, but only on a Windows type check.
    """
    path = tmp_path / "any-platform"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        platform_support.restrict_to_owner(fd, 0o400)
    finally:
        os.close(fd)


@posix_only
def test_restrict_to_owner_applies_a_mode_the_file_did_not_already_have(
    tmp_path: Path,
) -> None:
    """Bite ``restrict_to_owner`` itself, which the 0o600 assertions cannot.

    ``tempfile.mkstemp`` already creates at 0o600 and ``os.replace`` carries
    the inode's mode to the final name, so every ``== 0o600`` assertion
    elsewhere in the suite passes whether or not this helper does anything.
    Asking for a mode the file does not already have is what makes the call
    load-bearing. ``os.fchmod`` ignores the umask, so the expected mode is
    exact.
    """
    path = tmp_path / "restricted"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o666)
    try:
        before = stat.S_IMODE(path.stat().st_mode)
        platform_support.restrict_to_owner(fd, 0o400)
        after = stat.S_IMODE(path.stat().st_mode)
    finally:
        os.close(fd)

    assert after == 0o400
    assert before != after, (
        "this process's umask created the file at 0o400 already, so the call "
        "under test could not have been what changed it -- the assertion above "
        "proves nothing on this machine"
    )


def test_owned_by_current_user_accepts_a_file_this_process_created(
    tmp_path: Path,
) -> None:
    path = tmp_path / "mine"
    path.write_bytes(b"x")

    assert platform_support.owned_by_current_user(path.stat()) is True


@posix_only
def test_is_group_or_world_accessible_detects_group_and_other_bits(
    tmp_path: Path,
) -> None:
    path = tmp_path / "loose"
    path.write_bytes(b"x")

    path.chmod(0o600)
    assert platform_support.is_group_or_world_accessible(path.stat()) is False
    path.chmod(0o640)
    assert platform_support.is_group_or_world_accessible(path.stat()) is True
    path.chmod(0o604)
    assert platform_support.is_group_or_world_accessible(path.stat()) is True


@pytest.mark.skipif(os.name == "posix", reason="covers the Windows return value")
def test_is_group_or_world_accessible_is_false_on_windows(tmp_path: Path) -> None:
    """Windows has no POSIX mode bits to enforce, so this must not claim any.

    Pinned because the function returning True on Windows would make every
    caller refuse to start there.
    """
    path = tmp_path / "loose"
    path.write_bytes(b"x")

    assert platform_support.is_group_or_world_accessible(path.stat()) is False


def test_require_posix_uid_matches_the_platform() -> None:
    if sys.platform == "win32":
        with pytest.raises(RuntimeError, match="POSIX user IDs"):
            platform_support.require_posix_uid()
    else:
        assert platform_support.require_posix_uid() == os.getuid()


def test_posix_only_open_flags_fall_back_to_zero_only_when_absent() -> None:
    """The ``getattr`` fallbacks must be 0, and must not mask a real flag.

    A non-zero fallback would be handed to ``os.open`` as a genuine flag. The
    check is written against ``hasattr`` rather than against the platform so it
    does not depend on which flags a given Unix exposes.
    """
    flags = {
        "O_NOFOLLOW": platform_support.O_NOFOLLOW,
        "O_DIRECTORY": platform_support.O_DIRECTORY,
        "O_NONBLOCK": platform_support.O_NONBLOCK,
    }
    for name, value in flags.items():
        if hasattr(os, name):
            assert value == getattr(os, name), f"{name} must pass the real flag through"
        else:
            assert value == 0, f"{name} must fall back to 0 when absent"


def test_restrict_to_owner_by_path_is_a_no_op_on_windows(tmp_path: Path) -> None:
    """The path form must leave a Windows file alone, as the descriptor form does.

    On Windows ``os.chmod`` with a mode lacking the owner write bit sets the
    read-only attribute, which would make the file awaiting ``os.replace``
    harder to rename. Asking for 0o400 is what makes the platform guard
    visible: without it the file comes back read-only. On POSIX the same call
    must apply the mode.
    """
    path = tmp_path / "any-platform"
    path.write_bytes(b"x")

    platform_support.restrict_to_owner(path, 0o400)

    if sys.platform == "win32":
        assert path.stat().st_mode & stat.S_IWRITE, "the file must not become read-only"
    else:
        assert stat.S_IMODE(path.stat().st_mode) == 0o400


@posix_only
def test_restrict_to_owner_by_path_applies_a_mode_the_file_did_not_already_have(
    tmp_path: Path,
) -> None:
    """The path form is what keeps a database SQLite created off the umask's mode."""
    path = tmp_path / "restricted"
    path.write_bytes(b"x")
    path.chmod(0o644)

    platform_support.restrict_to_owner(path, 0o600)

    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@posix_only
def test_atomic_write_applies_the_requested_mode(tmp_path: Path) -> None:
    """Ask for a mode ``mkstemp`` does not already give, so the restriction is visible.

    ``mkstemp`` creates at 0o600, which is also the default ``mode``, so a
    0o600 assertion holds whether or not ``atomic_write`` restricts anything.
    """
    target = tmp_path / "read-only.json"

    platform_support.atomic_write(target, b"{}\n", mode=0o400)

    assert stat.S_IMODE(target.stat().st_mode) == 0o400


def test_atomic_write_replaces_an_existing_file_and_leaves_nothing_else_behind(
    tmp_path: Path,
) -> None:
    target = tmp_path / "state.json"
    target.write_bytes(b"old\n")

    platform_support.atomic_write(target, b"new\n")

    assert target.read_bytes() == b"new\n"
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_write_removes_its_temporary_file_and_keeps_the_old_one_when_the_rename_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    target.write_bytes(b"old\n")

    def failing_replace(src: str | Path, dst: str | Path) -> None:
        raise OSError("simulated rename failure")

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError, match="simulated rename failure"):
        platform_support.atomic_write(target, b"new\n")

    assert target.read_bytes() == b"old\n"
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_write_fsyncs_the_file_before_replacing_and_the_directory_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pin the durability order, which nothing else in the suite asserted.

    Reducing either fsync to a no-op, or moving ``os.replace`` ahead of the
    file fsync, leaves every other assertion about these files green: the
    contents are already in the page cache and every reader goes back through
    the same filesystem. Only the call order distinguishes a durable write from
    one that merely looks durable.
    """
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def recording_fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def recording_replace(src: str | Path, dst: str | Path) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    monkeypatch.setattr(os, "replace", recording_replace)

    target = tmp_path / "durable.json"
    platform_support.atomic_write(target, b"{}\n")

    assert target.read_bytes() == b"{}\n"
    if os.name == "posix":
        assert events == ["fsync", "replace", "fsync"]
    else:
        # fsync_directory is a documented no-op on Windows, which cannot open a
        # directory as a descriptor. The file fsync and the replace still run.
        assert events == ["fsync", "replace"]
