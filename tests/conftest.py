from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest


def _symlink_or_skip(link: Path, target: Path) -> None:
    """Point ``link`` at ``target``, or skip the calling test.

    Windows permits symlink creation only for an account holding
    SeCreateSymbolicLinkPrivilege, which Developer Mode or elevation grants.
    ``Path.is_symlink()`` and ``os.lstat`` detect symlinks wherever they exist,
    so the symlink guards in this package are live code on Windows; guarding
    their tests on the platform discarded that coverage for every Windows
    machine, including one that can create them.

    The attempt is made on the path the test will really use. A probe in the
    system temp directory can land on a different filesystem from pytest's base
    temp directory -- with ``--basetemp`` or a ``TMPDIR`` set for one and not
    the other -- and then reports "available" for a path that cannot take a
    symlink. Skipping from inside the test also keeps such a failure a skip
    rather than a collection error for every test in the file.
    """
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create a symbolic link at {link}: {exc}")


@pytest.fixture
def symlink_or_skip() -> Callable[[Path, Path], None]:
    """``symlink_or_skip(link, target)``: make a symlink, or skip if this account cannot."""
    return _symlink_or_skip
