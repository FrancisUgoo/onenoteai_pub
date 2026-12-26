"""Automated tests for OneNoteAI release management."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "scripts"),
)

from manage_releases import (
    activate,
    cleanup,
    deployment_lock,
    find_cleanup_candidates,
    read_pointer,
    rollback,
    validate_release,
)


COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
COMMIT_C = "c" * 40


@pytest.fixture
def deployment_root(tmp_path):
    """Create an isolated deployment directory."""
    (tmp_path / "releases").mkdir()
    return tmp_path


def create_release(root, commit):
    """Create a minimal prepared release for testing."""
    backend = root / "releases" / commit / "backend" / "python"

    (backend / "app").mkdir(parents=True)
    (backend / ".venv" / "bin").mkdir(parents=True)

    (backend / "app" / "main.py").touch()
    (backend / "requirements.txt").touch()

    python = backend / ".venv" / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)

    return root / "releases" / commit


def test_valid_release(deployment_root):
    release = create_release(deployment_root, COMMIT_A)

    assert validate_release(deployment_root, COMMIT_A) == release


def test_reject_invalid_commit(deployment_root):
    with pytest.raises(ValueError, match="40-character"):
        validate_release(deployment_root, "../outside")


def test_reject_unprepared_release(deployment_root):
    (deployment_root / "releases" / COMMIT_A).mkdir()

    with pytest.raises(
        ValueError,
        match="Unsafe or missing directory",
    ):
        validate_release(deployment_root, COMMIT_A)


def test_activate_release(deployment_root):
    create_release(deployment_root, COMMIT_A)

    activate(deployment_root, COMMIT_A, dry_run=False)

    assert read_pointer(deployment_root, "current") == COMMIT_A
    assert read_pointer(deployment_root, "previous") is None


def test_activate_dry_run(deployment_root):
    create_release(deployment_root, COMMIT_A)

    activate(deployment_root, COMMIT_A, dry_run=True)

    assert read_pointer(deployment_root, "current") is None


def test_activation_preserves_previous(deployment_root):
    create_release(deployment_root, COMMIT_A)
    create_release(deployment_root, COMMIT_B)

    activate(deployment_root, COMMIT_A, dry_run=False)
    activate(deployment_root, COMMIT_B, dry_run=False)

    assert read_pointer(deployment_root, "current") == COMMIT_B
    assert read_pointer(deployment_root, "previous") == COMMIT_A


def test_rollback(deployment_root):
    create_release(deployment_root, COMMIT_A)
    create_release(deployment_root, COMMIT_B)

    activate(deployment_root, COMMIT_A, dry_run=False)
    activate(deployment_root, COMMIT_B, dry_run=False)

    rollback(deployment_root, dry_run=False)

    assert read_pointer(deployment_root, "current") == COMMIT_A
    assert read_pointer(deployment_root, "previous") == COMMIT_B


def test_rollback_without_previous(deployment_root):
    create_release(deployment_root, COMMIT_A)
    activate(deployment_root, COMMIT_A, dry_run=False)

    with pytest.raises(ValueError, match="No previous"):
        rollback(deployment_root, dry_run=False)


def test_rollback_dry_run(deployment_root):
    create_release(deployment_root, COMMIT_A)
    create_release(deployment_root, COMMIT_B)

    activate(deployment_root, COMMIT_A, dry_run=False)
    activate(deployment_root, COMMIT_B, dry_run=False)

    rollback(deployment_root, dry_run=True)

    assert read_pointer(deployment_root, "current") == COMMIT_B


def test_cleanup_retains_five_newest(deployment_root):
    for index in range(1, 9):
        commit = f"{index:040x}"
        release = create_release(deployment_root, commit)
        os.utime(release, (index, index))

    candidates = find_cleanup_candidates(deployment_root, keep=5)

    assert {path.name for path in candidates} == {
        f"{index:040x}" for index in range(1, 4)
    }


def test_cleanup_protects_previous(deployment_root):
    for index in range(1, 9):
        commit = f"{index:040x}"
        release = create_release(deployment_root, commit)
        os.utime(release, (index, index))

    current = f"{8:040x}"
    previous = f"{2:040x}"

    (deployment_root / "current").symlink_to(
        f"releases/{current}"
    )
    (deployment_root / "previous").symlink_to(
        f"releases/{previous}"
    )

    candidates = find_cleanup_candidates(deployment_root, keep=5)

    assert previous not in {path.name for path in candidates}


def test_cleanup_dry_run(deployment_root):
    for index in range(1, 4):
        create_release(deployment_root, f"{index:040x}")

    cleanup(deployment_root, keep=1, dry_run=True)

    assert len(list((deployment_root / "releases").iterdir())) == 3


def test_cleanup_apply(deployment_root):
    for index in range(1, 4):
        commit = f"{index:040x}"
        release = create_release(deployment_root, commit)
        os.utime(release, (index, index))

    cleanup(deployment_root, keep=1, dry_run=False)

    remaining = [
        path.name
        for path in (deployment_root / "releases").iterdir()
    ]

    assert remaining == [f"{3:040x}"]


def test_cleanup_rejects_invalid_retention(deployment_root):
    with pytest.raises(ValueError, match="at least 1"):
        find_cleanup_candidates(deployment_root, keep=0)


def test_reject_unsafe_pointer(deployment_root):
    (deployment_root / "current").symlink_to("/tmp/outside")

    with pytest.raises(ValueError, match="invalid release target"):
        read_pointer(deployment_root, "current")


def test_accept_python_interpreter_symlink(deployment_root, tmp_path):
    """Allow the standard Python symlink used by virtual environments."""

    release = create_release(deployment_root, COMMIT_A)

    python = (
        release / "backend" / "python" / ".venv" / "bin" / "python"
    )

    python.unlink()
    python.symlink_to(sys.executable)

    assert validate_release(deployment_root, COMMIT_A) == release



def test_cleanup_apply_preserves_explicit_release(deployment_root):
    """Actual cleanup must preserve an explicitly protected release."""

    for index in range(1, 9):
        commit = f"{index:040x}"
        release = create_release(deployment_root, commit)
        os.utime(release, (index, index))

    protected_commit = f"{2:040x}"

    cleanup(
        deployment_root,
        keep=5,
        dry_run=False,
        protected_commits={protected_commit},
    )

    remaining = {
        path.name
        for path in (deployment_root / "releases").iterdir()
        if path.is_dir()
    }

    expected = {
        f"{index:040x}"
        for index in (2, 4, 5, 6, 7, 8)
    }

    assert remaining == expected




def test_cleanup_protects_explicit_release(deployment_root):
    """An explicitly protected release must not be deleted."""

    for index in range(1, 9):
        commit = f"{index:040x}"
        release = create_release(deployment_root, commit)
        os.utime(release, (index, index))

    protected_commit = f"{2:040x}"

    candidates = find_cleanup_candidates(
        deployment_root,
        keep=5,
        protected_commits={protected_commit},
    )

    candidate_names = {path.name for path in candidates}

    assert protected_commit not in candidate_names

    # Other old, unprotected releases remain eligible.
    assert f"{1:040x}" in candidate_names
    assert f"{3:040x}" in candidate_names





def test_reject_symlinked_backend(deployment_root, tmp_path):
    """A release must not redirect its backend outside the release."""

    release = deployment_root / "releases" / COMMIT_A
    release.mkdir()

    outside = tmp_path / "outside"
    outside.mkdir()

    (release / "backend").symlink_to(outside)

    with pytest.raises(ValueError, match="Unsafe or missing directory"):
        validate_release(deployment_root, COMMIT_A)


def test_cleanup_ignores_symlink_release(deployment_root, tmp_path):
    outside = tmp_path.parent / "outside-release"

    (deployment_root / "releases" / COMMIT_A).symlink_to(outside)

    assert find_cleanup_candidates(deployment_root, keep=1) == []


def test_lock_prevents_concurrent_operation(deployment_root):
    import fcntl

    lock_path = deployment_root / ".deployment.lock"

    with deployment_lock(deployment_root):
        with lock_path.open("a+") as second_file:
            with pytest.raises(BlockingIOError):
                fcntl.flock(
                    second_file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )

# Additional regression coverage for deployment safety and recovery.
from manage_releases import (
    mark_healthy, recover_healthy, validate_root, write_pointer,
)
import manage_releases


def test_mark_healthy_requires_current(deployment_root):
    create_release(deployment_root, COMMIT_A)
    with pytest.raises(ValueError, match="unless it is current"):
        mark_healthy(deployment_root, COMMIT_A, dry_run=False)


def test_mark_healthy_dry_run(deployment_root):
    create_release(deployment_root, COMMIT_A)
    activate(deployment_root, COMMIT_A, dry_run=False)
    mark_healthy(deployment_root, COMMIT_A, dry_run=True)
    assert read_pointer(deployment_root, "healthy") is None


def test_mark_healthy_after_verification(deployment_root):
    create_release(deployment_root, COMMIT_A)
    activate(deployment_root, COMMIT_A, dry_run=False)
    mark_healthy(deployment_root, COMMIT_A, dry_run=False)
    assert read_pointer(deployment_root, "healthy") == COMMIT_A


def test_healthy_remains_unchanged_on_new_activation(deployment_root):
    create_release(deployment_root, COMMIT_A)
    create_release(deployment_root, COMMIT_B)
    activate(deployment_root, COMMIT_A, dry_run=False)
    mark_healthy(deployment_root, COMMIT_A, dry_run=False)
    activate(deployment_root, COMMIT_B, dry_run=False)
    assert read_pointer(deployment_root, "current") == COMMIT_B
    assert read_pointer(deployment_root, "healthy") == COMMIT_A


def test_recover_healthy(deployment_root):
    create_release(deployment_root, COMMIT_A)
    create_release(deployment_root, COMMIT_B)
    activate(deployment_root, COMMIT_A, dry_run=False)
    mark_healthy(deployment_root, COMMIT_A, dry_run=False)
    activate(deployment_root, COMMIT_B, dry_run=False)
    recover_healthy(deployment_root, dry_run=False)
    assert read_pointer(deployment_root, "current") == COMMIT_A
    assert read_pointer(deployment_root, "healthy") == COMMIT_A


def test_recover_without_healthy_rejected(deployment_root):
    with pytest.raises(ValueError, match="No verified healthy"):
        recover_healthy(deployment_root, dry_run=False)


def test_cleanup_protects_healthy_even_if_old(deployment_root):
    for index in range(1, 9):
        commit = f"{index:040x}"
        release = create_release(deployment_root, commit)
        os.utime(release, (index, index))
    write_pointer(deployment_root, "healthy", f"{2:040x}")
    cleanup(deployment_root, keep=5, dry_run=False)
    assert (deployment_root / "releases" / f"{2:040x}").exists()


def test_cleanup_protects_running_release(deployment_root):
    for index in range(1, 9):
        commit = f"{index:040x}"
        release = create_release(deployment_root, commit)
        os.utime(release, (index, index))
    running = deployment_root / "releases" / f"{1:040x}" / "backend" / "python"
    cleanup(deployment_root, keep=5, dry_run=False, running_path=running)
    assert (deployment_root / "releases" / f"{1:040x}").exists()
    assert not (deployment_root / "releases" / f"{2:040x}").exists()


def test_cleanup_does_not_follow_nested_symlink(deployment_root, tmp_path):
    outside = tmp_path / "important"
    outside.mkdir()
    (outside / "keep.txt").write_text("untouched")
    for index in range(1, 4):
        commit = f"{index:040x}"
        release = create_release(deployment_root, commit)
        os.utime(release, (index, index))
    oldest = deployment_root / "releases" / f"{1:040x}"
    (oldest / "external").symlink_to(outside, target_is_directory=True)
    cleanup(deployment_root, keep=1, dry_run=False)
    assert (outside / "keep.txt").read_text() == "untouched"


def test_reject_symlinked_releases_directory(deployment_root, tmp_path):
    (deployment_root / "releases").rmdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (deployment_root / "releases").symlink_to(outside)
    with pytest.raises(ValueError, match="Unsafe or missing"):
        validate_root(deployment_root)


def test_reject_symlinked_root(deployment_root, tmp_path):
    link = tmp_path / "alias"
    link.symlink_to(deployment_root, target_is_directory=True)
    with pytest.raises(ValueError, match="Unsafe or missing"):
        validate_root(link)


def test_reject_group_writable_root(deployment_root):
    deployment_root.chmod(0o770)
    with pytest.raises(ValueError, match="group/world writable"):
        validate_root(deployment_root)


def test_reject_invalid_protected_commit(deployment_root):
    with pytest.raises(ValueError, match="40-character"):
        find_cleanup_candidates(deployment_root, protected_commits={"bad"})


def test_reject_invalid_pointer_name(deployment_root):
    with pytest.raises(ValueError, match="Unsupported pointer"):
        read_pointer(deployment_root, "unexpected")


def test_cleanup_cli_apply_requires_running_path(deployment_root):
    import subprocess
    result = subprocess.run(
        [sys.executable, str(Path(manage_releases.__file__)),
         "--root", str(deployment_root), "cleanup", "--apply"],
        text=True, capture_output=True, check=False,
    )
    assert result.returncode != 0
    assert "requires --running-path" in result.stderr
