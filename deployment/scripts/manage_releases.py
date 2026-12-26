#!/usr/bin/env python3
"""OneNoteAI release selection and conservative retention management.

This program does NOT restart systemd or declare a release healthy on activation.
The deployment orchestrator must hold deployment_lock across switch, restart,
health verification, mark_healthy, and any cleanup. See Step 37B.6.
"""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
POINTERS = frozenset({"current", "previous", "healthy"})


def _commit(commit: str) -> str:
    if not isinstance(commit, str) or not COMMIT_PATTERN.fullmatch(commit):
        raise ValueError("Release must be a full 40-character Git commit SHA")
    return commit


def _directory(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Unsafe or missing directory: {path}")


def validate_root(root: Path) -> Path:
    """Require a real deployment root and a real releases directory."""
    root = Path(os.path.abspath(root))  # Do not silently resolve symlink roots.
    _directory(root)
    _directory(root / "releases")
    # A different user must not be able to replace release-management files.
    info = root.stat()
    if info.st_uid != os.geteuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ValueError("Deployment root must be owned by the current user and not group/world writable")
    return root


@contextmanager
def deployment_lock(root: Path):
    """Exclusive nonblocking lock; callers must hold it for whole deployment."""
    root = validate_root(root)
    lock_path = root / ".deployment.lock"
    if lock_path.is_symlink():
        raise ValueError("Unsafe deployment lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
            raise ValueError("Unsafe deployment lock")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another release-management operation is already running") from None
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def validate_release(root: Path, commit: str) -> Path:
    root = validate_root(root)
    release = root / "releases" / _commit(commit)
    _directory(release)
    backend = release / "backend" / "python"
    for directory in (release / "backend", backend, backend / "app",
                      backend / ".venv", backend / ".venv" / "bin"):
        _directory(directory)
    for path in (backend / "app" / "main.py", backend / "requirements.txt"):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Release is not prepared: {path}")
    python = backend / ".venv" / "bin" / "python"
    # venv executables may be symlinks to the system interpreter.
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"Release Python interpreter missing or not executable: {python}")
    return release


def read_pointer(root: Path, name: str) -> str | None:
    root = validate_root(root)
    if name not in POINTERS:
        raise ValueError("Unsupported pointer name")
    pointer = root / name
    if not pointer.is_symlink():
        if pointer.exists():
            raise ValueError(f"{name} exists but is not a symbolic link")
        return None
    target = os.readlink(pointer)
    match = re.fullmatch(r"releases/([0-9a-f]{40})", target)
    if not match:
        raise ValueError(f"{name} has an invalid release target")
    commit = match.group(1)
    _directory(root / "releases" / commit)
    return commit


def write_pointer(root: Path, name: str, commit: str) -> None:
    root = validate_root(root)
    if name not in POINTERS:
        raise ValueError("Unsupported pointer name")
    _commit(commit)
    _directory(root / "releases" / commit)
    pointer = root / name
    if pointer.exists() and not pointer.is_symlink():
        raise ValueError(f"Refusing to overwrite non-symlink: {pointer}")
    fd, temp_name = tempfile.mkstemp(prefix=f".{name}.", dir=root)
    os.close(fd)
    temporary = Path(temp_name)
    try:
        temporary.unlink()
        temporary.symlink_to(f"releases/{commit}")
        os.replace(temporary, pointer)
        _sync_directory(root)
    finally:
        temporary.unlink(missing_ok=True)


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def activate(root: Path, commit: str, dry_run: bool = True) -> None:
    validate_release(root, commit)
    current = read_pointer(root, "current")
    previous = read_pointer(root, "previous")
    if current == commit:
        print(f"Already selected: {commit}")
        return
    print(f"Current release: {current or '(none)'}")
    print(f"Previous release: {previous or '(none)'}")
    print(f"Requested release: {commit}")
    if dry_run:
        print("DRY RUN: No release pointers changed.")
        return
    # A failed/interrupted activation can be recovered from 'healthy'.
    # 'healthy' is NEVER changed here; only post-health verification may change it.
    if current is not None:
        write_pointer(root, "previous", current)
    write_pointer(root, "current", commit)
    print(f"Selected release: {commit}")
    print("Note: FastAPI has not been restarted or health-verified.")


def rollback(root: Path, dry_run: bool = True) -> None:
    current = read_pointer(root, "current")
    previous = read_pointer(root, "previous")
    if previous is None:
        raise ValueError("No previous release is available for rollback")
    validate_release(root, previous)
    print(f"Current release: {current or '(none)'}")
    print(f"Rollback target: {previous}")
    if dry_run:
        print("DRY RUN: No release pointers changed.")
        return
    write_pointer(root, "current", previous)
    if current is not None:
        write_pointer(root, "previous", current)
    print(f"Rolled back release selection to: {previous}")
    print("Note: FastAPI has not been restarted or health-verified.")


def recover_healthy(root: Path, dry_run: bool = True) -> None:
    """Re-select the last explicitly verified release; no service restart."""
    healthy = read_pointer(root, "healthy")
    if healthy is None:
        raise ValueError("No verified healthy release is recorded")
    validate_release(root, healthy)
    print(f"Verified healthy release: {healthy}")
    activate(root, healthy, dry_run=dry_run)


def mark_healthy(root: Path, commit: str, dry_run: bool = True) -> None:
    """Record health verification performed by the external deployment workflow."""
    validate_release(root, commit)
    if read_pointer(root, "current") != commit:
        raise ValueError("Cannot mark a release healthy unless it is current")
    print(f"Mark verified healthy: {commit}")
    if dry_run:
        print("DRY RUN: No release pointers changed.")
        return
    write_pointer(root, "healthy", commit)
    print("Healthy pointer updated; caller is responsible for actual health verification.")


def find_cleanup_candidates(root: Path, keep: int = 5,
                            protected_commits: set[str] | None = None) -> list[Path]:
    root = validate_root(root)
    if keep < 1:
        raise ValueError("Retention count must be at least 1")
    protected = {read_pointer(root, name) for name in POINTERS}
    for commit in protected_commits or set():
        protected.add(_commit(commit))
    releases = []
    for entry in (root / "releases").iterdir():
        if entry.is_symlink() or not entry.is_dir() or not COMMIT_PATTERN.fullmatch(entry.name):
            continue
        releases.append(entry)
    releases.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    retained = {p.name for p in releases[:keep]} | protected
    return [p for p in releases if p.name not in retained]


def _remove_release_safely(root: Path, release: Path) -> None:
    """Move release to a private quarantine before recursive removal.

    The directory entry is verified via directory fds before renaming. This
    assumes only the deployment owner writes to the private deployment tree.
    """
    root = validate_root(root)
    releases = root / "releases"
    _commit(release.name)
    quarantine = root / ".retired"
    if not quarantine.exists():
        quarantine.mkdir(mode=0o700)
    _directory(quarantine)
    if quarantine.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ValueError("Unsafe quarantine permissions")
    source_fd = os.open(releases, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    target_fd = os.open(quarantine, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        before = os.stat(release.name, dir_fd=source_fd, follow_symlinks=False)
        if not stat.S_ISDIR(before.st_mode):
            raise ValueError("Refusing to remove non-directory release")
        retired_name = f"{release.name}.{os.urandom(8).hex()}"
        os.rename(release.name, retired_name, src_dir_fd=source_fd, dst_dir_fd=target_fd)
        after = os.stat(retired_name, dir_fd=target_fd, follow_symlinks=False)
        if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
            raise ValueError("Release directory changed during retirement")
        os.fsync(source_fd)
        os.fsync(target_fd)
    finally:
        os.close(source_fd)
        os.close(target_fd)
    shutil.rmtree(quarantine / retired_name)


def cleanup(root: Path, keep: int = 5, dry_run: bool = True,
            protected_commits: set[str] | None = None,
            running_path: Path | None = None) -> None:
    """Retire old releases; callers must hold deployment_lock.

    The CLI requires --running-path for deletion so a legacy or release-based
    systemd WorkingDirectory cannot silently be ignored.
    """
    root = validate_root(root)
    extra = {_commit(c) for c in (protected_commits or set())}
    if running_path is not None:
        running = Path(os.path.realpath(running_path))
        for release in (root / "releases").iterdir():
            if COMMIT_PATTERN.fullmatch(release.name) and not release.is_symlink():
                real_release = Path(os.path.realpath(release))
                if running == real_release or real_release in running.parents:
                    extra.add(release.name)
    candidates = find_cleanup_candidates(root, keep, extra)
    print(f"Retention limit: {keep} newest releases")
    if not candidates:
        print("No releases eligible for cleanup.")
        return
    print("Releases eligible for removal:")
    for release in candidates:
        print(f"  {release.name}")
    if dry_run:
        print("DRY RUN: No releases deleted.")
        return
    for release in candidates:
        protected = {read_pointer(root, name) for name in POINTERS} | extra
        if release.name in protected:
            raise ValueError(f"Refusing to remove protected release: {release.name}")
        _remove_release_safely(root, release)
        print(f"Deleted release: {release.name}")
    print("Release cleanup completed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage OneNoteAI versioned releases")
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    activation = commands.add_parser("activate")
    activation.add_argument("commit")
    activation.add_argument("--apply", action="store_true")
    for name in ("rollback", "recover-healthy"):
        commands.add_parser(name).add_argument("--apply", action="store_true")
    healthy = commands.add_parser("mark-healthy")
    healthy.add_argument("commit")
    healthy.add_argument("--apply", action="store_true")
    cleaning = commands.add_parser("cleanup")
    cleaning.add_argument("--keep", type=int, default=5)
    cleaning.add_argument("--protect", action="append", default=[], metavar="SHA")
    cleaning.add_argument("--running-path", type=Path,
                          help="Actual systemd WorkingDirectory (required with --apply)")
    cleaning.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = validate_root(args.root)
    if args.command == "cleanup" and args.apply:
        if args.running_path is None:
            raise ValueError("Cleanup --apply requires --running-path from systemd")
        if not args.running_path.is_dir():
            raise ValueError("Cleanup --running-path must be an existing systemd working directory")
    with deployment_lock(root):
        if args.command == "activate":
            activate(root, args.commit, not args.apply)
        elif args.command == "rollback":
            rollback(root, not args.apply)
        elif args.command == "recover-healthy":
            recover_healthy(root, not args.apply)
        elif args.command == "mark-healthy":
            mark_healthy(root, args.commit, not args.apply)
        elif args.command == "cleanup":
            cleanup(root, args.keep, not args.apply, set(args.protect), args.running_path)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Release management error: {exc}")
