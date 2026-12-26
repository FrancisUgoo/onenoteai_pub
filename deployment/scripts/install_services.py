#!/usr/bin/env python3
"""Safely prepare and install OneNoteAI systemd service definitions."""

# python deployment/scripts/install_services.py \
#   --config deployment/config/azure.env.example

# then

# python -m py_compile \
#   deployment/scripts/render_services.py \
#   deployment/scripts/install_services.py

# or just
# python -m py_compile deployment/scripts/install_services.py

import argparse
import difflib
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from render_services import load_config, render_template


SERVICE_NAMES = (
    "onenoteai-api",
    "onenoteai-embedding",
    "onenoteai-vision",
)

DEPLOYMENT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = DEPLOYMENT_ROOT / "systemd" / "templates"
SYSTEMD_DIR = Path("/etc/systemd/system")
BACKUP_ROOT = Path("/var/backups/onenoteai/systemd")


def validate_runtime(settings: dict[str, str]) -> None:
    """Verify that the destination server has required runtime files."""
    paths = {
        "Python executable": (
            Path(settings["PYTHON_BACKEND"]) / ".venv/bin/python"
        ),
        "llama-server executable": Path(settings["LLAMA_SERVER"]),
        "Embedding model": Path(settings["EMBEDDING_MODEL_PATH"]),
        "Vision model": Path(settings["VISION_MODEL_PATH"]),
        "Vision projector": Path(settings["VISION_PROJECTOR_PATH"]),
    }

    for description, path in paths.items():
        if not path.is_file():
            raise ValueError(f"{description} not found: {path}")

    for description in ("Python executable", "llama-server executable"):
        path = paths[description]
        if not os.access(path, os.X_OK):
            raise ValueError(f"{description} is not executable: {path}")

    for key in ("PYTHON_BACKEND", "MODEL_ROOT"):
        path = Path(settings[key])
        if not path.is_dir():
            raise ValueError(f"{key} directory not found: {path}")


def prepare_services(settings: dict[str, str]) -> dict[str, str]:
    """Render all service definitions in memory."""
    rendered = {}

    for name in SERVICE_NAMES:
        template_path = TEMPLATE_DIR / f"{name}.service.template"
        template = template_path.read_text(encoding="utf-8")
        rendered[name] = render_template(template, settings)

    return rendered


def show_diff(name: str, old: str, new: str) -> None:
    """Display changes between installed and proposed service definitions."""
    lines = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"installed/{name}.service",
        tofile=f"proposed/{name}.service",
    )
    print("".join(lines), end="")




def install_service_file(target: Path, content: str) -> None:
    """Atomically replace one systemd service definition.

    The temporary file is created in the destination directory,
    ensuring os.replace() operates on the same filesystem.
    """

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.chmod(temporary_path, 0o644)
        os.replace(temporary_path, target)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)









def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install OneNoteAI systemd service definitions"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Install changed files (default is dry run)",
    )
    args = parser.parse_args()

    settings = load_config(args.config)
    rendered = prepare_services(settings)

    changes = {}

    for name, proposed in rendered.items():
        target = SYSTEMD_DIR / f"{name}.service"
        current = target.read_text(encoding="utf-8") if target.exists() else ""

        if current == proposed:
            print(f"UNCHANGED: {name}")
            continue

        changes[name] = (current, proposed)
        print(f"\nCHANGED: {name}")
        show_diff(name, current, proposed)

    if not changes:
        print("\nAll service definitions are already up to date.")
        return

    if not args.apply:
        print("\nDRY RUN: No files were modified.")
        print("Use --apply on the destination server to install changes.")
        return

    if os.geteuid() != 0:
        raise PermissionError("--apply requires root privileges")

    validate_runtime(settings)

    # Check the syntax of every proposed service before installation.
    with tempfile.TemporaryDirectory(prefix="onenoteai-systemd-") as temp_dir:
        temp_path = Path(temp_dir)

        for name, (_, proposed) in changes.items():
            candidate = temp_path / f"{name}.service"
            candidate.write_text(proposed, encoding="utf-8")

            subprocess.run(
                ["systemd-analyze", "verify", str(candidate)],
                check=True,
            )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = BACKUP_ROOT / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)

    for name, (current, _) in changes.items():
        target = SYSTEMD_DIR / f"{name}.service"

        if target.exists():
            shutil.copy2(target, backup_dir / target.name)

    installed = []

    try:
        for name, (_, proposed) in changes.items():
            target = SYSTEMD_DIR / f"{name}.service"

            # Record the target before attempting replacement so that
            # rollback also covers a failure immediately after replacement.
            installed.append(name)
            install_service_file(target, proposed)

        subprocess.run(
            ["systemctl", "daemon-reload"],
            check=True,
        )

    except Exception:
        # Restore previously installed definitions if installation fails.
        for name in installed:
            target = SYSTEMD_DIR / f"{name}.service"
            backup = backup_dir / target.name

            if backup.exists():
                install_service_file(
                target,
                backup.read_text(encoding="utf-8"),
                )
            elif target.exists():
                target.unlink()

        subprocess.run(["systemctl", "daemon-reload"], check=False)
        raise

    print("\nInstallation complete.")
    print(f"Backups: {backup_dir}")
    print("Changed services:", ", ".join(changes))
    print("No running services were restarted.")
    print("Review and restart changed services when appropriate.")


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        raise SystemExit(f"Installation error: {exc}")
