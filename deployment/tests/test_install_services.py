"""Tests for the OneNoteAI systemd service installer."""
#python -m pytest deployment/tests/test_install_services.py -v

# then

# PYTHONPATH=backend/python python -m pytest \
#   backend/python/tests/ deployment/tests/ -v

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


DEPLOYMENT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = DEPLOYMENT_ROOT / "scripts"
EXAMPLE_CONFIG = DEPLOYMENT_ROOT / "config" / "azure.env.example"

# The installer imports render_services.py from the same directory.
sys.path.insert(0, str(SCRIPTS_DIR))

spec = importlib.util.spec_from_file_location(
    "install_services",
    SCRIPTS_DIR / "install_services.py",
)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


@pytest.fixture
def environment(tmp_path, monkeypatch):
    """Provide isolated directories instead of real systemd paths."""

    systemd_dir = tmp_path / "systemd"
    backup_dir = tmp_path / "backups"

    systemd_dir.mkdir()

    monkeypatch.setattr(installer, "SYSTEMD_DIR", systemd_dir)
    monkeypatch.setattr(installer, "BACKUP_ROOT", backup_dir)

    settings = installer.load_config(EXAMPLE_CONFIG)
    rendered = installer.prepare_services(settings)

    return {
        "systemd": systemd_dir,
        "backups": backup_dir,
        "settings": settings,
        "rendered": rendered,
    }


def run_installer(monkeypatch, apply=False):
    """Invoke the installer with a controlled argument list."""

    args = [
        "install_services.py",
        "--config",
        str(EXAMPLE_CONFIG),
    ]

    if apply:
        args.append("--apply")

    monkeypatch.setattr(sys, "argv", args)
    installer.main()


def test_dry_run_does_not_modify_files(
    environment, monkeypatch, capsys
):
    """A preview must never install service files."""

    run_installer(monkeypatch)

    output = capsys.readouterr().out

    assert "DRY RUN" in output
    assert "CHANGED: onenoteai-api" in output
    assert list(environment["systemd"].iterdir()) == []
    assert not environment["backups"].exists()


def test_unchanged_services_are_skipped(
    environment, monkeypatch, capsys
):
    """Identical installed services must not be rewritten."""

    for name, content in environment["rendered"].items():
        target = environment["systemd"] / f"{name}.service"
        target.write_text(content, encoding="utf-8")

    run_installer(monkeypatch)

    output = capsys.readouterr().out

    assert "UNCHANGED: onenoteai-api" in output
    assert "UNCHANGED: onenoteai-embedding" in output
    assert "UNCHANGED: onenoteai-vision" in output
    assert "already up to date" in output
    assert not environment["backups"].exists()


def test_missing_runtime_file_is_rejected(
    environment, monkeypatch, tmp_path
):
    """Deployment must reject a missing llama-server executable."""

    settings = dict(environment["settings"])

    # Create a temporary fake Python executable.
    backend_dir = tmp_path / "backend"
    python_executable = backend_dir / ".venv" / "bin" / "python"

    python_executable.parent.mkdir(parents=True)
    python_executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python_executable.chmod(0o755)

    # Point the configuration to our temporary Python environment.
    settings["PYTHON_BACKEND"] = str(backend_dir)

    # Deliberately reference a llama-server executable that does not exist.
    settings["LLAMA_SERVER"] = str(tmp_path / "missing-llama-server")

    with pytest.raises(
        ValueError,
        match="llama-server executable not found",
    ):
        installer.validate_runtime(settings)


def test_successful_installation_creates_backups(
    environment, monkeypatch
):
    """Changed services should install with previous versions backed up."""

    old_content = "[Unit]\nDescription=Old API\n"

    api_file = environment["systemd"] / "onenoteai-api.service"
    api_file.write_text(old_content, encoding="utf-8")

    monkeypatch.setattr(installer.os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        installer,
        "validate_runtime",
        lambda settings: None,
    )

    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(installer.subprocess, "run", fake_run)

    run_installer(monkeypatch, apply=True)

    for name, content in environment["rendered"].items():
        target = environment["systemd"] / f"{name}.service"
        assert target.read_text(encoding="utf-8") == content

    backups = list(
        environment["backups"].rglob("onenoteai-api.service")
    )

    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == old_content

    assert ["systemctl", "daemon-reload"] in commands


def test_failed_reload_restores_previous_files(
    environment, monkeypatch
):
    """A failed daemon reload must restore previous definitions."""

    old_content = "[Unit]\nDescription=Original API\n"

    api_file = environment["systemd"] / "onenoteai-api.service"
    api_file.write_text(old_content, encoding="utf-8")

    monkeypatch.setattr(installer.os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        installer,
        "validate_runtime",
        lambda settings: None,
    )

    reload_calls = []

    def fake_run(command, **kwargs):
        if command[:2] == ["systemctl", "daemon-reload"]:
            reload_calls.append(command)

            if len(reload_calls) == 1:
                raise subprocess.CalledProcessError(
                    1, command
                )

        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(installer.subprocess, "run", fake_run)

    with pytest.raises(subprocess.CalledProcessError):
        run_installer(monkeypatch, apply=True)

    # Existing service restored.
    assert api_file.read_text(encoding="utf-8") == old_content

    # Newly introduced services removed during rollback.
    for name in ("onenoteai-embedding", "onenoteai-vision"):
        target = environment["systemd"] / f"{name}.service"
        assert not target.exists()

    # First reload failed; second reload attempted recovery.
    assert len(reload_calls) == 2
