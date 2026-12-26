"""Tests for the OneNoteAI systemd service renderer."""
# python -m pytest deployment/tests/ -v
# Also run PYTHONPATH=backend/python python -m pytest \
#  backend/python/tests/ deployment/tests/ -v

import importlib.util
from pathlib import Path

import pytest


# Locate the renderer without requiring deployment to be
# installed as a Python package.
DEPLOYMENT_ROOT = Path(__file__).resolve().parents[1]
RENDERER_PATH = DEPLOYMENT_ROOT / "scripts" / "render_services.py"
EXAMPLE_CONFIG = DEPLOYMENT_ROOT / "config" / "azure.env.example"

spec = importlib.util.spec_from_file_location(
    "render_services", RENDERER_PATH
)

renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


@pytest.fixture
def valid_config(tmp_path):
    """Create an isolated copy of the real Azure example configuration."""
    content = EXAMPLE_CONFIG.read_text(encoding="utf-8")
    config_path = tmp_path / "deployment.env"
    config_path.write_text(content, encoding="utf-8")
    return config_path


def test_valid_configuration(valid_config):
    settings = renderer.load_config(valid_config)

    assert settings["SERVICE_USER"] == "azureuser"
    assert settings["API_PORT"] == "8002"
    assert settings["EMBEDDING_PORT"] == "8081"
    assert settings["VISION_PORT"] == "8080"
    assert set(settings) == renderer.REQUIRED_KEYS


def test_missing_required_setting(valid_config):
    content = valid_config.read_text(encoding="utf-8")

    content = "\n".join(
        line for line in content.splitlines()
        if not line.startswith("SERVICE_USER=")
    )

    valid_config.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required settings"):
        renderer.load_config(valid_config)


def test_duplicate_setting(valid_config):
    with valid_config.open("a", encoding="utf-8") as file:
        file.write("\nAPI_PORT=9000\n")

    with pytest.raises(ValueError, match="Duplicate configuration key"):
        renderer.load_config(valid_config)


@pytest.mark.parametrize(
    "invalid_port",
    ["0", "65536", "-1", "abc", "8002.5"],
)
def test_invalid_port(valid_config, invalid_port):
    content = valid_config.read_text(encoding="utf-8")
    content = content.replace("API_PORT=8002", f"API_PORT={invalid_port}")
    valid_config.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Ports must be integers"):
        renderer.load_config(valid_config)


def test_duplicate_ports(valid_config):
    content = valid_config.read_text(encoding="utf-8")
    content = content.replace("VISION_PORT=8080", "VISION_PORT=8081")
    valid_config.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="ports must be different"):
        renderer.load_config(valid_config)


def test_relative_model_path(valid_config):
    content = valid_config.read_text(encoding="utf-8")
    content = content.replace(
        "MODEL_ROOT=/home/azureuser/healtrics-ai",
        "MODEL_ROOT=relative/models",
    )

    valid_config.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="must be an absolute path"):
        renderer.load_config(valid_config)


def test_unknown_configuration_key(valid_config):
    with valid_config.open("a", encoding="utf-8") as file:
        file.write("\nUNSUPPORTED_SETTING=value\n")

    with pytest.raises(ValueError, match="Unknown configuration key"):
        renderer.load_config(valid_config)


def test_placeholder_replacement():
    settings = {
        "SERVICE_USER": "azureuser",
        "MODEL_ROOT": "/srv/models",
    }

    template = (
        "User={{SERVICE_USER}}\n"
        "WorkingDirectory={{MODEL_ROOT}}\n"
    )

    result = renderer.render_template(template, settings)

    assert result == (
        "User=azureuser\n"
        "WorkingDirectory=/srv/models\n"
    )

    assert "{{" not in result


def test_unknown_placeholder():
    template = "User={{UNKNOWN_USER}}"

    with pytest.raises(ValueError, match="Unknown template placeholder"):
        renderer.render_template(template, {"SERVICE_USER": "azureuser"})


def test_malformed_placeholder():
    template = "User={{SERVICE_USER}"

    with pytest.raises(ValueError, match="Unresolved or malformed"):
        renderer.render_template(template, {"SERVICE_USER": "azureuser"})


def test_all_service_templates_render(valid_config):
    """Verify every real service template renders successfully."""
    settings = renderer.load_config(valid_config)

    templates_dir = DEPLOYMENT_ROOT / "systemd" / "templates"

    for service in (
        "onenoteai-api",
        "onenoteai-embedding",
        "onenoteai-vision",
    ):
        template_path = templates_dir / f"{service}.service.template"
        template = template_path.read_text(encoding="utf-8")

        rendered = renderer.render_template(template, settings)

        assert "[Unit]" in rendered
        assert "[Service]" in rendered
        assert "[Install]" in rendered
        assert "ExecStart=" in rendered
        assert "{{" not in rendered
        assert "}}" not in rendered
