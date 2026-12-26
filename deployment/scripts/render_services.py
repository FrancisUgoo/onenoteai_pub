#!/usr/bin/env python3
"""Render and validate OneNoteAI systemd service templates."""

# You can also use the simpler equivalent:
# python deployment/scripts/render_services.py \
#   --config deployment/config/azure.env.example \
#   --output /tmp/onenoteai-rendered

import argparse
import re
from pathlib import Path

REQUIRED_KEYS = {
    "SERVICE_USER",
    "SERVICE_GROUP",
    "APP_ROOT",
    "PYTHON_BACKEND",
    "MODEL_ROOT",
    "LLAMA_SERVER",
    "EMBEDDING_MODEL_PATH",
    "VISION_MODEL_PATH",
    "VISION_PROJECTOR_PATH",
    "API_PORT",
    "EMBEDDING_PORT",
    "VISION_PORT",
}

PLACEHOLDER_PATTERN = re.compile(r"\{\{([A-Z_]+)\}\}")
SAFE_VALUE_PATTERN = re.compile(r"^[A-Za-z0-9_./:@+-]+$")


def load_config(config_path: Path) -> dict[str, str]:
    """Read KEY=VALUE settings from a configuration file."""
    if not config_path.is_file():
        raise ValueError(f"Configuration file not found: {config_path}")

    settings = {}

    for line_number, raw_line in enumerate(
        config_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        if "=" not in line:
            raise ValueError(f"Invalid configuration line {line_number}")

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if key not in REQUIRED_KEYS:
            raise ValueError(f"Unknown configuration key: {key}")

        if key in settings:
            raise ValueError(f"Duplicate configuration key: {key}")

        if not value or not SAFE_VALUE_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid value for {key}")

        settings[key] = value

    missing = REQUIRED_KEYS - settings.keys()

    if missing:
        raise ValueError(
            "Missing required settings: " + ", ".join(sorted(missing))
        )

    ports = [
        int(settings[key])
        for key in ("API_PORT", "EMBEDDING_PORT", "VISION_PORT")
        if settings[key].isdigit()
    ]

    if len(ports) != 3 or any(not 1 <= port <= 65535 for port in ports):
        raise ValueError("Ports must be integers between 1 and 65535")

    if len(set(ports)) != 3:
        raise ValueError("API, embedding, and vision ports must be different")

    for key in (
        "APP_ROOT",
        "PYTHON_BACKEND",
        "MODEL_ROOT",
        "LLAMA_SERVER",
        "EMBEDDING_MODEL_PATH",
        "VISION_MODEL_PATH",
        "VISION_PROJECTOR_PATH",
    ):
        if not Path(settings[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path")

    return settings


def render_template(template: str, settings: dict[str, str]) -> str:
    """Replace every template placeholder with its configured value."""

    def replace(match: re.Match) -> str:
        key = match.group(1)

        if key not in settings:
            raise ValueError(f"Unknown template placeholder: {key}")

        return settings[key]

    rendered = PLACEHOLDER_PATTERN.sub(replace, template)

    if "{{" in rendered or "}}" in rendered:
        raise ValueError("Unresolved or malformed template placeholder")

    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render OneNoteAI systemd service templates"
    )

    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()

    settings = load_config(args.config)

    deployment_root = Path(__file__).resolve().parents[1]
    templates_dir = deployment_root / "systemd" / "templates"

    service_names = (
        "onenoteai-api",
        "onenoteai-embedding",
        "onenoteai-vision",
    )

    rendered_services = {}

    for service_name in service_names:
        template_path = (
            templates_dir / f"{service_name}.service.template"
        )

        template = template_path.read_text(encoding="utf-8")
        rendered_services[service_name] = render_template(
            template, settings
        )

    args.output.mkdir(parents=True, exist_ok=True)

    for service_name, content in rendered_services.items():
        output_path = args.output / f"{service_name}.service"
        output_path.write_text(content, encoding="utf-8")
        print(f"Generated: {output_path}")

    print("All three systemd service files rendered successfully.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Deployment configuration error: {exc}")