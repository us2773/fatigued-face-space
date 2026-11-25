"""Explicitly adopt the latest experiment map into the source checkout."""

import os
import tempfile
from pathlib import Path

import click
import yaml
from kedro.framework.session import KedroSession

from fatigued_face_space.common.selected_features import validate_selected_features


def load_candidate(project_path: Path, env: str) -> tuple[dict, str]:
    with KedroSession.create(project_path=project_path, env=env) as session:
        context = session.load_context()
        dataset = context.catalog["selected_features_map"]
        version = dataset.resolve_load_version()
        config = dataset.load()
        source = context.config_loader["catalog"]["selected_features_map"]["filepath"]
    validate_selected_features(config)
    return config, f"{source} (version: {version})"


def adopt_filter(project_path: Path, env: str) -> None:
    """Validate before prompting, and replace the checkout file atomically."""
    target = project_path / "src/fatigued_face_space/common/selected_features_map.yaml"
    if not target.parent.is_dir() or not (project_path / ".git").exists():
        raise click.ClickException("Run set filter from the ffspace source checkout")
    try:
        config, source = load_candidate(project_path, env)
        selected = validate_selected_features(config)
    except Exception as exc:
        raise click.ClickException(f"Cannot adopt selection: {exc}") from exc
    click.echo(f"Source: {source}")
    click.echo(f"Features: {len(selected)}")
    click.echo(f"Destination: {target}")
    click.confirm("Overwrite the adopted feature map?", default=False, abort=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent,
            prefix=".selected_features_", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(0o644)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    click.echo("Adopted. Rebuild the Kedro image before using this map in Docker.")
