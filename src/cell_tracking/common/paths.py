from pathlib import Path
import tomllib


def package_root(config_path):
    """Locate the release root containing the supplied stage configuration."""
    directory = Path(config_path).resolve().parent
    for candidate in (directory, *directory.parents):
        project = candidate / "pyproject.toml"
        if project.is_file():
            metadata = tomllib.loads(project.read_text())
            if metadata.get("project", {}).get("name") == "cell-tracking":
                return candidate
    raise FileNotFoundError(f"configuration is outside a cell-tracking release: {config_path}")
