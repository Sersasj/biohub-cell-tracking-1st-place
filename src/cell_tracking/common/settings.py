"""Default I/O paths from the release's SETTINGS.json.

Every entry point fills each path argument left unset on the command line from a template
such as ``"{WORK_DIR}/soon/fold{fold}"``. Keys come from SETTINGS.json; ``{fold}`` and other
parsed arguments are also available. Relative settings resolve against the release root.
"""

import json
from pathlib import Path

from cell_tracking.common.paths import package_root


def settings_root():
    """Release root: the working directory (or a parent) holding SETTINGS.json, else this source tree."""
    for directory in (Path.cwd(), *Path.cwd().parents):
        if (directory / "SETTINGS.json").is_file() and (directory / "pyproject.toml").is_file():
            return directory
    return package_root(Path(__file__).resolve().parents[3] / "pyproject.toml")


def load_settings():
    root = settings_root()
    raw = json.loads((root / "SETTINGS.json").read_text())
    return {key: str((root / value).resolve()) for key, value in raw.items()}


def fill_paths(args, **templates):
    """Set each unset ``args`` attribute named in ``templates`` from SETTINGS.json."""
    settings = load_settings()
    for name, template in templates.items():
        if template is not None and getattr(args, name, None) is None:
            setattr(args, name, template.format(**settings, **vars(args)))
    return args
