"""Central definition of filesystem locations used by OptiLength 2D.

All paths are resolved relative to the project root so the application can be
started from any working directory.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = PROJECT_ROOT / "config"
STORAGE_DIR: Path = PROJECT_ROOT / "storage"

SETTINGS_FILE: Path = CONFIG_DIR / "settings.json"
MEASUREMENT_CONFIG_FILE: Path = CONFIG_DIR / "measurement_config.json"


def resolve(path_like: str | Path) -> Path:
    """Resolve a (possibly relative) path against the project root."""
    path = Path(path_like)
    return path if path.is_absolute() else PROJECT_ROOT / path


def ensure_dir(path_like: str | Path) -> Path:
    """Create a directory (and parents) if missing and return its resolved path."""
    path = resolve(path_like)
    path.mkdir(parents=True, exist_ok=True)
    return path
