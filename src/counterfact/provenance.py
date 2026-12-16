"""What produced a result: code version, environment and configuration."""

from __future__ import annotations

import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10, cwd=Path(__file__).parent
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def provenance(config: Any = None) -> dict[str, Any]:
    """A record to store next to every result, so it can be traced to the exact code."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "counterfact": version("counterfact"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: version(p) for p in ("numpy", "torch", "scikit-learn", "econml", "polars")},
        "config": config.model_dump(mode="json") if hasattr(config, "model_dump") else config,
    }
