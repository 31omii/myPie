import os
import stat
from datetime import datetime, timezone
from pathlib import Path

from ..types import ToolSpec


STAT = ToolSpec("stat", "Inspect type, size in bytes, timestamps and permissions for one project path.", {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Project-relative path to inspect"}},
    "required": ["path"], "additionalProperties": False,
})


def timestamp(seconds: float | None) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat() if seconds is not None else "unavailable"


def inspect_path(args: dict, root: Path, path: Path) -> str:
    info = path.stat()
    kind = "directory" if stat.S_ISDIR(info.st_mode) else "file" if stat.S_ISREG(info.st_mode) else "other"
    birth = getattr(info, "st_birthtime", info.st_ctime if os.name == "nt" else None)
    return "\n".join([
        f"path: {path.relative_to(root).as_posix()}", f"type: {kind}", f"size: {info.st_size} bytes",
        f"created: {timestamp(birth)}", f"modified: {timestamp(info.st_mtime)}",
        f"accessed: {timestamp(info.st_atime)}", f"mode: {stat.S_IMODE(info.st_mode):03o}",
    ])
