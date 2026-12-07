from pathlib import Path

from ..types import ToolSpec
from .fsutil import HIDDEN_OPTION, PATH_OPTION, limited_lines, walk


LS = ToolSpec("ls", "List the project tree. Directory paths end in /. Depth 1 lists direct children.", {
    "type": "object",
    "properties": {
        "path": PATH_OPTION, "maxDepth": {"type": "integer", "minimum": 0},
        "includeHidden": HIDDEN_OPTION,
        "dirsOnly": {"type": "boolean", "description": "Set true for requests to list only folders or directories."},
    },
    "additionalProperties": False,
})


def list_entries(args: dict, root: Path, path: Path) -> str:
    entries = walk(path, include_hidden=args.get("includeHidden", False), max_depth=args.get("maxDepth"))
    lines = (item.relative_to(root).as_posix() + ("/" if is_dir else "")
             for item, is_dir in entries if is_dir or not args.get("dirsOnly"))
    return limited_lines(lines, 5000, "entries", "(empty)")
