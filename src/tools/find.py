import re
from pathlib import Path

from ..types import ToolSpec
from .fsutil import GLOB_OPTION, HIDDEN_OPTION, PATH_OPTION, glob_regex, limited_lines, walk


FIND = ToolSpec("find", "Find paths by filename substring, glob or path regex. Supplied filters are combined.", {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Case-insensitive filename substring"},
        "glob": GLOB_OPTION, "regex": {"type": "string", "description": "Regex on the search-relative path"},
        "path": PATH_OPTION, "type": {"type": "string", "enum": ["file", "dir"]},
        "includeHidden": HIDDEN_OPTION,
    },
    "additionalProperties": False,
})


def find_paths(args: dict, root: Path, path: Path) -> str:
    if not any(args.get(key) for key in ("name", "glob", "regex")):
        raise ValueError("Provide at least one of name, glob or regex")
    name = args.get("name", "").casefold()
    glob = glob_regex(args["glob"]) if args.get("glob") else None
    regex = re.compile(args["regex"]) if args.get("regex") else None

    def matches():
        for item, is_dir in walk(path, include_hidden=args.get("includeHidden", False)):
            kind = "dir" if is_dir else "file"
            if args.get("type", kind) != kind or name not in item.name.casefold():
                continue
            relative = item.relative_to(path).as_posix()
            if glob and not glob.fullmatch(relative):
                continue
            if regex and not regex.search(relative):
                continue
            yield item.relative_to(root).as_posix() + ("/" if is_dir else "")

    return limited_lines(matches(), 2000, "results", "(no matches)")
