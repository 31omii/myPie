import re
from pathlib import Path

from ..types import ToolSpec
from .fsutil import GLOB_OPTION, PATH_OPTION, glob_regex, limited_lines, walk


MAX_FILE_BYTES = 5 * 1024 * 1024
GREP = ToolSpec("grep", "Search UTF-8 text by regex. Return project-relative path:line:text for each match.", {
    "type": "object",
    "properties": {
        "pattern": {"type": "string", "description": "Regular expression to match on each line"},
        "path": PATH_OPTION, "glob": GLOB_OPTION, "ignoreCase": {"type": "boolean"},
        "maxMatches": {"type": "integer", "minimum": 1, "description": "Default 500"},
    },
    "required": ["pattern"], "additionalProperties": False,
})


def search_text(args: dict, root: Path, path: Path) -> str:
    pattern = re.compile(args["pattern"], re.IGNORECASE if args.get("ignoreCase") else 0)
    glob = glob_regex(args["glob"]) if args.get("glob") else None
    single = path.is_file()
    entries = [(path, False)] if single else walk(path)
    base = path.parent if single else path

    def matches():
        for file, is_dir in entries:
            if is_dir or (glob and not glob.fullmatch(file.relative_to(base).as_posix())):
                continue
            try:
                if file.stat().st_size > MAX_FILE_BYTES:
                    continue
                with file.open("rb") as source:
                    data = source.read(MAX_FILE_BYTES + 1)
                if len(data) > MAX_FILE_BYTES or b"\0" in data:
                    continue
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                continue
            except (OSError, ValueError):
                if single:
                    raise
                continue
            relative = file.relative_to(root).as_posix()
            for number, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    yield f"{relative}:{number}:{line}"

    return limited_lines(matches(), args.get("maxMatches", 500), "matches", "(no matches)")
