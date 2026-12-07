import os
import re
import stat
from collections.abc import Iterable, Iterator
from pathlib import Path


IGNORED = {".git", "node_modules", "dist", "build", ".next", "coverage", ".venv", "__pycache__"}
MAX_OUTPUT_BYTES = 64 * 1024
PATH_OPTION = {"type": "string", "description": "Project-relative path (default '.')"}
HIDDEN_OPTION = {"type": "boolean", "description": "Include dotfiles and dot-directories"}
GLOB_OPTION = {"type": "string", "description": "Path glob relative to the search directory, e.g. **/*.py"}


def credential_file(name: str) -> bool:
    name = name.casefold().rstrip(" .")
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def workspace_path(root: Path, value: str) -> Path:
    relative = Path(value)
    if not value.strip() or relative.anchor or ":" in value or relative.is_reserved():
        raise ValueError("A relative project path is required")
    root = root.resolve()
    candidate = root / relative
    target = candidate.resolve()
    if not target.is_relative_to(root):
        raise ValueError("The path is outside the working directory")
    if credential_file(candidate.name) or credential_file(target.name):
        raise ValueError("Environment credential files are excluded")
    return target


def ignored(name: str) -> bool:
    name = name.casefold()
    return name in IGNORED or name.endswith(".egg-info")


def walk(directory: Path, *, include_hidden: bool = False,
         max_depth: int | None = None) -> Iterator[tuple[Path, bool]]:
    if not directory.is_dir():
        raise ValueError("Expected a directory")
    if max_depth == 0:
        return

    def children(folder: Path):
        with os.scandir(folder) as entries:
            return iter(sorted(entries, key=lambda entry: (entry.name.casefold(), entry.name)))

    stack = [children(directory)]
    while stack:
        entry = next(stack[-1], None)
        if entry is None:
            stack.pop()
            continue
        name = entry.name
        if ignored(name) or credential_file(name) or (name.startswith(".") and not include_hidden):
            continue
        try:
            info = entry.stat(follow_symlinks=False)
            if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                continue
            is_dir = stat.S_ISDIR(info.st_mode)
            if not is_dir and not stat.S_ISREG(info.st_mode):
                continue
            path = Path(entry.path)
            yield path, is_dir
            if is_dir and (max_depth is None or len(stack) < max_depth):
                stack.append(children(path))
        except (FileNotFoundError, PermissionError):
            continue


def glob_regex(pattern: str) -> re.Pattern:
    replacements = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
    pieces = re.split(r"(\*\*/|\*\*|\*|\?)", pattern.replace("\\", "/"))
    return re.compile("".join(replacements.get(piece, re.escape(piece)) for piece in pieces))


def limited_lines(lines: Iterable[str], limit: int, unit: str, empty: str) -> str:
    result = []
    size = 0
    for line in lines:
        if len(result) == limit:
            result.append(f"[truncated at {limit} {unit}]")
            break
        encoded = line.encode("utf-8", errors="replace")
        remaining = MAX_OUTPUT_BYTES - size
        if len(encoded) + 1 > remaining:
            if remaining > 1:
                result.append(encoded[:remaining - 1].decode("utf-8", errors="ignore"))
            result.append("[truncated at 64 KiB of output]")
            break
        result.append(line)
        size += len(encoded) + 1
    return "\n".join(result) if result else empty
