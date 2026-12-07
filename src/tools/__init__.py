import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..types import ToolCall, ToolResult, ToolSpec
from .bash import BASH, execute_bash
from .find import FIND, find_paths
from .fsutil import ignored, workspace_path
from .grep import GREP, search_text
from .ls import LS, list_entries
from .read import READ, execute_read
from .stat import STAT, inspect_path


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    execute: Callable[[ToolCall, Path], ToolResult]


def navigation_tool(spec: ToolSpec, operation: Callable[[dict, Path, Path], str]) -> Tool:
    fields = spec.parameters["properties"]
    types = {"string": str, "boolean": bool, "integer": int}

    def execute(call: ToolCall, root: Path) -> ToolResult:
        try:
            args = json.loads(call.arguments)
            if not isinstance(args, dict) or args.keys() - fields.keys():
                raise ValueError(f"Expected arguments from {', '.join(fields)}")
            for key in spec.parameters.get("required", ()):
                if key not in args:
                    raise ValueError(f"Missing argument: {key}")
            for key, value in args.items():
                field = fields[key]
                if type(value) is not types[field["type"]]:
                    raise ValueError(f"{key} must be of type {field['type']}")
                if "minimum" in field and value < field["minimum"]:
                    raise ValueError(f"{key} must be at least {field['minimum']}")
                if "enum" in field and value not in field["enum"]:
                    raise ValueError(f"{key} must be one of {field['enum']}")
            root = root.resolve()
            path = workspace_path(root, args.get("path", "."))
            if any(ignored(part) for part in path.relative_to(root).parts):
                raise ValueError("This path is excluded from project navigation")
            if not path.exists():
                raise ValueError("The requested path does not exist")
            return ToolResult(call.id, operation(args, root, path))
        except (OSError, ValueError, RuntimeError, re.error, OverflowError) as error:
            return ToolResult(call.id, f"{spec.name} error: {error}", is_error=True)

    return Tool(spec, execute)


TOOLS = {
    READ.name: Tool(READ, execute_read), BASH.name: Tool(BASH, execute_bash),
    LS.name: navigation_tool(LS, list_entries), FIND.name: navigation_tool(FIND, find_paths),
    GREP.name: navigation_tool(GREP, search_text), STAT.name: navigation_tool(STAT, inspect_path),
}
