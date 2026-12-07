import json
from pathlib import Path

from ..types import ToolCall, ToolResult, ToolSpec
from .fsutil import workspace_path


READ = ToolSpec(
    name="read",
    description="Read a UTF-8 text file relative to the current working directory.",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Relative path to the file"}},
        "required": ["path"],
        "additionalProperties": False,
    },
)

MAX_BYTES = 64 * 1024


def execute_read(call: ToolCall, root: Path) -> ToolResult:
    try:
        if call.name != READ.name:
            raise ValueError(f"Unknown tool: {call.name}")
        args = json.loads(call.arguments)
        if not isinstance(args, dict) or set(args) != {"path"} or not isinstance(args["path"], str):
            raise ValueError("read expects one string argument named path")
        file = workspace_path(root, args["path"])
        if not file.is_file():
            raise ValueError("The requested path is missing or is not a regular file")
        with file.open("rb") as source:
            data = source.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("File exceeds the 64 KiB read limit")
        if b"\x00" in data:
            raise ValueError("The file contains binary data")
        return ToolResult(call.id, data.decode("utf-8-sig"))
    except (OSError, ValueError, RuntimeError) as error:
        return ToolResult(call.id, f"Read error: {error}", is_error=True)
