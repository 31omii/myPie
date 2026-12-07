import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from threading import Event, Thread
from typing import BinaryIO

from ..types import ToolCall, ToolResult, ToolSpec
from ._process_group import process_group


DEFAULT_TIMEOUT = 30
MAX_LINES = 2000
MAX_BYTES = 50 * 1024

BASH = ToolSpec(
    name="bash",
    description="Propose a Bash command to run in the project directory. The user reviews each command. "
                "Returns combined stdout and stderr, plus exit status.",
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The exact foreground Bash command"},
            "timeout": {"type": "number", "exclusiveMinimum": 0, "description": "Seconds (default 30)"},
        },
        "required": ["command"],
        "additionalProperties": False,
    },
)


def find_bash() -> Path:
    if os.name == "nt":
        # Use Git's MSYS executable directly so its Unix utilities are beside it.
        roots = [Path(os.environ[v]) / "Git" for v in ("ProgramFiles", "ProgramFiles(x86)") if os.environ.get(v)]
        if os.environ.get("LOCALAPPDATA"):
            roots.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Git")
        git = shutil.which("git")
        if git:
            roots.append(Path(git).resolve().parents[1])
        for root in roots:
            candidate = root / "usr" / "bin" / "bash.exe"
            if candidate.is_file():
                return candidate
        raise FileNotFoundError("Git Bash was not found. Install Git for Windows or add its git.exe to PATH.")
    executable = shutil.which("bash")
    if executable:
        return Path(executable)
    raise FileNotFoundError("Bash was not found on PATH.")


def confirm_command(command: str, root: Path, timeout: float) -> bool:
    if not sys.stdin.isatty():
        return False
    # Indent every command line and show terminal control characters as escapes.
    def visible(line: str) -> str:
        return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in line)

    print(f"Bash in {visible(str(root))} (timeout {timeout:g}s)", file=sys.stderr)
    for line in command.split("\n"):
        print(f"    {visible(line)}", file=sys.stderr)
    print("Run this command and send its output to the model? [y/N] ", end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip().lower() in {"y", "yes"}


def output_tail(raw: bytes, truncated: bool) -> str:
    if truncated:
        raw = raw.lstrip(bytes(range(0x80, 0xC0)))  # drop an incomplete leading UTF-8 character
    lines = raw.splitlines(keepends=True)
    tail = b"".join(lines[-MAX_LINES:]).decode("utf-8", errors="replace")
    if truncated or len(lines) > MAX_LINES:
        return "[output truncated; showing tail]\n" + tail
    return tail


class Capture:
    def __init__(self):
        self.tail = bytearray()
        self.truncated = False

    def drain(self, pipe: BinaryIO, stop: Event) -> None:
        while not stop.is_set():
            if os.name != "nt":
                # Detached Unix processes can keep the pipe open after Bash exits.
                import select
                if not select.select([pipe], [], [], 0.1)[0]:
                    continue
            chunk = os.read(pipe.fileno(), 32 * 1024)
            if not chunk:
                return
            self.tail.extend(chunk)
            if len(self.tail) > MAX_BYTES:
                del self.tail[:-MAX_BYTES]
                self.truncated = True


def run_bash(command: str, root: Path, timeout: float) -> tuple[str, bool]:
    bash = find_bash()
    env = os.environ.copy()
    env.pop("BASH_ENV", None)
    if os.name == "nt":
        env["PATH"] = str(bash.parent) + os.pathsep + env.get("PATH", "")

    # The outer shell waits until Python has grouped it before starting the
    # reviewed command. Pass the command as one argument, preserving its quoting.
    gate = 'IFS= read -r && exec "$BASH" --noprofile --norc -c "$1" </dev/null'
    capture = Capture()
    with subprocess.Popen(
        [str(bash), "--noprofile", "--norc", "-c", gate, "mypie", command],
        cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=os.name != "nt",
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    ) as child:
        stop = Event()
        reader = Thread(target=capture.drain, args=(child.stdout, stop))
        reader.start()
        timed_out = False
        try:
            with process_group(child):
                child.stdin.write(b"\n")
                child.stdin.close()
                try:
                    child.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
            reader.join(timeout=1)
            stop.set()
            reader.join()
    tail = output_tail(bytes(capture.tail), capture.truncated)
    status = f"[exit code: {child.returncode}]"
    if timed_out:
        status = f"[timed out after {timeout:g}s]\n{status}"
    separator = "\n" if tail and not tail.endswith("\n") else ""
    return tail + separator + status, timed_out or child.returncode != 0


def execute_bash(call: ToolCall, root: Path) -> ToolResult:
    try:
        args = json.loads(call.arguments)
        if not isinstance(args, dict) or set(args) - {"command", "timeout"}:
            raise ValueError("bash expects command and optional timeout")
        command = args.get("command")
        if not isinstance(command, str) or not command.strip() or "\x00" in command:
            raise ValueError("command must be a non-empty string without NUL characters")
        timeout = args.get("timeout", DEFAULT_TIMEOUT)
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive, finite number of seconds")
        if not confirm_command(command, root, timeout):
            return ToolResult(call.id, "Command not approved in the terminal. Do not retry it.", is_error=True)
        content, failed = run_bash(command, root, timeout)
        return ToolResult(call.id, content, is_error=failed)
    except json.JSONDecodeError as error:
        return ToolResult(call.id, f"Invalid command arguments at line {error.lineno}, column {error.colno}. "
                                   "Nothing ran. Send the command again as valid JSON.", is_error=True)
    except (OSError, ValueError, OverflowError) as error:
        return ToolResult(call.id, f"Bash error: {error}", is_error=True)
