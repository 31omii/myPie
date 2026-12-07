import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import main as cli
from src.types import AssistantMessage, Done, TextDelta, ToolCall, Usage


class OutputTests(unittest.TestCase):
    footer = "\n\n  openrouter ... model-for-test ... "

    def invoke(self, turns, root=None):
        out, err = io.StringIO(), io.StringIO()
        with (patch.object(sys, "argv", ["mypie", "-p", "hello", "--model", "model-for-test"]),
              patch.object(cli, "open_provider") as provider, patch.object(cli, "load_dotenv"),
              patch.object(Path, "cwd", return_value=root or Path.cwd()),
              redirect_stdout(out), redirect_stderr(err)):
            provider.return_value.__enter__.return_value.reply.side_effect = turns(out)
            status = cli.main()
        return status, out.getvalue(), err.getvalue()

    def test_text_is_printed_as_it_arrives(self):
        def turns(out):
            def reply():
                yield TextDelta("First\n")
                self.assertEqual(out.getvalue(), "First\n")
                yield TextDelta("Second")
                yield Done(AssistantMessage("First\nSecond", Usage(7, 3), "stop"))
            yield reply()

        expected = "First\nSecond" + self.footer + "7 ... 3 ... stop\n"
        self.assertEqual(self.invoke(turns), (0, expected, ""))

    def test_tool_turn_then_final_answer(self):
        def turns(out):
            read = ToolCall("r1", "read", '{"path":"note.txt"}')
            yield [Done(AssistantMessage("", Usage(12, 4), "tool_calls", (read,)))]
            yield [TextDelta("blue"), Done(AssistantMessage("blue", Usage(20, 1), "end_turn"))]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "note.txt").write_text("blue\n", encoding="utf-8")
            result = self.invoke(turns, root)
        expected = (self.footer + "12 ... 4 ... toolUse\n\n read\n\n 2\nblue"
                    + self.footer + "20 ... 1 ... stop\n")
        self.assertEqual(result, (0, expected, ""))

    def test_tool_error_and_missing_usage(self):
        def turns(out):
            call = ToolCall("r1", "unknown", "{}")
            yield [Done(AssistantMessage("", None, "tool_calls", (call,)))]
            yield [Done(AssistantMessage("", None, "max_tokens"))]

        status, text, error = self.invoke(turns)
        self.assertEqual(status, 1)
        counts = self.footer + "0 ... 0 ... "
        self.assertEqual(text, counts + "toolUse\n\n unknown\n\n Unknown tool: unknown\n" + counts + "length\n")
        self.assertIn("incomplete", error)
