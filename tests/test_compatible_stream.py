import json
import unittest

import httpx
from openai import OpenAI

from src.providers.openai_compat import OpenAICompatProvider
from src.types import Done, UserMessage


class CompatibleStreamTests(unittest.TestCase):
    def test_fragmented_tool_call_with_generic_finish_reason(self):
        def respond(request):
            payload = json.loads(request.content)
            self.assertTrue(payload["stream"])
            self.assertNotIn("max_completion_tokens", payload)
            fragments = [
                {"index": 0, "function": {"name": "read", "arguments": '{"path":'}},
                {"index": 0, "function": {"arguments": '"note.txt"}'}},
            ]
            chunks = [{"choices": [{"index": 0, "delta": {"tool_calls": [fragment]}}]}
                      for fragment in fragments]
            chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            body = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=body + "data: [DONE]\n\n")

        with OpenAI(api_key="offline", http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
            events = list(OpenAICompatProvider(client).reply([UserMessage("Read note.txt")], "test", stream=True))
        self.assertEqual(len(events), 1)
        event, = events
        assert isinstance(event, Done)
        message = event.message
        self.assertEqual(message.stop_reason, "tool_use")
        call, = message.tool_calls
        self.assertEqual((call.id, call.name, json.loads(call.arguments)), ("call_0", "read", {"path": "note.txt"}))
