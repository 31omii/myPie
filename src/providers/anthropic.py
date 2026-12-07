from collections.abc import Iterator, Sequence
import json
from itertools import groupby

from anthropic import Anthropic
from anthropic.types import MessageParam

from ..types import AssistantMessage, Done, Message, TextDelta, ToolCall, ToolResult, ToolSpec, Usage


def native_messages(messages: Sequence[Message]) -> list[MessageParam]:
    chat = []
    for is_result, group in groupby(messages, key=lambda m: isinstance(m, ToolResult)):
        if is_result:
            blocks = [{"type": "tool_result", "tool_use_id": result.call_id,
                       "content": result.content, "is_error": result.is_error} for result in group]
            chat.append({"role": "user", "content": blocks})
            continue
        for message in group:
            if isinstance(message, AssistantMessage) and message.tool_calls:
                blocks = [{"type": "text", "text": message.content}] if message.content else []
                blocks.extend({"type": "tool_use", "id": c.id, "name": c.name,
                               "input": json.loads(c.arguments)} for c in message.tool_calls)
                chat.append({"role": "assistant", "content": blocks})
            else:
                chat.append({"role": message.role, "content": message.content})
    return chat


class AnthropicProvider:
    def __init__(self, client: Anthropic):
        self.client = client

    def reply(
        self, messages: Sequence[Message], model: str, *, stream: bool, system: str | None = None,
        tools: Sequence[ToolSpec] = (), allow_tool_calls: bool = True, max_tokens: int | None = None,
    ) -> Iterator[TextDelta | Done]:
        options = {"model": model, "messages": native_messages(messages), "max_tokens": 4096 if max_tokens is None else max_tokens}
        if system:
            options["system"] = system
        if tools:
            options["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                                for t in tools]
            if not allow_tool_calls:
                options["tool_choice"] = {"type": "none"}
        if stream:
            with self.client.messages.stream(**options) as response:
                finished = False
                for event in response:
                    if event.type == "text":
                        yield TextDelta(event.text)
                    elif event.type == "message_stop":
                        finished = True
                if not finished:
                    raise ValueError("Anthropic stream ended before message_stop.")
                final = response.get_final_message()
        else:
            final = self.client.messages.create(**options)

        if not final.stop_reason:
            raise ValueError("Anthropic reply ended without a stop reason.")
        text = "".join(block.text for block in final.content if block.type == "text")
        if not stream:
            yield TextDelta(text)
        usage = Usage(final.usage.input_tokens, final.usage.output_tokens)
        calls = tuple(ToolCall(b.id, b.name, json.dumps(b.input)) for b in final.content if b.type == "tool_use")
        yield Done(AssistantMessage(text, usage, final.stop_reason, calls))
