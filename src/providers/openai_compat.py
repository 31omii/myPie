from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from ..types import AssistantMessage, Done, Message, TextDelta, ToolCall, ToolResult, ToolSpec, Usage


def chat_messages(messages: Sequence[Message], system: str | None) -> list[ChatCompletionMessageParam]:
    chat = [{"role": "system", "content": system}] if system else []
    for message in messages:
        if isinstance(message, ToolResult):
            chat.append({"role": "tool", "tool_call_id": message.call_id, "content": message.content})
        elif isinstance(message, AssistantMessage) and message.tool_calls:
            turn = {"role": "assistant", "content": message.content or None, "tool_calls": [
                {"id": call.id, "type": "function",
                 "function": {"name": call.name, "arguments": call.arguments}}
                for call in message.tool_calls
            ]}
            if message.reasoning:
                turn["reasoning"] = message.reasoning
            chat.append(turn)
        else:
            chat.append({"role": message.role, "content": message.content})
    return chat


@dataclass
class PartialCall:
    id: str = ""
    name: str = ""
    arguments: str = ""


class ResponseText:
    """Keep raw gpt-oss message framing out of the terminal and tool history."""

    MARKERS = ("</questionary<|message|>", "<|channel|>analysis<|message|>",
               "<|channel|>final<|message|>", "<|channel|>commentary<|message|>")
    MAX_MARKER_LENGTH = max(map(len, MARKERS))

    def __init__(self, model: str):
        self.enabled = model.split("/")[-1].startswith("gpt-oss-")
        self.pending = ""

    def feed(self, fragment: str) -> str:
        if not self.enabled:
            return fragment
        text = self.pending + fragment
        if any(marker in text for marker in self.MARKERS):
            raise ValueError("The model returned a raw message delimiter in its answer. Retry the request.")
        # Hold only a suffix that could become a delimiter in the next chunk.
        start = text.find("<", -self.MAX_MARKER_LENGTH)
        while start >= 0:
            if any(marker.startswith(text[start:]) for marker in self.MARKERS):
                self.pending = text[start:]
                return text[:start]
            start = text.find("<", start + 1)
        self.pending = ""
        return text


class OpenAICompatProvider:
    def __init__(self, client: OpenAI):
        self.client = client

    def reply(
        self, messages: Sequence[Message], model: str, *, stream: bool, system: str | None = None,
        tools: Sequence[ToolSpec] = (), allow_tool_calls: bool = True, max_tokens: int | None = None,
    ) -> Iterator[TextDelta | Done]:
        visible = ResponseText(model)
        options = {"model": model, "messages": chat_messages(messages, system)}
        if max_tokens is not None:
            options["max_completion_tokens"] = max_tokens
        if tools:
            options["tools"] = [{"type": "function", "function": asdict(tool)} for tool in tools]
            if not allow_tool_calls:
                options["tool_choice"] = "none"

        if stream:
            parts: list[str] = []
            reason = None
            tokens = None
            pending: dict[int, PartialCall] = {}
            reasoning_parts: list[str] = []
            with self.client.chat.completions.create(
                stream=True, stream_options={"include_usage": True}, **options,
            ) as response:
                for chunk in response:
                    # The final usage chunk can have an empty choices list.
                    if chunk.usage is not None:
                        tokens = chunk.usage
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if reasoning := getattr(choice.delta, "reasoning", None):
                        reasoning_parts.append(reasoning)
                    for fragment in choice.delta.tool_calls or ():
                        call = pending.setdefault(fragment.index, PartialCall())
                        if fragment.id:
                            call.id = fragment.id
                        if fragment.function:
                            call.name += fragment.function.name or ""
                            call.arguments += fragment.function.arguments or ""
                    if choice.delta.content:
                        piece = visible.feed(choice.delta.content)
                        if piece:
                            parts.append(piece)
                            yield TextDelta(piece)
                    if choice.finish_reason:
                        reason = choice.finish_reason
            if visible.pending:
                parts.append(visible.pending)
                yield TextDelta(visible.pending)
            text = "".join(parts)
            calls = tuple(ToolCall(c.id or f"call_{index}", c.name, c.arguments)
                          for index, c in sorted(pending.items()))
            reasoning = "".join(reasoning_parts) or None
        else:
            final = self.client.chat.completions.create(**options)
            if not final.choices:
                raise ValueError("The provider returned an empty choices list.")
            choice = final.choices[0]
            text = choice.message.content or ""
            visible.feed(text)
            tokens = final.usage
            reason = choice.finish_reason
            calls = tuple(
                ToolCall(call.id, call.function.name, call.function.arguments)
                for call in choice.message.tool_calls or () if call.type == "function"
            )
            reasoning = getattr(choice.message, "reasoning", None)
            yield TextDelta(text)

        if not reason:
            raise ValueError("The provider reply ended without a finish reason.")
        if calls and reason == "stop":
            reason = "tool_calls"
        usage = Usage(tokens.prompt_tokens, tokens.completion_tokens) if tokens else None
        yield Done(AssistantMessage(text, usage, reason, calls, reasoning))
