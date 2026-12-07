from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ..tools import Tool
from ..types import AssistantMessage, Done, Message, Provider, TextDelta, ToolCall, ToolResult


DEFAULT_MAX_TURNS = 20


@dataclass(frozen=True)
class ToolStart:
    call: ToolCall


@dataclass(frozen=True)
class ToolEnd:
    call: ToolCall
    result: ToolResult


@dataclass(frozen=True)
class MessageAdded:
    message: Message


AgentEvent = TextDelta | Done | ToolStart | ToolEnd | MessageAdded


def run_agent(
    provider: Provider, model: str, messages: list[Message], *,
    tools: Mapping[str, Tool], root: Path, stream: bool,
    on_event: Callable[[AgentEvent], None], system: str | None = None,
    max_turns: int = DEFAULT_MAX_TURNS, max_tokens: int | None = None,
) -> AssistantMessage:
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1.")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be at least 1.")
    specs = [tool.spec for tool in tools.values()]

    def record(message: Message) -> None:
        messages.append(message)
        on_event(MessageAdded(message))

    for turn in range(1, max_turns + 1):
        for event in provider.reply(messages, model, stream=stream, system=system, tools=specs,
                                    max_tokens=max_tokens):
            if isinstance(event, Done):
                final = event.message
                break
            on_event(event)
        else:
            raise ValueError("The provider ended the reply without a completed message.")

        if final.stop_reason == "length":
            on_event(Done(final))
            raise ValueError(
                f"Turn {turn} is incomplete: the provider reported a length limit "
                "for this reply. Request a smaller step or adjust --max-tokens."
            )
        calls = final.tool_calls
        if final.stop_reason == "tool_use":
            ids = {call.id for call in calls}
            if not calls or len(ids) != len(calls) or any(not c.id or not c.name for c in calls):
                raise ValueError("The provider returned missing or duplicate tool call information.")
            if turn == max_turns:
                # Report the turn, keeping unanswered calls out of reusable history.
                on_event(Done(final))
                raise ValueError(f"Reached the limit of {max_turns} model turns with pending tool calls.")
        elif calls:
            raise ValueError("The model did not finish its tool request.")

        record(final)
        on_event(Done(final))
        if not calls:
            return final

        for call in calls:
            on_event(ToolStart(call))
            tool = tools.get(call.name)
            if tool is None:
                result = ToolResult(call.id, f"Unknown tool: {call.name}", is_error=True)
            else:
                try:
                    result = tool.execute(call, root)
                except Exception as error:
                    # A failed tool is evidence the model can use on its next turn.
                    result = ToolResult(call.id, f"Tool error: {error}", is_error=True)
            on_event(ToolEnd(call, result))
            record(result)
