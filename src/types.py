from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass(frozen=True)
class UserMessage:
    content: str
    role: Literal["user"] = field(default="user", init=False)


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON, potentially assembled from several streaming chunks


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class AssistantMessage:
    content: str
    usage: Usage | None
    raw_stop_reason: str
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning: str | None = field(default=None, repr=False)
    role: Literal["assistant"] = field(default="assistant", init=False)

    @property
    def stop_reason(self) -> str:
        return {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
                "tool_calls": "tool_use"}.get(
            self.raw_stop_reason, self.raw_stop_reason
        )


Message = UserMessage | AssistantMessage | ToolResult


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Done:
    message: AssistantMessage


class Provider(Protocol):
    def reply(
        self, messages: Sequence[Message], model: str, *, stream: bool, system: str | None = None,
        tools: Sequence[ToolSpec] = (), allow_tool_calls: bool = True, max_tokens: int | None = None,
    ) -> Iterator[TextDelta | Done]:
        """Yield new text for display, then one completed assistant message."""
        ...
