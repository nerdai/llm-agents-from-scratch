"""Data Structures for LLMs."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Self

from .tool import ToolCall, ToolCallResult


class ChatRole(str, Enum):
    """Roles for chat messages."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class ChatMessage(BaseModel):
    """The chat message data model.

    Attributes:
        role: The role of the message.
        content: The content of the message.
        tool_calls: Tool calls associated with the message.
        reasoning: The thinking text a reasoning model returned alongside
            its reply, if any. Defaults to None. Left out of the message's
            `repr()`/`str()`, so printing a message shows the same text as
            before. NOTE not included in the book.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    role: ChatRole
    content: str
    tool_calls: list[ToolCall] | None = None
    # not included in the book
    reasoning: str | None = Field(default=None, repr=False)

    @classmethod
    def from_tool_call_result(cls, tool_call_result: ToolCallResult) -> Self:
        """Create a ChatMessage from a ToolCallResult."""
        return cls(
            role=ChatRole.TOOL,
            content=tool_call_result.model_dump_json(indent=4),
        )


class CompleteResult(BaseModel):
    """The llm completion result data model.

    Attributes:
        response: The completion response provided by the LLM.
        prompt: The input prompt.
    """

    response: str
    prompt: str
