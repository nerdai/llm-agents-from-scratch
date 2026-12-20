"""Converters for the Gemini Interactions API."""

from typing import TYPE_CHECKING, Any, Mapping

from pydantic import Field, ValidationError

from llm_agents_from_scratch.base.tool import Tool
from llm_agents_from_scratch.data_structures.llm import ChatMessage, ChatRole
from llm_agents_from_scratch.data_structures.tool import (
    ToolCall,
    ToolCallResult,
)

from .errors import DataConversionError

if TYPE_CHECKING:  # pragma: no cover
    from google.genai.interactions import Interaction


class GeminiChatMessage(ChatMessage):
    """A ChatMessage that remembers the response steps it was built from.

    One Interactions API response is a list of steps: `thought` steps,
    `function_call` steps and a `model_output` step. Used statelessly
    (`store=False`), the API requires the model's steps to be sent back
    exactly as they were received, `thought` steps and their signatures
    included, ahead of the function results that answer them.
    `ChatMessage` only keeps the text and the tool calls, so this subclass
    carries the original steps alongside them for
    `chat_message_to_gemini_steps` to replay verbatim.

    Attributes:
        raw_steps (list[Any]): The `steps` of the
            ~google.genai.interactions.Interaction this message was
            converted from.
    """

    raw_steps: list[Any] = Field(default_factory=list)


def interaction_to_chat_message(
    interaction: "Interaction",
) -> GeminiChatMessage:
    """Convert a ~google.genai.interactions.Interaction to a GeminiChatMessage.

    The text of every `model_output` step is concatenated into `content`;
    every `function_call` step becomes a `ToolCall`. Every step, including
    the `thought` and built-in tool kinds that have no ChatMessage
    equivalent, is kept on `raw_steps` so the turn can be replayed
    unchanged.
    """
    steps = list(interaction.steps or [])
    content = "".join(
        part.text
        for step in steps
        if step.type == "model_output"
        for part in step.content or []
        if part.type == "text"
    )
    tool_calls = [
        ToolCall(
            id_=step.id,
            tool_name=step.name,
            arguments=step.arguments,
        )
        for step in steps
        if step.type == "function_call"
    ]
    return GeminiChatMessage(
        role=ChatRole.ASSISTANT,
        content=content,
        tool_calls=tool_calls,
        raw_steps=steps,
    )


def _text_step(step_type: str, text: str) -> dict[str, Any]:
    """Build a `user_input` or `model_output` step holding one text part."""
    return {"type": step_type, "content": [{"type": "text", "text": text}]}


def chat_message_to_function_result_step(
    chat_message: ChatMessage,
    tool_names: Mapping[str, str],
) -> dict[str, Any]:
    """Convert a `tool` ChatMessage to a `function_result` step.

    The Interactions API has no tool role: a result is a `function_result`
    step whose `call_id` is the `id` of the `function_call` step it
    answers. The API also rejects a result that does not name its
    function, and a `ToolCallResult` only holds the call's id, so the name
    is looked up in `tool_names`.

    Args:
        chat_message (ChatMessage): The `tool` message to convert.
        tool_names (Mapping[str, str]): Tool name by tool call id, for the
            tool calls made earlier in the conversation.

    Raises:
        DataConversionError: If the message's content is not a serialized
            `ToolCallResult`, or it answers a tool call that is not in
            `tool_names`.
    """
    try:
        tool_call_result = ToolCallResult.model_validate_json(
            chat_message.content,
        )
    except ValidationError as e:
        msg = (
            "An error occurred converting a ChatMessage to a Gemini "
            "function_result step. Unable to build ToolCallResult "
            f"from ChatMessage: {str(e)}"
        )
        raise DataConversionError(msg) from e
    call_id = tool_call_result.tool_call_id
    if call_id not in tool_names:
        raise DataConversionError(
            "An error occurred converting a ChatMessage to a Gemini "
            f"function_result step. No tool call with id {call_id!r} "
            "precedes this result in the chat history.",
        )
    return {
        "type": "function_result",
        "call_id": call_id,
        "name": tool_names[call_id],
        "result": tool_call_result.model_dump_json(
            exclude={"tool_call_id"},
            indent=2,
        ),
        "is_error": tool_call_result.error,
    }


def chat_message_to_gemini_steps(
    chat_message: ChatMessage,
    tool_names: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Convert a ChatMessage to the Interactions API steps it stands for.

    - a `GeminiChatMessage` replays its original response steps verbatim,
      so `thought` steps and their signatures survive the round trip the
      API requires
    - other assistant messages become a `model_output` step (when there is
      text) followed by one `function_call` step per tool call
    - `tool` messages become a `function_result` step (see
      `chat_message_to_function_result_step`)
    - everything else becomes a `user_input` step

    Args:
        chat_message (ChatMessage): The message to convert.
        tool_names (Mapping[str, str] | None, optional): Tool name by tool
            call id, needed to convert a `tool` message. Defaults to None.
    """
    if isinstance(chat_message, GeminiChatMessage) and chat_message.raw_steps:
        return [
            step.model_dump(by_alias=True, exclude_none=True)
            for step in chat_message.raw_steps
        ]

    if chat_message.role == ChatRole.TOOL:
        return [
            chat_message_to_function_result_step(
                chat_message,
                tool_names or {},
            ),
        ]

    if chat_message.role == ChatRole.ASSISTANT:
        steps: list[dict[str, Any]] = []
        if chat_message.content:
            steps.append(_text_step("model_output", chat_message.content))
        steps.extend(
            {
                "type": "function_call",
                "id": tool_call.id_,
                "name": tool_call.tool_name,
                "arguments": tool_call.arguments,
            }
            for tool_call in chat_message.tool_calls or []
        )
        return steps

    return [_text_step("user_input", chat_message.content)]


def tool_to_gemini_tool(tool: Tool) -> dict[str, Any]:
    """Convert a BaseTool or AsyncBaseTool to an Interactions API function.

    Args:
        tool (Tool): The base tool to convert.

    Returns:
        dict[str, Any]: The function declaration.
    """
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters_json_schema,
    }
