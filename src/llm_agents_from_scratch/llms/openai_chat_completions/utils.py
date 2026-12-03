"""Converters for the OpenAI Chat Completions API."""

import json
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from llm_agents_from_scratch.base.tool import Tool
from llm_agents_from_scratch.data_structures.llm import ChatMessage, ChatRole
from llm_agents_from_scratch.data_structures.tool import (
    ToolCall,
    ToolCallResult,
)
from llm_agents_from_scratch.llms.openai.errors import DataConversionError

# Type-only imports: the converters below build plain dicts (the SDK's
# param types are TypedDicts), so nothing here needs `openai` at runtime.
if TYPE_CHECKING:  # pragma: no cover
    from openai.types.chat import (
        ChatCompletion,
        ChatCompletionAssistantMessageParam,
        ChatCompletionFunctionToolParam,
        ChatCompletionMessage,
        ChatCompletionMessageFunctionToolCallParam,
        ChatCompletionMessageParam,
        ChatCompletionToolMessageParam,
    )


def _parse_tool_call_arguments(
    tool_name: str,
    arguments: str,
) -> dict[str, Any]:
    """Parse the JSON-encoded arguments of a tool call.

    Args:
        tool_name (str): The name of the called tool, for the error message.
        arguments (str): The arguments as the model wrote them. An empty
            string, which some servers send for a tool that takes no
            parameters, is read as no arguments.

    Returns:
        dict[str, Any]: The parsed arguments.

    Raises:
        DataConversionError: If the arguments are not valid JSON, or are
            valid JSON but not an object.
    """
    if not arguments.strip():
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as e:
        msg = (
            "An error occurred converting an openai.ChatCompletionMessage "
            f"to a ChatMessage. The arguments of the `{tool_name}` tool call "
            f"are not valid JSON: {str(e)}"
        )
        raise DataConversionError(msg) from e
    if not isinstance(parsed, dict):
        msg = (
            "An error occurred converting an openai.ChatCompletionMessage "
            f"to a ChatMessage. The arguments of the `{tool_name}` tool call "
            f"are not a JSON object, got: {type(parsed).__name__}"
        )
        raise DataConversionError(msg)
    return parsed


def first_choice_message(
    chat_completion: "ChatCompletion",
) -> "ChatCompletionMessage":
    """Get the message of the first choice of an ~openai.ChatCompletion.

    Raises:
        DataConversionError: If the server returned no choices, so there is
            no message to convert.
    """
    if not chat_completion.choices:
        msg = (
            "An error occurred converting an openai.ChatCompletion. "
            "The response has no choices."
        )
        raise DataConversionError(msg)
    return chat_completion.choices[0].message


def chat_completion_message_to_chat_message(
    message: "ChatCompletionMessage",
) -> ChatMessage:
    """Convert an ~openai.ChatCompletionMessage to a ChatMessage.

    The text content is kept alongside any tool calls. Only function tool
    calls are converted; other kinds have no ChatMessage equivalent.

    Raises:
        DataConversionError: If the arguments of a tool call are not a valid
            JSON object.
    """
    tool_calls = [
        ToolCall(
            id_=tool_call.id,
            tool_name=tool_call.function.name,
            arguments=_parse_tool_call_arguments(
                tool_call.function.name,
                tool_call.function.arguments,
            ),
        )
        for tool_call in message.tool_calls or []
        if tool_call.type == "function"
    ]
    return ChatMessage(
        role=ChatRole.ASSISTANT,
        content=message.content or "",
        tool_calls=tool_calls,
    )


def chat_message_to_chat_completion_message_param(
    chat_message: ChatMessage,
) -> "ChatCompletionMessageParam":
    """Convert a ChatMessage to an ~openai.ChatCompletionMessageParam.

    - `tool` messages become a `role: "tool"` message that answers the
      tool call named by the serialized `ToolCallResult`
    - assistant messages carrying tool calls keep their text content (if
      any) next to the `tool_calls`
    - everything else maps 1:1 to a plain text message

    Raises:
        DataConversionError: If a `tool` message's content is not a
            serialized `ToolCallResult`.
    """
    # tool call results
    if chat_message.role == ChatRole.TOOL:
        try:
            tool_call_result = ToolCallResult.model_validate_json(
                chat_message.content,
            )
        except ValidationError as e:
            msg = (
                "An error occurred converting a ChatMessage to an "
                "openai.ChatCompletionMessageParam. Unable to build "
                f"ToolCallResult from ChatMessage: {str(e)}"
            )
            raise DataConversionError(msg) from e
        tool_message: ChatCompletionToolMessageParam = {
            "role": "tool",
            "tool_call_id": tool_call_result.tool_call_id,
            "content": tool_call_result.model_dump_json(
                exclude={"tool_call_id"},
                indent=2,
            ),
        }
        return tool_message

    # tool call requests
    if chat_message.tool_calls:
        function_tool_calls: list[ChatCompletionMessageFunctionToolCallParam]
        function_tool_calls = [
            {
                "id": tool_call.id_,
                "type": "function",
                "function": {
                    "name": tool_call.tool_name,
                    "arguments": json.dumps(tool_call.arguments),
                },
            }
            for tool_call in chat_message.tool_calls
        ]
        assistant_message: ChatCompletionAssistantMessageParam = {
            "role": "assistant",
            "tool_calls": function_tool_calls,
        }
        # `content` is optional next to `tool_calls`: leave it out rather
        # than send an empty string
        if chat_message.content:
            assistant_message["content"] = chat_message.content
        return assistant_message

    message: dict[str, str] = {
        "role": chat_message.role.value,
        "content": chat_message.content,
    }
    # the tool role was handled above, so this is user/assistant/system
    return message  # type: ignore[return-value]


def tool_to_chat_completion_tool(
    tool: Tool,
) -> "ChatCompletionFunctionToolParam":
    """Convert a BaseTool or AsyncBaseTool to a Chat Completions tool.

    Args:
        tool (Tool): The base tool to convert.

    Returns:
        ~openai.ChatCompletionFunctionToolParam: The converted tool.
    """
    # `strict` is left out, so tools are not strict: strict mode requires
    # `additionalProperties: false` on every object and every property
    # listed in `required`, which neither schema generator in this library
    # emits.
    openai_tool: ChatCompletionFunctionToolParam = {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters_json_schema,
        },
    }
    return openai_tool
