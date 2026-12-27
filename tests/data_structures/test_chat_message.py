from unittest.mock import MagicMock, patch

from llm_agents_from_scratch.data_structures import (
    ChatMessage,
    ChatRole,
    ToolCall,
    ToolCallResult,
)


@patch("llm_agents_from_scratch.data_structures.tool.uuid")
def test_tool_call_result_to_chat_message(mock_uuid: MagicMock) -> None:
    """Test conversion of tool call result to an ChatMessage."""
    mock_uuid.uuid4.return_value = "111"
    tool_call = ToolCall(
        tool_name="a fake tool",
        arguments={"arg1": 1},
    )
    tool_call_result = ToolCallResult(
        tool_call_id=tool_call.id_,
        content="Some content",
        error=False,
    )

    converted = ChatMessage.from_tool_call_result(tool_call_result)

    assert converted.role == "tool"
    assert converted.content == tool_call_result.model_dump_json(indent=4)


def test_chat_message_with_tool_calls_json_round_trip() -> None:
    """Tests a ChatMessage with tool calls survives a JSON round trip."""
    message = ChatMessage(
        role=ChatRole.ASSISTANT,
        content="Calling a tool.",
        tool_calls=[
            ToolCall(tool_name="add", arguments={"a": 1, "b": [2, 3]}),
            ToolCall(tool_name="echo", arguments={"text": "💬 héllo"}),
        ],
    )

    restored = ChatMessage.model_validate_json(message.model_dump_json())

    assert restored == message
    assert restored.role is ChatRole.ASSISTANT
    assert restored.tool_calls is not None
    assert [tc.id_ for tc in restored.tool_calls] == [
        tc.id_ for tc in message.tool_calls or []
    ]


def test_chat_message_has_no_custom_model_config() -> None:
    """Tests ChatMessage does not allow arbitrary types."""
    assert "arbitrary_types_allowed" not in ChatMessage.model_config
