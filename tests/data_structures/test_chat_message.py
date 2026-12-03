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


def test_reasoning_defaults_to_none() -> None:
    """Existing constructions don't set `reasoning`, so it is None."""
    msg = ChatMessage(role="assistant", content="42")

    assert msg.reasoning is None
    assert "reasoning" not in msg.model_fields_set


def test_reasoning_can_be_set() -> None:
    """`reasoning` holds a reasoning model's thinking text."""
    msg = ChatMessage(
        role="assistant",
        content="42",
        reasoning="6 times 7 is 42.",
    )

    assert msg.reasoning == "6 times 7 is 42."
    assert msg.content == "42"
    assert msg.tool_calls is None


def test_reasoning_round_trips_through_serialisation() -> None:
    """`reasoning` survives a dump and validate, as JSON and as a dict."""
    tool_call = ToolCall(tool_name="a fake tool", arguments={"arg1": 1})
    msg = ChatMessage(
        role="assistant",
        content="",
        tool_calls=[tool_call],
        reasoning="I should call the tool.",
    )

    from_json = ChatMessage.model_validate_json(msg.model_dump_json())
    from_dict = ChatMessage.model_validate(msg.model_dump())

    assert from_json == msg
    assert from_dict == msg
    assert from_json.reasoning == "I should call the tool."


def test_unset_reasoning_round_trips_as_none() -> None:
    """An unset `reasoning` is dumped as None and read back as None."""
    msg = ChatMessage(role="user", content="hello")

    assert msg.model_dump()["reasoning"] is None
    assert ChatMessage.model_validate_json(msg.model_dump_json()) == msg


def test_message_without_reasoning_key_validates() -> None:
    """Data written before the field existed still validates."""
    msg = ChatMessage.model_validate({"role": "user", "content": "hello"})

    assert msg == ChatMessage(role="user", content="hello")
    assert msg.reasoning is None


def test_reasoning_is_left_out_of_repr() -> None:
    """Printing a message shows the same text as before the field existed."""
    expected = (
        "role=<ChatRole.ASSISTANT: 'assistant'> content='10' tool_calls=None"
    )
    unset = ChatMessage(role="assistant", content="10")
    with_reasoning = ChatMessage(
        role="assistant",
        content="10",
        reasoning="5 plus 5 is 10.",
    )

    assert str(unset) == expected
    assert str(with_reasoning) == expected
    assert "reasoning" not in repr(unset)
    assert "reasoning" not in repr(with_reasoning)


def test_from_tool_call_result_leaves_reasoning_unset() -> None:
    """A tool message built from a tool call result has no reasoning."""
    tool_call_result = ToolCallResult(
        tool_call_id="111",
        content="Some content",
        error=False,
    )

    converted = ChatMessage.from_tool_call_result(tool_call_result)

    assert converted.role == ChatRole.TOOL
    assert converted.reasoning is None
    assert converted.content == tool_call_result.model_dump_json(indent=4)
