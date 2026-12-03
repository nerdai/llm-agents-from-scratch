"""Unit tests for OpenAIChatCompletionsLLM."""

import json
from importlib.util import find_spec
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from llm_agents_from_scratch.base.llm import BaseLLM
from llm_agents_from_scratch.data_structures import (
    ChatMessage,
    ToolCall,
    ToolCallResult,
)
from llm_agents_from_scratch.errors import MissingExtraError
from llm_agents_from_scratch.llms.openai.errors import (
    DataConversionError,
    StructuredOutputError,
)
from llm_agents_from_scratch.llms.openai_chat_completions import (
    OpenAIChatCompletionsLLM,
)
from llm_agents_from_scratch.llms.openai_chat_completions.utils import (
    chat_completion_message_to_chat_message,
    chat_message_to_chat_completion_message_param,
    tool_to_chat_completion_tool,
)
from llm_agents_from_scratch.tools import SimpleFunctionTool

openai_installed = bool(find_spec("openai"))


def _chat_completion_data(
    content: str | None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the JSON body of a chat completion with a single choice."""
    return {
        "id": "chatcmpl-001",
        "object": "chat.completion",
        "created": 1734567890,
        "model": "fake-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                },
            },
        ],
    }


def _function_tool_call(
    arguments: str,
    id_: str = "call_xyz789",
    name: str = "get_weather",
) -> dict[str, Any]:
    """Build the JSON body of a function tool call."""
    return {
        "id": id_,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _mock_client_with_response(
    mock_async_client_class: MagicMock,
    data: dict[str, Any],
) -> AsyncMock:
    """Make the mocked client's chat.completions.create return `data`."""
    from openai.types.chat import ChatCompletion  # noqa: PLC0415

    mock_instance = MagicMock()
    mock_create = AsyncMock(return_value=ChatCompletion.model_validate(data))
    mock_instance.chat.completions.create = mock_create
    mock_async_client_class.return_value = mock_instance
    return mock_create


def get_weather(
    location: str,
    unit: Literal["celsius", "fahrenheit"],
) -> float:
    """Get the current weather for a location"""
    return 42.0


def test_openai_chat_completions_llm_class() -> None:
    names_of_base_classes = [
        b.__name__ for b in OpenAIChatCompletionsLLM.__mro__
    ]
    assert BaseLLM.__name__ in names_of_base_classes


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@patch("openai.AsyncOpenAI")
def test_init(mock_async_client_class: MagicMock) -> None:
    """Tests init of OpenAIChatCompletionsLLM."""
    mock_instance = MagicMock()
    mock_async_client_class.return_value = mock_instance
    llm = OpenAIChatCompletionsLLM(
        "fake-model",
        api_key="EMPTY",
        base_url="http://localhost:8000/v1",
        max_retries=2,
    )

    assert llm.model == "fake-model"
    assert llm.client == mock_instance
    assert llm.default_request_kwargs == {}
    mock_async_client_class.assert_called_once_with(
        api_key="EMPTY",
        base_url="http://localhost:8000/v1",
        max_retries=2,
    )


@patch("llm_agents_from_scratch.utils.find_spec", return_value=None)
def test_init_raises_without_the_openai_extra(
    mock_find_spec: MagicMock,
) -> None:
    """Without the `openai` package, init names the extra to install."""
    with pytest.raises(MissingExtraError, match="openai"):
        OpenAIChatCompletionsLLM("fake-model")


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_complete(mock_async_client_class: MagicMock) -> None:
    """Test complete method."""
    mock_create = _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data("fake response"),
    )

    llm = OpenAIChatCompletionsLLM("fake-model")

    # act
    result = await llm.complete("fake prompt")

    # assert
    assert result.response == "fake response"
    assert result.prompt == "fake prompt"
    mock_create.assert_awaited_once_with(
        model="fake-model",
        messages=[{"role": "user", "content": "fake prompt"}],
    )


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_complete_with_no_content(
    mock_async_client_class: MagicMock,
) -> None:
    """A reply with null content completes to an empty string."""
    _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data(None),
    )

    llm = OpenAIChatCompletionsLLM("fake-model")

    result = await llm.complete("fake prompt")

    assert result.response == ""


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_default_request_kwargs_applied_by_default(
    mock_async_client_class: MagicMock,
) -> None:
    """Constructor-level request kwargs are sent on every request."""
    mock_create = _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data("fake response"),
    )
    defaults = {"temperature": 0.0, "seed": 42, "max_tokens": 256}

    llm = OpenAIChatCompletionsLLM(
        "fake-model",
        default_request_kwargs=defaults,
    )

    await llm.complete("fake prompt")
    await llm.chat("Some new input.")

    assert mock_create.await_count == 2  # noqa: PLR2004
    for call in mock_create.await_args_list:
        assert call.kwargs["temperature"] == 0.0
        assert call.kwargs["seed"] == 42  # noqa: PLR2004
        assert call.kwargs["max_tokens"] == 256  # noqa: PLR2004
    # the instance keeps its own copy
    defaults["temperature"] = 1.0
    assert llm.default_request_kwargs["temperature"] == 0.0


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_default_request_kwargs_call_kwarg_wins(
    mock_async_client_class: MagicMock,
) -> None:
    """A per-call kwarg overrides the constructor default."""
    mock_create = _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data("fake response"),
    )

    llm = OpenAIChatCompletionsLLM(
        "fake-model",
        default_request_kwargs={"temperature": 0.0, "seed": 42},
    )

    await llm.complete("fake prompt", temperature=0.7)

    mock_create.assert_awaited_once_with(
        model="fake-model",
        messages=[{"role": "user", "content": "fake prompt"}],
        temperature=0.7,
        seed=42,
    )
    # the defaults themselves are left as they were
    assert llm.default_request_kwargs == {"temperature": 0.0, "seed": 42}


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_structured_output(mock_async_client_class: MagicMock) -> None:
    """Test structured_output method."""
    from openai import omit  # noqa: PLC0415
    from openai.lib._parsing._completions import (  # noqa: PLC0415
        parse_chat_completion,
    )
    from openai.types.chat import ChatCompletion  # noqa: PLC0415

    # Structured output type
    class Pet(BaseModel):
        animal: str
        name: str

    # arrange mocks
    mock_instance = MagicMock()
    mock_parse = AsyncMock()
    mock_parse.return_value = parse_chat_completion(
        response_format=Pet,
        input_tools=omit,
        chat_completion=ChatCompletion.model_validate(
            _chat_completion_data('{"animal": "cat", "name": "Whiskers"}'),
        ),
    )
    mock_instance.chat.completions.parse = mock_parse
    mock_async_client_class.return_value = mock_instance

    llm = OpenAIChatCompletionsLLM(
        "fake-model",
        default_request_kwargs={"temperature": 0.0},
    )

    # act
    new_pet = await llm.structured_output("Generate a pet.", mdl=Pet)

    assert isinstance(new_pet, Pet)
    assert new_pet.animal == "cat"
    assert new_pet.name == "Whiskers"
    mock_parse.assert_awaited_once_with(
        model="fake-model",
        messages=[{"role": "user", "content": "Generate a pet."}],
        response_format=Pet,
        temperature=0.0,
    )
    mock_async_client_class.assert_called_once()


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_structured_output_raises_when_nothing_parsed(
    mock_async_client_class: MagicMock,
) -> None:
    """A refusal leaves parsed None; fail loudly instead of None."""

    class Pet(BaseModel):
        animal: str

    mock_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(parsed=None))]
    mock_instance.chat.completions.parse = AsyncMock(
        return_value=mock_response,
    )
    mock_async_client_class.return_value = mock_instance

    llm = OpenAIChatCompletionsLLM("fake-model")

    with pytest.raises(StructuredOutputError, match="No Pet"):
        await llm.structured_output("Generate a pet.", mdl=Pet)


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_chat_with_no_tools(
    mock_async_client_class: MagicMock,
) -> None:
    """Test chat method."""
    from openai import omit  # noqa: PLC0415

    mock_create = _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data("Hello! How can I help you today?"),
    )

    llm = OpenAIChatCompletionsLLM("fake-model")

    # act
    user_message, response_message = await llm.chat("Some new input.")

    # assert
    assert user_message.role == "user"
    assert user_message.content == "Some new input."
    assert response_message.role == "assistant"
    assert response_message.content == "Hello! How can I help you today?"
    assert response_message.tool_calls == []
    mock_create.assert_awaited_once_with(
        model="fake-model",
        messages=[{"role": "user", "content": "Some new input."}],
        tools=omit,  # no tools: the SDK's not-given sentinel
    )
    mock_async_client_class.assert_called_once()


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_chat_with_tool_calls(
    mock_async_client_class: MagicMock,
) -> None:
    """Test chat method with history, tools and a tool call in the reply."""
    mock_create = _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data(
            "Let me check the weather.",
            tool_calls=[
                _function_tool_call(
                    '{"location": "San Francisco", "unit": "celsius"}',
                ),
            ],
        ),
    )

    llm = OpenAIChatCompletionsLLM("fake-model")
    get_weather_tool = SimpleFunctionTool(get_weather)

    # act
    user_message, response_message = await llm.chat(
        "Some new input.",
        chat_history=[
            ChatMessage(role="system", content="You are a helpful assistant."),
            ChatMessage(role="user", content="What is 42 + 0?"),
            ChatMessage(role="assistant", content="42"),
        ],
        tools=[get_weather_tool],
    )

    # assert
    assert user_message.role == "user"
    assert user_message.content == "Some new input."
    assert response_message.role == "assistant"
    # the text is kept alongside the tool call
    assert response_message.content == "Let me check the weather."
    assert response_message.tool_calls == [
        ToolCall(
            id_="call_xyz789",
            tool_name="get_weather",
            arguments={"location": "San Francisco", "unit": "celsius"},
        ),
    ]
    mock_create.assert_awaited_once_with(
        model="fake-model",
        messages=[
            # system messages stay in the list of messages
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 42 + 0?"},
            {"role": "assistant", "content": "42"},
            {"role": "user", "content": "Some new input."},
        ],
        tools=[tool_to_chat_completion_tool(get_weather_tool)],
    )
    mock_async_client_class.assert_called_once()


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_chat_raises_on_invalid_tool_call_arguments(
    mock_async_client_class: MagicMock,
) -> None:
    """Arguments that are not valid JSON fail the call with a clear error."""
    _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data(
            None,
            tool_calls=[_function_tool_call('{"location": "San Franc')],
        ),
    )

    llm = OpenAIChatCompletionsLLM("fake-model")

    with pytest.raises(DataConversionError, match="not valid JSON"):
        await llm.chat("Some new input.")


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_continue_chat_with_tool_results(
    mock_async_client_class: MagicMock,
) -> None:
    """Test continue_chat_with_tool_results method."""
    mock_create = _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data("Thank you for the tool results."),
    )

    llm = OpenAIChatCompletionsLLM("fake-model")
    get_weather_tool = SimpleFunctionTool(get_weather)

    # act
    tool_call = ToolCall(
        tool_name="get_weather",
        arguments={"location": "San Francisco", "unit": "celsius"},
    )
    user_msg = ChatMessage(role="user", content="What's the weather?")
    asst_msg = ChatMessage(
        role="assistant",
        content="",
        tool_calls=[tool_call],
    )
    tool_call_results = [
        ToolCallResult(
            tool_call_id=tool_call.id_,
            content=42.0,
            error=False,
        ),
    ]
    (
        tool_messages,
        response_message,
    ) = await llm.continue_chat_with_tool_results(
        tool_call_results=tool_call_results,
        chat_history=[user_msg, asst_msg],
        tools=[get_weather_tool],
    )

    # assert
    assert tool_messages == [
        ChatMessage.from_tool_call_result(tool_result)
        for tool_result in tool_call_results
    ]
    assert response_message.role == "assistant"
    assert response_message.content == "Thank you for the tool results."
    mock_create.assert_awaited_once_with(
        model="fake-model",
        messages=[
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": tool_call.id_,
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": json.dumps(tool_call.arguments),
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": tool_call.id_,
                "content": tool_call_results[0].model_dump_json(
                    exclude={"tool_call_id"},
                    indent=2,
                ),
            },
        ],
        tools=[tool_to_chat_completion_tool(get_weather_tool)],
    )
    mock_async_client_class.assert_called_once()


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_continue_chat_with_tool_results_and_no_tools(
    mock_async_client_class: MagicMock,
) -> None:
    """Without tools, the SDK's not-given sentinel is sent."""
    from openai import omit  # noqa: PLC0415

    mock_create = _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data("Thank you for the tool results."),
    )

    llm = OpenAIChatCompletionsLLM("fake-model")

    tool_messages, _ = await llm.continue_chat_with_tool_results(
        tool_call_results=[
            ToolCallResult(tool_call_id="call_1", content="Some content"),
        ],
        chat_history=[],
    )

    assert len(tool_messages) == 1
    assert mock_create.await_args.kwargs["tools"] is omit


def test_assistant_message_with_tool_calls_keeps_its_content() -> None:
    """An assistant message keeps its text next to its tool calls."""
    tool_call = ToolCall(tool_name="get_weather", arguments={"location": "SF"})
    chat_message = ChatMessage(
        role="assistant",
        content="Let me check the weather.",
        tool_calls=[tool_call],
    )

    message_param = chat_message_to_chat_completion_message_param(
        chat_message,
    )

    assert message_param == {
        "role": "assistant",
        "content": "Let me check the weather.",
        "tool_calls": [
            {
                "id": tool_call.id_,
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"location": "SF"}',
                },
            },
        ],
    }


def test_tool_message_converts_to_tool_role_with_tool_call_id() -> None:
    """A tool ChatMessage answers the call its ToolCallResult names."""
    tool_call_result = ToolCallResult(
        tool_call_id="call_abc123",
        content="Something went wrong.",
        error=True,
    )

    message_param = chat_message_to_chat_completion_message_param(
        ChatMessage.from_tool_call_result(tool_call_result),
    )

    assert message_param["role"] == "tool"
    assert message_param["tool_call_id"] == "call_abc123"
    assert json.loads(message_param["content"]) == {
        "content": "Something went wrong.",
        "error": True,
    }


def test_chat_message_to_chat_completion_message_param_raises_error() -> None:
    """Tests chat_message_to_chat_completion_message_param raises error.

    This helper should raise error if unable to build a ToolCallResult from
    the content of a ChatMessage with role set to TOOL.
    """
    # invalid chat message
    invalid_chat_message = ChatMessage(
        role="tool",
        content="This should be valid ToolCallResult data.",
    )
    msg = (
        "An error occurred converting a ChatMessage to an "
        "openai.ChatCompletionMessageParam. "
    )

    with pytest.raises(DataConversionError, match=msg):
        chat_message_to_chat_completion_message_param(invalid_chat_message)


def test_tool_to_chat_completion_tool() -> None:
    """Tools nest under `function` and do not opt in to strict mode.

    Strict mode requires `additionalProperties: false` and every property
    in `required`, which the library's schema generators do not emit.
    """
    tool = SimpleFunctionTool(get_weather)

    openai_tool = tool_to_chat_completion_tool(tool)

    assert openai_tool == {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": tool.description,
            "parameters": tool.parameters_json_schema,
        },
    }
    assert "strict" not in openai_tool["function"]


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ('{"location": "SF"}', {"location": "SF"}),
        ("{}", {}),
        # some servers send an empty string for a tool with no parameters
        ("", {}),
    ],
)
def test_chat_completion_message_to_chat_message_parses_arguments(
    arguments: str,
    expected: dict[str, Any],
) -> None:
    from openai.types.chat import ChatCompletionMessage  # noqa: PLC0415

    message = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_function_tool_call(arguments)],
        },
    )

    chat_message = chat_completion_message_to_chat_message(message)

    assert chat_message.role == "assistant"
    assert chat_message.content == ""
    assert chat_message.tool_calls == [
        ToolCall(
            id_="call_xyz789",
            tool_name="get_weather",
            arguments=expected,
        ),
    ]


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ('{"location": "San Franc', "`get_weather` tool call are not valid"),
        ("not json", "`get_weather` tool call are not valid JSON"),
        ('["San Francisco"]', "not a JSON object, got: list"),
        ('"San Francisco"', "not a JSON object, got: str"),
    ],
)
def test_chat_completion_message_to_chat_message_raises_error(
    arguments: str,
    match: str,
) -> None:
    """Arguments that are not a valid JSON object raise, never pass as {}."""
    from openai.types.chat import ChatCompletionMessage  # noqa: PLC0415

    message = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_function_tool_call(arguments)],
        },
    )

    with pytest.raises(DataConversionError, match=match):
        chat_completion_message_to_chat_message(message)


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
def test_chat_completion_message_to_chat_message_skips_custom_tools() -> None:
    """Only function tool calls have a ToolCall equivalent."""
    from openai.types.chat import ChatCompletionMessage  # noqa: PLC0415

    message = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": "Some text.",
            "tool_calls": [
                {
                    "id": "call_custom",
                    "type": "custom",
                    "custom": {"name": "a_custom_tool", "input": "raw text"},
                },
                _function_tool_call("{}"),
            ],
        },
    )

    chat_message = chat_completion_message_to_chat_message(message)

    assert chat_message.content == "Some text."
    assert [tc.id_ for tc in chat_message.tool_calls or []] == ["call_xyz789"]


# params that collide with the ones each method sets itself
_COLLIDING_KWARGS: dict[str, Any] = {
    "model": "another-model",
    "messages": [{"role": "user", "content": "another prompt"}],
    "tools": [{"type": "function", "function": {"name": "another_tool"}}],
    "response_format": {"type": "json_object"},
}


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["defaults", "call"])
@patch("openai.AsyncOpenAI")
async def test_params_set_by_the_methods_win(
    mock_async_client_class: MagicMock,
    source: str,
) -> None:
    """A default or per-call param never collides with a method's own.

    `model`, `messages` and `tools` are set by the methods; passing them
    again must neither raise a duplicate-keyword TypeError nor replace them.
    """
    from openai import omit  # noqa: PLC0415

    mock_create = _mock_client_with_response(
        mock_async_client_class,
        _chat_completion_data("fake response"),
    )
    defaults = _COLLIDING_KWARGS if source == "defaults" else None
    call_kwargs = _COLLIDING_KWARGS if source == "call" else {}
    llm = OpenAIChatCompletionsLLM(
        "fake-model",
        default_request_kwargs=defaults,
    )
    get_weather_tool = SimpleFunctionTool(get_weather)

    # act: `tools` is a parameter of chat and continue_chat_with_tool_results
    chat_kwargs = {k: v for k, v in call_kwargs.items() if k != "tools"}
    await llm.complete("fake prompt", **call_kwargs)
    await llm.chat("Some new input.", **chat_kwargs)
    await llm.chat("Some new input.", tools=[get_weather_tool], **chat_kwargs)
    await llm.continue_chat_with_tool_results(
        tool_call_results=[
            ToolCallResult(tool_call_id="call_1", content="Some content"),
        ],
        chat_history=[],
        **chat_kwargs,
    )

    # assert
    complete_call, chat_call, chat_tools_call, continue_call = (
        call.kwargs for call in mock_create.await_args_list
    )
    for request in (complete_call, chat_call, chat_tools_call, continue_call):
        assert request["model"] == "fake-model"
        # params the method does not set pass through
        assert request["response_format"] == {"type": "json_object"}
    assert complete_call["messages"] == [
        {"role": "user", "content": "fake prompt"},
    ]
    # complete() does not set `tools`, so it passes through there
    assert complete_call["tools"] == _COLLIDING_KWARGS["tools"]
    assert chat_call["messages"] == [
        {"role": "user", "content": "Some new input."},
    ]
    assert chat_call["tools"] is omit
    assert chat_tools_call["tools"] == [
        tool_to_chat_completion_tool(get_weather_tool),
    ]
    assert continue_call["messages"][0]["role"] == "tool"
    assert continue_call["tools"] is omit


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["defaults", "call"])
@patch("openai.AsyncOpenAI")
async def test_structured_output_response_format_wins(
    mock_async_client_class: MagicMock,
    source: str,
) -> None:
    """A default or per-call `response_format` does not replace `mdl`."""

    class Pet(BaseModel):
        animal: str

    mock_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(parsed=Pet(animal="cat"))),
    ]
    mock_parse = AsyncMock(return_value=mock_response)
    mock_instance.chat.completions.parse = mock_parse
    mock_async_client_class.return_value = mock_instance

    llm = OpenAIChatCompletionsLLM(
        "fake-model",
        default_request_kwargs=(
            _COLLIDING_KWARGS if source == "defaults" else None
        ),
    )

    new_pet = await llm.structured_output(
        "Generate a pet.",
        mdl=Pet,
        **(_COLLIDING_KWARGS if source == "call" else {}),
    )

    assert new_pet == Pet(animal="cat")
    mock_parse.assert_awaited_once_with(
        model="fake-model",
        messages=[{"role": "user", "content": "Generate a pet."}],
        response_format=Pet,
        tools=_COLLIDING_KWARGS["tools"],
    )


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "finish_reason", "cause"),
    [
        # a server that ignores the response format and replies in prose
        ("Here is a pet: a cat!", "stop", "ValidationError"),
        # valid JSON that does not fit the schema
        ('{"name": "Whiskers"}', "stop", "ValidationError"),
        ('{"animal": "ca', "length", "LengthFinishReasonError"),
        (None, "content_filter", "ContentFilterFinishReasonError"),
    ],
)
@patch("openai.AsyncOpenAI")
async def test_structured_output_wraps_parse_errors(
    mock_async_client_class: MagicMock,
    content: str | None,
    finish_reason: str,
    cause: str,
) -> None:
    """Errors the SDK's parse helper raises surface as StructuredOutputError."""
    from openai import omit  # noqa: PLC0415
    from openai.lib._parsing._completions import (  # noqa: PLC0415
        parse_chat_completion,
    )
    from openai.types.chat import ChatCompletion  # noqa: PLC0415

    class Pet(BaseModel):
        animal: str

    data = _chat_completion_data(content)
    data["choices"][0]["finish_reason"] = finish_reason

    async def parse(**kwargs: Any) -> Any:
        # the SDK's own parsing, which is what raises in a real call
        return parse_chat_completion(
            response_format=kwargs["response_format"],
            input_tools=omit,
            chat_completion=ChatCompletion.model_validate(data),
        )

    mock_instance = MagicMock()
    mock_instance.chat.completions.parse = parse
    mock_async_client_class.return_value = mock_instance

    llm = OpenAIChatCompletionsLLM("fake-model")

    with pytest.raises(StructuredOutputError, match="No Pet") as exc_info:
        await llm.structured_output("Generate a pet.", mdl=Pet)

    assert type(exc_info.value.__cause__).__name__ == cause
    assert cause in str(exc_info.value)
    # the reply's content stays out of the message
    if content:
        assert content not in str(exc_info.value)


@pytest.mark.skipif(not openai_installed, reason="openai is not installed")
@pytest.mark.asyncio
@patch("openai.AsyncOpenAI")
async def test_no_choices_raises_a_clear_error(
    mock_async_client_class: MagicMock,
) -> None:
    """No choices raises an integration error, not IndexError."""
    from openai.types.chat import ChatCompletion  # noqa: PLC0415

    class Pet(BaseModel):
        animal: str

    data = _chat_completion_data("fake response")
    data["choices"] = []
    _mock_client_with_response(mock_async_client_class, data)
    mock_async_client_class.return_value.chat.completions.parse = AsyncMock(
        return_value=ChatCompletion.model_validate(data),
    )

    llm = OpenAIChatCompletionsLLM("fake-model")

    with pytest.raises(DataConversionError, match="no choices"):
        await llm.complete("fake prompt")
    with pytest.raises(DataConversionError, match="no choices"):
        await llm.chat("Some new input.")
    with pytest.raises(DataConversionError, match="no choices"):
        await llm.continue_chat_with_tool_results(
            tool_call_results=[
                ToolCallResult(tool_call_id="call_1", content="Some content"),
            ],
            chat_history=[],
        )
    with pytest.raises(StructuredOutputError, match="no choices"):
        await llm.structured_output("Generate a pet.", mdl=Pet)
