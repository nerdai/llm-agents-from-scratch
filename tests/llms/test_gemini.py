"""Unit tests for GeminiLLM."""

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
from llm_agents_from_scratch.llms.gemini import GeminiLLM
from llm_agents_from_scratch.llms.gemini.errors import (
    DataConversionError,
    StructuredOutputError,
)
from llm_agents_from_scratch.llms.gemini.utils import (
    GeminiChatMessage,
    chat_message_to_function_result_step,
    chat_message_to_gemini_steps,
    interaction_to_chat_message,
    tool_to_gemini_tool,
)
from llm_agents_from_scratch.tools import SimpleFunctionTool

try:
    gemini_installed = bool(find_spec("google.genai"))
except ModuleNotFoundError:
    gemini_installed = False

skip_if_no_gemini = pytest.mark.skipif(
    not gemini_installed,
    reason="google-genai not installed",
)

SYSTEM = ChatMessage(role="system", content="You are a helpful assistant.")
MODEL = "gemini-helium"


def _interaction(*steps: dict[str, Any], status: str = "completed") -> Any:
    """Build a real ~google.genai.interactions.Interaction from step dicts."""
    from google.genai.interactions import Interaction  # noqa: PLC0415

    return Interaction.model_validate(
        {"id": "int_123", "status": status, "steps": list(steps)},
    )


def _output(text: str) -> dict[str, Any]:
    return {"type": "model_output", "content": [{"type": "text", "text": text}]}


def _user(text: str) -> dict[str, Any]:
    return {"type": "user_input", "content": [{"type": "text", "text": text}]}


@pytest.fixture
def mock_client() -> Any:
    """Patch genai.Client and yield the mocked client instance."""
    with patch("google.genai.Client") as mock_class:
        instance = MagicMock()
        instance.aio.interactions.create = AsyncMock()
        mock_class.return_value = instance
        yield mock_class, instance


def get_weather(
    location: str,
    unit: Literal["celsius", "fahrenheit"],
) -> float:
    """Get the current weather for a location"""
    return 42.0


get_weather_tool = SimpleFunctionTool(get_weather)


def test_gemini_llm_class() -> None:
    names_of_base_classes = [b.__name__ for b in GeminiLLM.__mro__]
    assert BaseLLM.__name__ in names_of_base_classes


def test_init_raises_without_extra() -> None:
    """Constructing without the extra installed names the extra to install."""
    with (
        patch(
            "llm_agents_from_scratch.utils.find_spec",
            side_effect=ModuleNotFoundError("No module named 'google'"),
        ),
        pytest.raises(MissingExtraError, match="`gemini` extra"),
    ):
        GeminiLLM(MODEL)


@skip_if_no_gemini
def test_init(mock_client: Any) -> None:
    """Tests init of GeminiLLM."""
    mock_class, instance = mock_client

    llm = GeminiLLM(MODEL, api_key="ignored", http_options={"timeout": 3000})

    assert llm.model == MODEL
    assert llm.thinking_level is None
    assert llm.client == instance
    mock_class.assert_called_once_with(
        api_key="ignored",
        http_options={"timeout": 3000},
    )


@skip_if_no_gemini
def test_init_drops_duplicate_api_key_kwarg(mock_client: Any) -> None:
    """An api_key smuggled in through **kwargs is not passed twice."""
    mock_class, _ = mock_client

    GeminiLLM(MODEL, **{"api_key": "from-kwargs"})

    mock_class.assert_called_once_with(api_key="from-kwargs")


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_complete(mock_client: Any) -> None:
    """Test complete method; requests are stateless by default."""
    _, instance = mock_client
    instance.aio.interactions.create.return_value = _interaction(
        {"type": "thought", "signature": "c2ln"},
        _output("fake response"),
    )

    llm = GeminiLLM(MODEL)
    result = await llm.complete("fake prompt")

    assert result.response == "fake response"
    assert result.prompt == "fake prompt"
    instance.aio.interactions.create.assert_awaited_once_with(
        model=MODEL,
        input="fake prompt",
        store=False,
    )


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_store_call_kwarg_wins(mock_client: Any) -> None:
    """A per-call store overrides the stateless default."""
    _, instance = mock_client
    instance.aio.interactions.create.return_value = _interaction(_output("ok"))

    llm = GeminiLLM(MODEL)
    await llm.complete("fake prompt", store=True)

    assert instance.aio.interactions.create.call_args.kwargs["store"] is True


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_thinking_level_default_is_sent(mock_client: Any) -> None:
    """The stored thinking_level rides on every request's generation_config."""
    _, instance = mock_client
    instance.aio.interactions.create.return_value = _interaction(_output("ok"))

    llm = GeminiLLM(MODEL, thinking_level="low")
    await llm.complete("fake prompt", generation_config={"temperature": 0.0})

    kwargs = instance.aio.interactions.create.call_args.kwargs
    assert kwargs["generation_config"] == {
        "thinking_level": "low",
        "temperature": 0.0,
    }


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_thinking_level_call_kwarg_wins(mock_client: Any) -> None:
    """A per-call thinking_level overrides the constructor default."""
    _, instance = mock_client
    instance.aio.interactions.create.return_value = _interaction(_output("ok"))

    llm = GeminiLLM(MODEL, thinking_level="low")
    await llm.complete(
        "fake prompt",
        generation_config={"thinking_level": "high"},
    )

    kwargs = instance.aio.interactions.create.call_args.kwargs
    assert kwargs["generation_config"] == {"thinking_level": "high"}


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_structured_output(mock_client: Any) -> None:
    """Test structured_output method."""
    _, instance = mock_client

    class Pet(BaseModel):
        animal: str
        name: str

    instance.aio.interactions.create.return_value = _interaction(
        _output('{"animal": "cat", "name": "Whiskers"}'),
    )

    llm = GeminiLLM(MODEL)
    new_pet = await llm.structured_output("Generate a pet.", mdl=Pet)

    assert isinstance(new_pet, Pet)
    assert new_pet.animal == "cat"
    assert new_pet.name == "Whiskers"
    instance.aio.interactions.create.assert_awaited_once_with(
        model=MODEL,
        input="Generate a pet.",
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": Pet.model_json_schema(),
        },
        store=False,
    )


@skip_if_no_gemini
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "status"),
    [
        ([], "incomplete"),
        ([{"type": "model_output", "content": []}], "completed"),
        (
            [
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": '{"animal": "ca'}],
                },
            ],
            "incomplete",
        ),
        (
            [
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": '{"name": "Rex"}'}],
                },
            ],
            "completed",
        ),
    ],
    ids=["no-steps", "empty-output", "cut-off", "wrong-shape"],
)
async def test_structured_output_raises_when_nothing_parsed(
    mock_client: Any,
    steps: list[dict[str, Any]],
    status: str,
) -> None:
    """An empty, cut-off or schema-invalid reply fails loudly."""
    _, instance = mock_client

    class Pet(BaseModel):
        animal: str

    instance.aio.interactions.create.return_value = _interaction(
        *steps,
        status=status,
    )

    llm = GeminiLLM(MODEL)

    with pytest.raises(StructuredOutputError, match=status):
        await llm.structured_output("Generate a pet.", mdl=Pet)


@skip_if_no_gemini
@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["incomplete", "failed", "cancelled"])
async def test_structured_output_raises_when_interaction_did_not_complete(
    mock_client: Any,
    status: str,
) -> None:
    """A reply that parses is still rejected if the interaction was cut off.

    Truncated output can happen to be valid JSON for the model, so valid
    JSON alone does not show the reply is whole.
    """
    _, instance = mock_client

    class Pet(BaseModel):
        animal: str

    instance.aio.interactions.create.return_value = _interaction(
        _output('{"animal": "cat"}'),
        status=status,
    )

    llm = GeminiLLM(MODEL)

    with pytest.raises(StructuredOutputError, match=f"status='{status}'"):
        await llm.structured_output("Generate a pet.", mdl=Pet)


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_chat_with_no_tool_results(mock_client: Any) -> None:
    """Test chat method with a system prompt and no tools."""
    _, instance = mock_client
    instance.aio.interactions.create.return_value = _interaction(
        _output("Hello! How can I help you today?"),
    )

    llm = GeminiLLM(MODEL)
    user_message, response_message = await llm.chat(
        "Some new input.",
        chat_history=[SYSTEM],
    )

    assert user_message.role == "user"
    assert user_message.content == "Some new input."
    assert response_message.role == "assistant"
    assert response_message.content == "Hello! How can I help you today?"
    assert response_message.tool_calls == []
    instance.aio.interactions.create.assert_awaited_once_with(
        model=MODEL,
        input=[_user("Some new input.")],
        system_instruction="You are a helpful assistant.",
        store=False,
    )


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_chat_with_tool_results(mock_client: Any) -> None:
    """Test chat method with history and tools; response is a tool call."""
    _, instance = mock_client
    instance.aio.interactions.create.return_value = _interaction(
        {
            "type": "function_call",
            "id": "call_xyz789",
            "name": "get_weather",
            "arguments": {"location": "San Francisco", "unit": "celsius"},
        },
        status="requires_action",
    )

    llm = GeminiLLM(MODEL)
    user_message, response_message = await llm.chat(
        "Some new input.",
        chat_history=[
            SYSTEM,
            ChatMessage(role="user", content="What is 42 + 0?"),
            ChatMessage(role="assistant", content="42"),
        ],
        tools=[get_weather_tool],
    )

    assert user_message.content == "Some new input."
    assert response_message.content == ""
    assert response_message.tool_calls[0] == ToolCall(
        id_="call_xyz789",
        tool_name="get_weather",
        arguments={"location": "San Francisco", "unit": "celsius"},
    )
    instance.aio.interactions.create.assert_awaited_once_with(
        model=MODEL,
        input=[
            _user("What is 42 + 0?"),
            _output("42"),
            _user("Some new input."),
        ],
        system_instruction="You are a helpful assistant.",
        tools=[tool_to_gemini_tool(get_weather_tool)],
        store=False,
    )


def test_tool_to_gemini_tool() -> None:
    """The tool's JSON schema becomes the function's parameters."""
    assert tool_to_gemini_tool(get_weather_tool) == {
        "type": "function",
        "name": get_weather_tool.name,
        "description": get_weather_tool.description,
        "parameters": get_weather_tool.parameters_json_schema,
    }


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_continue_chat_with_tool_results(mock_client: Any) -> None:
    """Each tool result rides back as a named function_result step."""
    _, instance = mock_client
    instance.aio.interactions.create.return_value = _interaction(
        _output("Thank you for the tool results."),
    )

    llm = GeminiLLM(MODEL)

    tool_calls = [
        ToolCall(tool_name="a fake tool", arguments={"arg1": 1}),
        ToolCall(tool_name="another fake tool", arguments={"arg1": 2}),
    ]
    asst_msg = ChatMessage(role="assistant", content="", tool_calls=tool_calls)
    tool_call_results = [
        ToolCallResult(tool_call_id=tc.id_, content="Some content", error=False)
        for tc in tool_calls
    ]

    tool_messages, response_message = await llm.continue_chat_with_tool_results(
        tool_call_results=tool_call_results,
        chat_history=[SYSTEM, asst_msg],
    )

    assert len(tool_messages) == len(tool_call_results)
    assert response_message.content == "Thank you for the tool results."
    tool_names = {tc.id_: tc.tool_name for tc in tool_calls}
    instance.aio.interactions.create.assert_awaited_once_with(
        model=MODEL,
        input=[
            *chat_message_to_gemini_steps(asst_msg),
            *(
                chat_message_to_function_result_step(tm, tool_names)
                for tm in tool_messages
            ),
        ],
        system_instruction="You are a helpful assistant.",
        store=False,
    )
    sent = instance.aio.interactions.create.call_args.kwargs["input"]
    assert [s["type"] for s in sent] == [
        "function_call",
        "function_call",
        "function_result",
        "function_result",
    ]
    assert [s["name"] for s in sent[2:]] == [
        "a fake tool",
        "another fake tool",
    ]


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_continue_chat_with_tool_results_forwards_tools(
    mock_client: Any,
) -> None:
    """Tools stay available on the follow-up turn, as run_step() passes them."""
    _, instance = mock_client
    instance.aio.interactions.create.return_value = _interaction(
        _output("Done."),
    )

    llm = GeminiLLM(MODEL)
    tool_call = ToolCall(tool_name="get_weather", arguments={"location": "SF"})
    asst_msg = ChatMessage(role="assistant", content="", tool_calls=[tool_call])

    await llm.continue_chat_with_tool_results(
        tool_call_results=[
            ToolCallResult(tool_call_id=tool_call.id_, content="42.0"),
        ],
        chat_history=[asst_msg],
        tools=[get_weather_tool],
    )

    kwargs = instance.aio.interactions.create.call_args.kwargs
    assert kwargs["tools"] == [tool_to_gemini_tool(get_weather_tool)]
    assert "system_instruction" not in kwargs


def test_chat_message_to_gemini_steps_with_tool_calls() -> None:
    """Assistant text plus tool calls becomes output + function_call steps."""
    tool_call = ToolCall(id_="call_1", tool_name="t", arguments={"a": 1})
    msg = ChatMessage(role="assistant", content="hi", tool_calls=[tool_call])

    assert chat_message_to_gemini_steps(msg) == [
        _output("hi"),
        {
            "type": "function_call",
            "id": "call_1",
            "name": "t",
            "arguments": {"a": 1},
        },
    ]


def test_chat_message_to_gemini_steps_with_tool_result() -> None:
    """A tool message becomes a function_result naming the tool it answers."""
    tool_msg = ChatMessage.from_tool_call_result(
        ToolCallResult(tool_call_id="call_1", content="42", error=True),
    )

    (step,) = chat_message_to_gemini_steps(tool_msg, {"call_1": "t"})

    assert step["type"] == "function_result"
    assert step["call_id"] == "call_1"
    assert step["name"] == "t"
    assert step["is_error"] is True
    assert '"content": "42"' in step["result"]
    assert "tool_call_id" not in step["result"]


def test_chat_message_to_function_result_step_raises_error() -> None:
    """A tool message whose content isn't a ToolCallResult fails loudly."""
    invalid_chat_message = ChatMessage(
        role="tool",
        content="This should be valid ToolCallResult data.",
    )

    with pytest.raises(DataConversionError, match="Unable to build"):
        chat_message_to_function_result_step(invalid_chat_message, {})


def test_chat_message_to_function_result_step_raises_for_unknown_call() -> None:
    """A result with no matching tool call can't be named, so it fails."""
    tool_msg = ChatMessage.from_tool_call_result(
        ToolCallResult(tool_call_id="call_orphan", content="42"),
    )

    with pytest.raises(DataConversionError, match="call_orphan"):
        chat_message_to_gemini_steps(tool_msg)


THOUGHT_STEP = {"type": "thought", "signature": "c2lnX2FiYzEyMw=="}
FUNCTION_CALL_STEP = {
    "type": "function_call",
    "id": "call_1",
    "name": "get_weather",
    "arguments": {"location": "Toronto"},
}


@skip_if_no_gemini
def test_interaction_to_chat_message_keeps_raw_steps() -> None:
    """Every response step is kept, including kinds ChatMessage can't hold."""
    interaction = _interaction(
        THOUGHT_STEP,
        FUNCTION_CALL_STEP,
        status="requires_action",
    )

    chat_message = interaction_to_chat_message(interaction)

    assert isinstance(chat_message, GeminiChatMessage)
    assert chat_message.content == ""
    assert len(chat_message.tool_calls) == 1
    assert chat_message.raw_steps == list(interaction.steps)
    assert [s.type for s in chat_message.raw_steps] == [
        "thought",
        "function_call",
    ]


@skip_if_no_gemini
def test_interaction_to_chat_message_without_steps() -> None:
    """An interaction that produced no steps is an empty assistant turn."""
    chat_message = interaction_to_chat_message(_interaction(status="failed"))

    assert chat_message.content == ""
    assert chat_message.tool_calls == []
    assert chat_message.raw_steps == []


@skip_if_no_gemini
def test_gemini_chat_message_replays_raw_steps_verbatim() -> None:
    """Replay sends the original steps, signatures and order intact.

    Rebuilding the turn from text + tool_calls would drop the thought
    step, which a stateless request must resend exactly as received.
    """
    interaction = _interaction(
        THOUGHT_STEP,
        FUNCTION_CALL_STEP,
        status="requires_action",
    )
    chat_message = interaction_to_chat_message(interaction)

    steps = chat_message_to_gemini_steps(chat_message)

    assert steps == [THOUGHT_STEP, FUNCTION_CALL_STEP]


@skip_if_no_gemini
@pytest.mark.asyncio
async def test_continue_chat_replays_thought_before_tool_results(
    mock_client: Any,
) -> None:
    """The follow-up carries the assistant turn exactly as it was received."""
    _, instance = mock_client
    instance.aio.interactions.create.side_effect = [
        _interaction(
            THOUGHT_STEP,
            FUNCTION_CALL_STEP,
            status="requires_action",
        ),
        _interaction(_output("It is 21.5C in Toronto.")),
    ]

    llm = GeminiLLM(MODEL)
    user_message, response_message = await llm.chat(
        "Weather in Toronto?",
        chat_history=[SYSTEM],
        tools=[get_weather_tool],
    )
    tool_call = response_message.tool_calls[0]

    await llm.continue_chat_with_tool_results(
        tool_call_results=[
            ToolCallResult(tool_call_id=tool_call.id_, content="21.5"),
        ],
        chat_history=[SYSTEM, user_message, response_message],
        tools=[get_weather_tool],
    )

    replayed = instance.aio.interactions.create.call_args.kwargs["input"]
    assert [s["type"] for s in replayed] == [
        "user_input",
        "thought",
        "function_call",
        "function_result",
    ]
    assert replayed[1] == THOUGHT_STEP
    assert replayed[3]["call_id"] == "call_1"
    assert replayed[3]["name"] == "get_weather"
