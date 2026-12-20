"""Unit tests for MCPTool."""

import json
from contextlib import asynccontextmanager
from typing import Any, AsyncContextManager, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp import ClientSession, ListToolsResult, Tool
from mcp.types import CallToolResult, TextContent

from llm_agents_from_scratch.data_structures import ToolCall
from llm_agents_from_scratch.tools.mcp import MCPTool, MCPToolProvider


def test_function_tool_init() -> None:
    """Test MCPTool initialization."""
    tool = MCPTool(
        provider=MagicMock(),
        name="mock tool",
        desc="mock desc",
        params_json_schema={"param1": {"type": "number"}},
    )

    assert tool.name == "mock tool"
    assert tool.description == "mock desc"
    assert tool.additional_annotations is None
    assert tool.parameters_json_schema == {"param1": {"type": "number"}}


@pytest.fixture()
def mock_client_session() -> Callable[..., AsyncContextManager[AsyncMock]]:
    """Mock ClientSession."""
    client_session = AsyncMock(spec=ClientSession)
    mock_list_tools = AsyncMock()
    mock_list_tools.return_value = ListToolsResult(
        tools=[
            Tool(
                name="mock_tool",
                description="mock_desc",
                input_schema={"param1": {"type": "number"}},
            ),
        ],
    )
    client_session.call_tool.side_effect = [
        CallToolResult(
            content=[
                TextContent(text="42", type="text"),
            ],
            isError=False,
        ),
        CallToolResult(
            content=[
                TextContent(text="this is an error", type="text"),
            ],
            isError=True,
        ),
    ]

    @asynccontextmanager
    async def async_client_session(*args, **kwargs):
        yield client_session

    return async_client_session


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.streamable_http_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_tool_call(
    mock_client_session_cls: AsyncMock,
    mock_streamable_http_client: AsyncMock,
    mock_streamable_http_client_transport: Callable[
        ...,
        AsyncContextManager[Any],
    ],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests tool call."""
    # Set up the mock to return the async context manager
    mock_streamable_http_client.side_effect = (
        mock_streamable_http_client_transport
    )
    mock_client_session_cls.side_effect = mock_client_session

    streamablehttp_provider = MCPToolProvider(
        name="mock provider",
        streamable_http_url="http://mock-url.io",
    )
    tool = MCPTool(
        provider=streamablehttp_provider,
        name="mock_tool",
        desc="mock desc",
        params_json_schema={"param1": {"type": "number"}},
    )

    # first tool call
    tool_result = await tool(
        ToolCall(tool_name=tool.name, arguments={"param1": 2}),
    )
    assert tool_result.content == [
        {"annotations": None, "meta": None, "text": "42", "type": "text"},
    ]
    assert tool_result.error is False

    # second tool call is an error
    tool_result = await tool(
        ToolCall(tool_name=tool.name, arguments={"param1": -2}),
    )
    assert tool_result.content == [
        {
            "annotations": None,
            "meta": None,
            "text": "this is an error",
            "type": "text",
        },
    ]
    assert tool_result.error is True


@pytest.mark.asyncio
async def test_tool_call_returns_error_when_call_tool_raises() -> None:
    """A call_tool() exception becomes an error result, not a raise."""
    session = AsyncMock(spec=ClientSession)
    session.call_tool.side_effect = RuntimeError("connection closed")
    provider = MagicMock()
    provider.name = "mock_provider"
    provider.session = AsyncMock(return_value=session)
    tool = MCPTool(
        provider=provider,
        name="mcp__mock_provider__mock_tool",
        desc="mock desc",
        params_json_schema={"param1": {"type": "number"}},
    )
    tool_call = ToolCall(tool_name=tool.name, arguments={"param1": 2})

    tool_result = await tool(tool_call)

    session.call_tool.assert_awaited_once_with(
        name="mock_tool",
        arguments={"param1": 2},
    )
    assert tool_result.tool_call_id == tool_call.id_
    assert tool_result.error is True
    assert json.loads(tool_result.content) == {
        "error_type": "RuntimeError",
        "message": "Internal error while executing tool: connection closed",
    }


@pytest.mark.asyncio
async def test_tool_call_returns_error_when_session_raises() -> None:
    """A provider.session() exception becomes an error result."""
    provider = MagicMock()
    provider.name = "mock_provider"
    provider.session = AsyncMock(
        side_effect=ConnectionError("server unreachable"),
    )
    tool = MCPTool(
        provider=provider,
        name="mcp__mock_provider__mock_tool",
        desc="mock desc",
        params_json_schema={"param1": {"type": "number"}},
    )
    tool_call = ToolCall(tool_name=tool.name, arguments={"param1": 2})

    tool_result = await tool(tool_call)

    assert tool_result.tool_call_id == tool_call.id_
    assert tool_result.error is True
    assert json.loads(tool_result.content) == {
        "error_type": "ConnectionError",
        "message": "Internal error while executing tool: server unreachable",
    }
