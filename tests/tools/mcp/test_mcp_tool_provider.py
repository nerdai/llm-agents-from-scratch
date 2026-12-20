"""Unit tests for MCPToolProvider."""

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncContextManager, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from mcp import ClientSession, ListToolsResult, StdioServerParameters, Tool

from llm_agents_from_scratch import LLMAgentBuilder
from llm_agents_from_scratch.errors import (
    ConflictingMCPServerParamsError,
    MissingMCPServerParamsError,
)
from llm_agents_from_scratch.tools.mcp import MCPToolProvider

PING_TIMEOUT_SECONDS = 5


def test_mcp_tool_provider_init() -> None:
    """Tests initialization of an MCPToolProvider."""
    streamable_http_provider = MCPToolProvider(
        name="mock provider",
        streamable_http_url="https://mock-server-url.io",
    )

    assert streamable_http_provider.name == "mock provider"
    assert streamable_http_provider.stdio_params is None
    assert (
        streamable_http_provider.streamable_http_url
        == "https://mock-server-url.io"
    )

    stdio_params = StdioServerParameters(
        command="uv run",
        args=["fake.py"],
    )
    stdio_provider = MCPToolProvider(
        name="mock provider",
        stdio_params=stdio_params,
    )
    assert stdio_provider.name == "mock provider"
    assert stdio_provider.streamable_http_url is None
    assert stdio_provider.stdio_params == stdio_params


def test_mcp_tool_provider_init_raises_error() -> None:
    """Tests initialization raises error if no connection details provided."""
    with pytest.raises(
        MissingMCPServerParamsError,
        match="You must supply at least one",
    ):
        MCPToolProvider(name="invalid provider")


def test_mcp_tool_provider_init_raises_error_if_both_params() -> None:
    """Tests init raises error if both connection details provided."""
    with pytest.raises(
        ConflictingMCPServerParamsError,
        match="Provide only one of `stdio_params` or `streamable_http_url`",
    ):
        stdio_params = StdioServerParameters(
            command="uv run",
            args=["fake.py"],
        )
        MCPToolProvider(
            name="mock provider",
            stdio_params=stdio_params,
            streamable_http_url="https://mock-server-url.io",
        )


def test_mcp_tool_provider_init_raises_error_if_both_params_empty_url() -> None:
    """Tests an empty URL alongside stdio params still counts as both."""
    stdio_params = StdioServerParameters(
        command="uv run",
        args=["fake.py"],
    )
    with pytest.raises(ConflictingMCPServerParamsError):
        MCPToolProvider(
            name="mock provider",
            stdio_params=stdio_params,
            streamable_http_url="",
        )


@pytest.fixture()
def mock_client_session() -> Callable[..., AsyncContextManager[AsyncMock]]:
    """Mock ClientSession."""

    @asynccontextmanager
    async def async_client_session(*args, **kwargs):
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
        client_session.list_tools = mock_list_tools
        yield client_session

    return async_client_session


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_creation(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests creation of sessions."""
    # Set up the mock to return the async context manager
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session

    stdio_params = StdioServerParameters(
        command="uv run",
        args=["fake.py"],
    )
    stdio_provider = MCPToolProvider(
        name="mock provider",
        stdio_params=stdio_params,
    )

    await stdio_provider.session()

    mock_stdio_client.assert_called_once()
    mock_client_session_cls.assert_called_once()
    assert stdio_provider._session_ready.is_set()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.streamable_http_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_creation_streamable_http(
    mock_client_session_cls: AsyncMock,
    mock_streamable_http_client: AsyncMock,
    mock_streamable_http_client_transport: Callable[
        ...,
        AsyncContextManager[Any],
    ],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests creation of sessions."""
    # Set up the mock to return the async context manager
    mock_streamable_http_client.side_effect = (
        mock_streamable_http_client_transport
    )
    mock_client_session_cls.side_effect = mock_client_session

    streamablehttp_provider = MCPToolProvider(
        name="mock provider",
        streamable_http_url="http://mock-url.io",
    )

    await streamablehttp_provider.session()

    mock_streamable_http_client.assert_called_once()
    mock_client_session_cls.assert_called_once()
    assert streamablehttp_provider._session_ready.is_set()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.streamable_http_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_creation_streamable_http_passes_headers_on_client(
    mock_client_session_cls: AsyncMock,
    mock_streamable_http_client: AsyncMock,
    mock_streamable_http_client_transport: Callable[
        ...,
        AsyncContextManager[Any],
    ],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Headers ride on the provider-owned HTTP client (mcp 2.0 API)."""
    mock_streamable_http_client.side_effect = (
        mock_streamable_http_client_transport
    )
    mock_client_session_cls.side_effect = mock_client_session

    provider = MCPToolProvider(
        name="mock provider",
        streamable_http_url="http://mock-url.io",
        streamable_http_headers={"Authorization": "Bearer token"},
    )
    await provider.session()

    args, kwargs = mock_streamable_http_client.call_args
    assert args == ("http://mock-url.io",)
    http_client = kwargs["http_client"]
    assert isinstance(http_client, httpx2.AsyncClient)
    assert http_client.headers["Authorization"] == "Bearer token"
    assert http_client.follow_redirects is True

    await provider.close()
    assert http_client.is_closed


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_creation_raises_error(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests creation of sessions."""
    # Set up the mock to return the async context manager
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = FileNotFoundError()

    stdio_params = StdioServerParameters(
        command="uv run",
        args=["fake.py"],
    )
    stdio_provider = MCPToolProvider(
        name="mock provider",
        stdio_params=stdio_params,
    )

    with pytest.raises(FileNotFoundError):
        await stdio_provider.session()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_list_tools_stdio_client(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests creation of sessions."""
    # Set up the mock to return the async context manager
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session

    stdio_params = StdioServerParameters(
        command="uv run",
        args=["fake.py"],
    )
    stdio_provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=stdio_params,
    )

    mcp_tools = await stdio_provider.get_tools()

    assert len(mcp_tools) == 1
    assert mcp_tools[0].description == "mock_desc"
    assert mcp_tools[0].name == "mcp__mock_provider__mock_tool"
    assert mcp_tools[0].parameters_json_schema == {"param1": {"type": "number"}}
    assert mcp_tools[0].additional_annotations is None


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_list_tools_without_description(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
) -> None:
    """A server tool with no description becomes an empty string."""

    @asynccontextmanager
    async def session_without_description(*args, **kwargs):
        client_session = AsyncMock(spec=ClientSession)
        client_session.list_tools = AsyncMock(
            return_value=ListToolsResult(
                tools=[Tool(name="bare_tool", input_schema={})],
            ),
        )
        yield client_session

    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = session_without_description

    provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=StdioServerParameters(command="uv run", args=["x.py"]),
    )
    mcp_tools = await provider.get_tools()

    assert mcp_tools[0].description == ""


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_get_tools_follows_pagination(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
) -> None:
    """get_tools() requests pages until next_cursor is None."""
    list_tools = AsyncMock(
        side_effect=[
            ListToolsResult(
                tools=[Tool(name="tool_a", input_schema={})],
                next_cursor="page-2",
            ),
            ListToolsResult(
                tools=[Tool(name="tool_b", input_schema={})],
            ),
        ],
    )

    @asynccontextmanager
    async def paginated_session(*args, **kwargs):
        client_session = AsyncMock(spec=ClientSession)
        client_session.list_tools = list_tools
        yield client_session

    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = paginated_session

    provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=StdioServerParameters(command="uv run", args=["x.py"]),
    )
    mcp_tools = await provider.get_tools()

    assert [t.name for t in mcp_tools] == [
        "mcp__mock_provider__tool_a",
        "mcp__mock_provider__tool_b",
    ]
    cursors = [
        call.kwargs["params"].cursor for call in list_tools.await_args_list
    ]
    assert cursors == [None, "page-2"]


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_get_tools_stops_on_empty_cursor(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
) -> None:
    """An empty-string next_cursor ends pagination, like None."""
    list_tools = AsyncMock(
        return_value=ListToolsResult(
            tools=[Tool(name="tool_a", input_schema={})],
            next_cursor="",
        ),
    )

    @asynccontextmanager
    async def empty_cursor_session(*args, **kwargs):
        client_session = AsyncMock(spec=ClientSession)
        client_session.list_tools = list_tools
        yield client_session

    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = empty_cursor_session

    provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=StdioServerParameters(command="uv run", args=["x.py"]),
    )
    mcp_tools = await provider.get_tools()

    assert [t.name for t in mcp_tools] == ["mcp__mock_provider__tool_a"]
    list_tools.assert_awaited_once()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_close(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Test closing of session."""
    # Set up the mock to return the async context manager
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session

    stdio_params = StdioServerParameters(
        command="uv run",
        args=["fake.py"],
    )
    stdio_provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=stdio_params,
    )

    await stdio_provider.session()
    assert stdio_provider._session_ready.is_set()
    assert not stdio_provider._shutdown_event.is_set()

    # act
    await stdio_provider.close()
    assert not stdio_provider._shutdown_event.is_set()
    assert stdio_provider._session is None
    assert stdio_provider._session_task is None


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_reconnects_when_ping_fails(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """A cached session that fails its ping is closed and replaced."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session
    provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=StdioServerParameters(command="uv run", args=["x.py"]),
    )
    dead_session = await provider.session()
    dead_task = provider._session_task
    # simulate a crashed server: the session no longer answers
    dead_session.send_ping.side_effect = RuntimeError("Connection closed")

    with patch.object(provider, "close", wraps=provider.close) as spy_close:
        new_session = await provider.session()

    spy_close.assert_awaited_once()
    assert new_session is not dead_session
    assert provider._session_task is not dead_task
    assert dead_task is not None and dead_task.done()
    assert provider._session_task is not None
    assert not provider._session_task.done()
    assert provider._session_ready.is_set()

    await provider.close()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_reconnects_when_ping_times_out(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """A hung server (ping timeout) also triggers a reconnect."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session
    provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=StdioServerParameters(command="uv run", args=["x.py"]),
    )
    hung_session = await provider.session()

    with patch(
        "llm_agents_from_scratch.tools.mcp.provider.asyncio.wait_for",
        side_effect=asyncio.TimeoutError,
    ) as mock_wait_for:
        new_session = await provider.session()

    assert mock_wait_for.call_args.kwargs["timeout"] == PING_TIMEOUT_SECONDS
    mock_wait_for.call_args.args[0].close()  # the un-awaited ping coroutine
    assert new_session is not hung_session

    await provider.close()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_concurrent_callers_share_one_reconnect(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Concurrent callers on a dead session reconnect once, together."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session
    provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=StdioServerParameters(command="uv run", args=["x.py"]),
    )
    dead_session = await provider.session()
    ping_delays = iter([0.0, 0.05])

    async def failing_ping() -> None:
        # the second caller's ping fails later than the first caller's,
        # after the first caller has already reconnected
        await asyncio.sleep(next(ping_delays))
        raise RuntimeError("Connection closed")

    dead_session.send_ping.side_effect = failing_ping

    with patch.object(provider, "close", wraps=provider.close) as spy_close:
        session_a, session_b = await asyncio.gather(
            provider.session(),
            provider.session(),
        )
        await asyncio.sleep(0.1)  # let any late ping failure play out

    spy_close.assert_awaited_once()
    assert session_a is session_b
    assert session_a is not dead_session
    assert provider._session is session_a
    assert provider._session_ready.is_set()
    assert mock_client_session_cls.call_count == 2  # noqa: PLR2004
    assert len(_live_session_tasks()) == 1

    await provider.close()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_reuses_healthy_session(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """A session that answers its ping is reused, not recreated."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session
    provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=StdioServerParameters(command="uv run", args=["x.py"]),
    )
    first_session = await provider.session()
    first_task = provider._session_task

    with patch.object(provider, "close", wraps=provider.close) as spy_close:
        second_session = await provider.session()

    spy_close.assert_not_awaited()
    first_session.send_ping.assert_awaited_once()
    assert second_session is first_session
    assert provider._session_task is first_task
    assert mock_client_session_cls.call_count == 1

    await provider.close()


def _pending_ready_waiters() -> list[asyncio.Task]:
    return [
        t
        for t in asyncio.all_tasks()
        if not t.done()
        and getattr(t.get_coro(), "__qualname__", "") == "Event.wait"
    ]


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_cancelled_session_leaves_no_ready_waiter(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
) -> None:
    """Cancelling session() mid-initialization cleans up its waiter task."""

    @asynccontextmanager
    async def hanging_session(*args, **kwargs):
        client_session = AsyncMock(spec=ClientSession)

        async def never_initialized() -> None:
            await asyncio.Event().wait()  # never set

        client_session.initialize.side_effect = never_initialized
        yield client_session

    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = hanging_session
    provider = MCPToolProvider(
        name="mock_provider",
        stdio_params=StdioServerParameters(command="uv run", args=["x.py"]),
    )
    waiters_before = len(_pending_ready_waiters())

    caller = asyncio.ensure_future(provider.session())
    await asyncio.sleep(0.01)  # let session() start waiting
    assert len(_pending_ready_waiters()) > waiters_before
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    await asyncio.sleep(0)  # let the waiter's cancellation land

    assert len(_pending_ready_waiters()) == waiters_before

    # stop the session task still stuck in initialize()
    assert provider._session_task is not None
    provider._session_task.cancel()
    await asyncio.gather(provider._session_task, return_exceptions=True)


def _stdio_provider() -> MCPToolProvider:
    return MCPToolProvider(
        name="mock_provider",
        stdio_params=StdioServerParameters(command="uv run", args=["fake.py"]),
    )


def _live_session_tasks() -> list[asyncio.Task]:
    return [
        t
        for t in asyncio.all_tasks()
        if not t.done()
        and getattr(t.get_coro(), "__qualname__", "")
        == "MCPToolProvider._create_session"
    ]


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_reused_on_subsequent_calls(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests sequential calls reuse the session created by the first call."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session
    stdio_provider = _stdio_provider()

    first = await stdio_provider.session()
    first_task = stdio_provider._session_task
    second = await stdio_provider.session()

    assert first is second
    assert stdio_provider._session_task is first_task
    mock_stdio_client.assert_called_once()
    mock_client_session_cls.assert_called_once()

    await stdio_provider.close()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_concurrent_session_calls_share_one_session(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests concurrent first-time callers share a single session."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session
    stdio_provider = _stdio_provider()

    sessions = await asyncio.gather(
        *(stdio_provider.session() for _ in range(5)),
    )

    assert all(s is sessions[0] for s in sessions)
    assert stdio_provider._session is sessions[0]
    mock_stdio_client.assert_called_once()
    mock_client_session_cls.assert_called_once()
    assert len(_live_session_tasks()) == 1

    await stdio_provider.close()
    assert _live_session_tasks() == []


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.streamable_http_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_concurrent_session_calls_share_one_session_streamable_http(
    mock_client_session_cls: AsyncMock,
    mock_streamable_http_client: AsyncMock,
    mock_streamable_http_client_transport: Callable[
        ...,
        AsyncContextManager[Any],
    ],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests concurrent first-time callers share one streamable HTTP session."""
    mock_streamable_http_client.side_effect = (
        mock_streamable_http_client_transport
    )
    mock_client_session_cls.side_effect = mock_client_session
    streamablehttp_provider = MCPToolProvider(
        name="mock provider",
        streamable_http_url="http://mock-url.io",
    )

    sessions = await asyncio.gather(
        *(streamablehttp_provider.session() for _ in range(5)),
    )

    assert all(s is sessions[0] for s in sessions)
    mock_streamable_http_client.assert_called_once()
    mock_client_session_cls.assert_called_once()

    await streamablehttp_provider.close()
    assert _live_session_tasks() == []


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_concurrent_session_calls_share_creation_error(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
) -> None:
    """Tests a failed creation surfaces the same error to every waiter."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    error = FileNotFoundError("mock server not found")
    mock_client_session_cls.side_effect = error
    stdio_provider = _stdio_provider()

    results = await asyncio.gather(
        *(stdio_provider.session() for _ in range(3)),
        return_exceptions=True,
    )

    assert all(r is error for r in results)
    mock_stdio_client.assert_called_once()
    mock_client_session_cls.assert_called_once()
    assert not stdio_provider._session_ready.is_set()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_retries_after_failed_creation(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests a call after a failed creation starts a fresh attempt."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = FileNotFoundError()
    stdio_provider = _stdio_provider()

    with pytest.raises(FileNotFoundError):
        await stdio_provider.session()
    failed_task = stdio_provider._session_task

    # act
    mock_client_session_cls.side_effect = mock_client_session
    session = await stdio_provider.session()

    assert session is not None
    assert stdio_provider._session_task is not failed_task
    assert stdio_provider._session_ready.is_set()
    assert mock_client_session_cls.call_count == 2  # noqa: PLR2004

    await stdio_provider.close()


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_session_recreated_after_close(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests session() after close() opens a new session."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session
    stdio_provider = _stdio_provider()

    first = await stdio_provider.session()
    await stdio_provider.close()

    # act
    sessions = await asyncio.gather(
        stdio_provider.session(),
        stdio_provider.session(),
    )

    assert sessions[0] is sessions[1]
    assert sessions[0] is not first
    assert stdio_provider._session_ready.is_set()
    assert mock_stdio_client.call_count == 2  # noqa: PLR2004
    assert mock_client_session_cls.call_count == 2  # noqa: PLR2004

    await stdio_provider.close()
    assert _live_session_tasks() == []


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_concurrent_get_tools_share_one_session(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests concurrent get_tools() on an uninitialized provider."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session
    stdio_provider = _stdio_provider()

    tool_lists = await asyncio.gather(
        stdio_provider.get_tools(),
        stdio_provider.get_tools(),
    )

    assert [len(tools) for tools in tool_lists] == [1, 1]
    mock_stdio_client.assert_called_once()
    mock_client_session_cls.assert_called_once()

    await stdio_provider.close()
    assert _live_session_tasks() == []


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_concurrent_builds_share_one_session(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests concurrent builds with an uninitialized provider share a session.

    Mirrors concurrent dispatches to a subagent whose builder is the only
    owner of the provider, since each dispatch calls ``build()``.
    """
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = mock_client_session
    stdio_provider = _stdio_provider()
    builder = LLMAgentBuilder(llm=MagicMock(), mcp_providers=[stdio_provider])

    agents = await asyncio.gather(*(builder.build() for _ in range(3)))

    assert all(len(agent.tools) == 1 for agent in agents)
    mock_stdio_client.assert_called_once()
    mock_client_session_cls.assert_called_once()

    await stdio_provider.close()
    assert _live_session_tasks() == []


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_waiter_sees_own_failure_when_another_waiter_retries(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests a waiter still raises when a retry replaces the failed task.

    The first waiter to wake retries before the second waiter resumes, so
    ``_session_task`` already points at the new attempt by then.
    """
    mock_stdio_client.side_effect = mock_stdio_client_transport
    error = FileNotFoundError("mock server not found")
    mock_client_session_cls.side_effect = [error, mock_client_session()]
    stdio_provider = _stdio_provider()

    async def retry_on_failure() -> ClientSession:
        try:
            return await stdio_provider.session()
        except FileNotFoundError:
            return await stdio_provider.session()

    retried, second_waiter = await asyncio.gather(
        retry_on_failure(),
        stdio_provider.session(),
        return_exceptions=True,
    )

    assert second_waiter is error
    assert retried is stdio_provider._session
    assert retried is not None
    assert mock_client_session_cls.call_count == 2  # noqa: PLR2004

    await stdio_provider.close()
    assert _live_session_tasks() == []


@pytest.mark.asyncio
@patch("llm_agents_from_scratch.tools.mcp.provider.stdio_client")
@patch("llm_agents_from_scratch.tools.mcp.provider.ClientSession")
async def test_concurrent_retries_after_failure_share_one_attempt(
    mock_client_session_cls: AsyncMock,
    mock_stdio_client: AsyncMock,
    mock_stdio_client_transport: AsyncContextManager[Any],
    mock_client_session: Callable[..., AsyncContextManager[AsyncMock]],
) -> None:
    """Tests waiters that all retry a failed attempt join one new attempt."""
    mock_stdio_client.side_effect = mock_stdio_client_transport
    mock_client_session_cls.side_effect = [
        FileNotFoundError("mock server not found"),
        mock_client_session(),
    ]
    stdio_provider = _stdio_provider()

    async def retry_on_failure() -> ClientSession:
        try:
            return await stdio_provider.session()
        except FileNotFoundError:
            return await stdio_provider.session()

    sessions = await asyncio.gather(
        *(retry_on_failure() for _ in range(3)),
    )

    assert all(s is sessions[0] for s in sessions)
    assert sessions[0] is stdio_provider._session
    assert mock_stdio_client.call_count == 2  # noqa: PLR2004
    assert mock_client_session_cls.call_count == 2  # noqa: PLR2004

    await stdio_provider.close()
    assert _live_session_tasks() == []
