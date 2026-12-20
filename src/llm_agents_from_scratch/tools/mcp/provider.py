"""MCP Tool Provider."""

import asyncio
import warnings
from typing import TYPE_CHECKING

import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import PaginatedRequestParams

from llm_agents_from_scratch.errors import (
    MCPWarning,
    MissingMCPServerParamsError,
)

if TYPE_CHECKING:
    from .tool import MCPTool

# The same timeouts mcp's own default HTTP client uses: short for ordinary
# requests, long reads so a server-sent-event stream can stay open.
HTTP_TIMEOUT = httpx2.Timeout(30.0, read=300.0)


class MCPToolProvider:
    """MCP Tool Provider class."""

    def __init__(
        self,
        name: str,
        stdio_params: StdioServerParameters | None = None,
        streamable_http_url: str | None = None,
        streamable_http_headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize an MCPToolProvider.

        Args:
            name (str): A name identifier for this provider. Used to prefix
                tool names when creating MCPTool instances (e.g.,
                "mcp__{name}__{tool_name}").
            stdio_params (StdioServerParameters | None, optional): Parameters
                for connecting to an MCP server via stdio. If both this and
                `streamable_http_url` are provided, stdio will be used and
                HTTP will be ignored. Defaults to None.
            streamable_http_url (str | None, optional): URL for connecting to
                an MCP server via HTTP. Only used if `stdio_params` is None.
                Defaults to None.
            streamable_http_headers (dict[str, str] | None, optional): HTTP
                headers to include with every request to the MCP server (e.g.,
                ``{"Authorization": "Bearer <token>"}``). Only used when
                connecting via HTTP. Defaults to None.

        Raises:
            MissingMCPServerParamsError: If neither `stdio_params` nor
                `streamable_http_url` is provided.

        Warns:
            MCPWarning: Emitted if both `stdio_params` and
                `streamable_http_url` are provided (stdio will be prioritized).
        """
        if (stdio_params is None) and (streamable_http_url is None):
            msg = (
                "You must supply at least one of `stdio_params` or "
                "`streamable_http_url` to connect to an MCP server."
            )
            raise MissingMCPServerParamsError(msg)

        if stdio_params and streamable_http_url:
            msg = (
                "Both `stdio_params` and `streamable_http_url` were provided; "
                "`stdio_params` will be used and `streamable_http_url` ignored."
            )
            warnings.warn(msg, MCPWarning, stacklevel=2)

        self.name = name
        self.stdio_params = stdio_params
        self.streamable_http_url = streamable_http_url
        self.streamable_http_headers = streamable_http_headers
        # initialize session management attributes
        self._shutdown_event = asyncio.Event()
        self._session_ready = asyncio.Event()
        self._session_task: asyncio.Task | None = None
        self._session: ClientSession | None = None
        self._ping_lock = asyncio.Lock()

    async def _create_session(self) -> None:
        """Create and maintain persistent session until shutdown signal.

        This method runs as a background task, keeping the MCP session
        alive by holding the context managers open. When the shutdown
        event is set, the context managers exit gracefully.
        """
        if self.stdio_params:
            async with stdio_client(self.stdio_params) as (read, write):  # noqa: SIM117
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._session_ready.set()

                    # Wait for shutdown signal
                    await self._shutdown_event.wait()
        else:
            # Headers go on the HTTP client, which this provider creates and
            # therefore closes; streamable_http_client only manages a client
            # it created itself.
            async with (  # noqa: SIM117
                httpx2.AsyncClient(
                    headers=self.streamable_http_headers,
                    timeout=HTTP_TIMEOUT,
                    follow_redirects=True,
                ) as http_client,
                streamable_http_client(
                    str(self.streamable_http_url),
                    http_client=http_client,
                ) as (read_stream, write_stream),
            ):
                async with ClientSession(
                    read_stream,
                    write_stream,
                ) as session:
                    await session.initialize()
                    self._session = session
                    self._session_ready.set()

                    # Wait for shutdown signal
                    await self._shutdown_event.wait()

    async def session(self) -> ClientSession:
        """Get the persistent session.

        Returns:
            ClientSession: An initialized MCP client session.

        Raises:
            Exception: Re-raises any exception encountered during session
                creation (e.g. invalid server path, connection refused).
                Concurrent callers waiting on the same attempt all receive
                that exception. A later call starts a fresh attempt.

        Note:
            This method uses lazy initialization - the session is created
            on the first call and reused for subsequent calls. Concurrent
            callers that arrive while the session is still being created
            wait on the same creation task. A cached session is pinged
            before it is returned; if the ping fails or times out (e.g.
            the server crashed or hung), the session is closed and a new
            one is created. Concurrent callers take turns at this check,
            so they share a single reconnect.
        """
        # A crashed or hung server leaves the cached session in place, so
        # check it still answers before handing it out. The lock lets one
        # caller at a time check and recover: a second caller then finds
        # the session already replaced, and can't close the new one.
        async with self._ping_lock:
            if self._session_ready.is_set():
                try:
                    await asyncio.wait_for(
                        self._session.send_ping(),  # type: ignore[union-attr]
                        timeout=5,
                    )
                except Exception:
                    await self.close()

        if not self._session_ready.is_set():
            # Reuse an in-flight creation task so that concurrent first-time
            # callers share one session instead of each starting their own.
            if self._session_task is None or self._session_task.done():
                self._session_task = asyncio.create_task(self._create_session())
            # Hold our own reference: a retry after a failed attempt can
            # replace self._session_task before this waiter resumes.
            session_task = self._session_task
            session_ready_task = asyncio.create_task(self._session_ready.wait())

            # Wait for the first of the these two tasks to complete.
            # If session_ready_task completes first, then everything is good and
            # the session created successfully. Otherwise, the session_ready
            # event was never set, meaning an error was encountered.
            try:
                done, _pending = await asyncio.wait(
                    [session_task, session_ready_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                # clean-up session ready task, also if we are cancelled
                session_ready_task.cancel()

            if session_task in done:
                session_task.result()  # re-raises the encountered error
        return self._session  # type: ignore[return-value]

    async def get_tools(self) -> list["MCPTool"]:
        """Fetch tools from the MCP server and create MCPTool instances.

        Follows ``tools/list`` pagination, requesting pages until the
        server returns no ``next_cursor``.

        Returns:
            list[MCPTool]: A list of MCPTool instances representing the
                tools available from the MCP server.
        """
        from llm_agents_from_scratch.tools.mcp.tool import (  # noqa: PLC0415
            MCPTool,
        )

        session = await self.session()
        mcp_tools = []
        cursor = None
        while True:
            response = await session.list_tools(
                params=PaginatedRequestParams(cursor=cursor),
            )
            mcp_tools.extend(response.tools)
            cursor = response.next_cursor
            if not cursor:
                break

        return [
            MCPTool(
                provider=self,
                name=f"mcp__{self.name}__{tool.name}",
                desc=tool.description or "",
                params_json_schema=tool.input_schema,
                additional_annotations=tool.annotations,
            )
            for tool in mcp_tools
        ]

    async def close(self) -> None:
        """Close the persistent session and clean up resources.

        Note:
            For short-lived scripts, calling close() is optional as the OS
            will clean up subprocess resources when your program exits.
            For long-running applications, you should call close() to
            prevent resource leaks.
        """
        if self._session_task:
            self._shutdown_event.set()
            try:
                await self._session_task
            finally:
                self._session = None
                self._session_task = None
                self._shutdown_event.clear()
                self._session_ready.clear()
