"""Human in the loop via HumanInputTool and SharedConsoleHumanInputTool."""

import asyncio
import json
from typing import Any, ClassVar

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from ...base.tool import AsyncBaseTool, BaseTool
from ...data_structures import ToolCall, ToolCallResult
from ..utils import validate_tool_call_arguments


def _prompt_human(
    prompt: str,
    choices: list[str] | None,
    agent_name: str | None = None,
) -> str:
    """Render a human-input panel and return the operator's response.

    Args:
        prompt (str): The question or prompt to present to the human.
        choices (list[str] | None): Optional list of valid responses.
            When provided, the human is re-prompted until they enter
            one of the listed values.
        agent_name (str | None): Name of the coordinator or subagent
            rendered in the panel title. Defaults to None.

    Returns:
        str: The human's response.

    Raises:
        EOFError: If stdin is closed.
    """
    console = Console()
    title = f"Human Input — {agent_name}" if agent_name else "Human Input"
    console.print(Panel(prompt, title=title, border_style="yellow"))
    if choices:
        return Prompt.ask(">", choices=choices, console=console)
    return Prompt.ask(">", console=console)


class HumanInputTool(BaseTool):
    """A tool that pauses execution to collect input from a human operator.

    The LLM calls this tool when it needs clarification, a decision, or
    additional information that cannot be inferred from the task alone.
    Execution blocks until the human responds.
    """

    @property
    def name(self) -> str:
        """Name of the human-input tool."""
        return "from_scratch__human_input"

    @property
    def description(self) -> str:
        """Description of the human-input tool."""
        return (
            "Ask the human operator a question and wait for their response. "
            "Use this tool when you need clarification or additional "
            "information that is not available from the task context. "
            "Optionally provide a list of choices to constrain the response."
        )

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for human input parameters."""
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "The question or prompt to present to the human."
                    ),
                },
                "choices": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of valid responses. When provided, "
                        "the human is re-prompted until they enter one of "
                        "the listed values."
                    ),
                },
            },
            "required": ["prompt"],
        }

    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Display a prompt to the human operator and return their response.

        Blocks until the operator submits a valid response via stdin. When
        ``choices`` is provided, re-prompts until the response matches one
        of the allowed values.

        Meant to be called by an ``LLMAgent``, which runs sync tools in
        a worker thread. There, Ctrl+C at the prompt cancels the run:
        the interrupt never reaches the prompt as ``KeyboardInterrupt``.

        Args:
            tool_call (ToolCall): The tool call containing the ``prompt``
                argument and optional ``choices`` list.
            *args (Any): Additional positional arguments (unused).
            **kwargs (Any): Additional keyword arguments (unused).

        Returns:
            ToolCallResult: The human's response as the content.
        """
        if validation_error_details := validate_tool_call_arguments(
            tool_call,
            self.parameters_json_schema,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(validation_error_details),
                error=True,
            )

        prompt = tool_call.arguments["prompt"]
        choices: list[str] | None = tool_call.arguments.get("choices")
        try:
            response = _prompt_human(prompt, choices)
        except EOFError:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content="No input received (stdin closed).",
                error=True,
            )
        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=response,
        )


class SharedConsoleHumanInputTool(AsyncBaseTool):
    """Async human-input tool safe under concurrent tool execution.

    Drop-in async replacement for ``HumanInputTool`` for use in
    multi-agent systems where ``asyncio.gather`` may run tools
    concurrently. The class-level lock serializes all prompts to a
    single stdin so concurrent agents take turns rather than racing.

    The optional ``agent_name`` label is rendered in the panel title so
    the operator knows which agent is asking — the coordinator or one
    of its subagents. Typically set to ``SubAgentSpec.name`` for a
    subagent, or left ``None`` for the coordinator.

    One console lock is shared by all instances, including instances
    of subclasses, so concurrent agents take turns at a single stdin
    rather than racing. The lock is created on first use and belongs
    to the running event loop, because an ``asyncio.Lock`` cannot be
    shared between event loops. On every supported Python version
    (3.11 to 3.13) a lock is bound to the loop in which a caller first
    has to wait for it, and from then on it raises
    ``RuntimeError: ... is bound to a different event loop`` when a
    caller in another loop has to wait for it.

    A lock created once at class level would therefore break a
    program that prompts concurrently in one ``asyncio.run()`` and
    then again in a second ``asyncio.run()``. ``_get_console_lock()``
    avoids this by replacing the lock whenever the running loop is not
    the one the current lock was created in.

    Only one active event loop at a time is supported. Event loops
    one after another are fine, as with successive ``asyncio.run()``
    calls. If two event loops prompt at the same time, in different
    threads, each one replaces the other's lock, and prompts can
    overlap even within a single loop.

    Attributes:
        agent_name (str | None): Label shown in the panel title, e.g.
            ``"Human Input — researcher"``. ``None`` renders the
            default ``"Human Input"`` title.
    """

    # One lock for all instances, since they share one stdin. It is
    # created lazily, per running event loop. See the class docstring.
    _console_lock: ClassVar[asyncio.Lock | None] = None
    _console_lock_loop: ClassVar[asyncio.AbstractEventLoop | None] = None

    def __init__(self, agent_name: str | None = None) -> None:
        """Initialize with an optional agent-name label.

        Args:
            agent_name (str | None): Name of the coordinator or
                subagent rendered in the panel title. Defaults to
                None.
        """
        self.agent_name = agent_name

    @staticmethod
    def _get_console_lock() -> asyncio.Lock:
        """Return the console lock of the running event loop.

        The lock is stored on ``SharedConsoleHumanInputTool`` itself,
        not on the calling class, so subclasses share it too. There is
        no ``await`` between the check and the assignment, so two
        coroutines in one loop always get the same lock.

        Returns:
            asyncio.Lock: The lock shared by all instances in the
                running event loop.
        """
        cls = SharedConsoleHumanInputTool
        loop = asyncio.get_running_loop()
        if cls._console_lock is None or cls._console_lock_loop is not loop:
            cls._console_lock = asyncio.Lock()
            cls._console_lock_loop = loop
        return cls._console_lock

    @property
    def name(self) -> str:
        """Name of the shared-console human-input tool."""
        return "from_scratch__human_input"

    @property
    def description(self) -> str:
        """Description of the shared-console human-input tool."""
        return (
            "Ask the human operator a question and wait for their response. "
            "Use this tool when you need clarification or additional "
            "information that is not available from the task context. "
            "Optionally provide a list of choices to constrain the response."
        )

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for human input parameters."""
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "The question or prompt to present to the human."
                    ),
                },
                "choices": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of valid responses. When provided, "
                        "the human is re-prompted until they enter one of "
                        "the listed values."
                    ),
                },
            },
            "required": ["prompt"],
        }

    async def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Acquire the console lock, then prompt the human in a thread.

        Serializes concurrent prompts via the console lock and runs
        ``_prompt_human`` in a worker thread so the event loop stays free
        while waiting for stdin.

        Ctrl+C at the prompt cancels the run: the prompt is in a worker
        thread, so the interrupt never reaches it as
        ``KeyboardInterrupt``.

        Args:
            tool_call (ToolCall): The tool call containing the ``prompt``
                argument and optional ``choices`` list.
            *args (Any): Additional positional arguments (unused).
            **kwargs (Any): Additional keyword arguments (unused).

        Returns:
            ToolCallResult: The human's response as the content.
        """
        if validation_error_details := validate_tool_call_arguments(
            tool_call,
            self.parameters_json_schema,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(validation_error_details),
                error=True,
            )

        prompt = tool_call.arguments["prompt"]
        choices: list[str] | None = tool_call.arguments.get("choices")
        try:
            async with self._get_console_lock():
                response = await asyncio.to_thread(
                    _prompt_human,
                    prompt,
                    choices,
                    self.agent_name,
                )
        except EOFError:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content="No input received (stdin closed).",
                error=True,
            )
        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=response,
        )
