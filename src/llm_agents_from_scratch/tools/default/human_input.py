"""Human in the loop via HumanInputTool and SharedConsoleHumanInputTool."""

import asyncio
import json
import threading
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
    concurrently. One class-level lock serializes all prompts to a
    single stdin so concurrent agents take turns rather than racing.

    The optional ``agent_name`` label is rendered in the panel title so
    the operator knows which agent is asking — the coordinator or one
    of its subagents. Typically set to ``SubAgentSpec.name`` for a
    subagent, or left ``None`` for the coordinator.

    The class-level ``_console_lock`` is a ``threading.Lock`` shared
    by all instances, including instances of subclasses. It is
    acquired in the worker thread, where stdin is read, and not in
    the coroutine that awaits the thread. The lock is therefore
    released only when the read returns, so two prompts never
    overlap, even if a call is cancelled.

    A call that is cancelled while it waits for its turn does not
    show its prompt: ``__call__`` sets a ``threading.Event``, and the
    worker thread checks it right after acquiring the lock. This is
    best effort. A cancellation that arrives just after the check
    still shows the prompt.

    Known limits:

    - A thread cannot be cancelled. A prompt that is already on
      screen when its call is cancelled stays open, holding the
      console, until the human answers it. The answer is discarded.
    - Each prompt waiting for its turn holds a worker thread from the
      default pool, which sync tools also use. That is acceptable for
      a handful of agents.

    Attributes:
        agent_name (str | None): Label shown in the panel title, e.g.
            ``"Human Input — researcher"``. ``None`` renders the
            default ``"Human Input"`` title.
    """

    # One lock for all instances, since they share one stdin. It is
    # held in the worker thread. See the class docstring.
    _console_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, agent_name: str | None = None) -> None:
        """Initialize with an optional agent-name label.

        Args:
            agent_name (str | None): Name of the coordinator or
                subagent rendered in the panel title. Defaults to
                None.
        """
        self.agent_name = agent_name

    def _prompt_with_lock(
        self,
        prompt: str,
        choices: list[str] | None,
        cancelled: threading.Event,
    ) -> str:
        """Wait for the console, then prompt the human.

        Runs in a worker thread. The lock is named on
        ``SharedConsoleHumanInputTool`` so that subclasses share it.

        Args:
            prompt (str): The question or prompt to present to the
                human.
            choices (list[str] | None): Optional list of valid
                responses.
            cancelled (threading.Event): Set by ``__call__`` when the
                call is cancelled. If it is set by the time the lock
                is acquired, the human is not prompted.

        Returns:
            str: The human's response, or an empty string if the call
                was cancelled while waiting for the console.

        Raises:
            EOFError: If stdin is closed.
        """
        with SharedConsoleHumanInputTool._console_lock:
            if cancelled.is_set():
                return ""
            return _prompt_human(prompt, choices, self.agent_name)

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
        """Prompt the human in a worker thread, one prompt at a time.

        Runs ``_prompt_with_lock`` in a worker thread so the event
        loop stays free while waiting for stdin. That method holds
        ``_console_lock`` for as long as the prompt is open.

        Ctrl+C at the prompt cancels the run: the prompt is in a worker
        thread, so the interrupt never reaches it as
        ``KeyboardInterrupt``. On cancellation the ``cancelled`` event
        tells a worker thread that is still waiting for the console
        not to prompt.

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
        cancelled = threading.Event()
        try:
            response = await asyncio.to_thread(
                self._prompt_with_lock,
                prompt,
                choices,
                cancelled,
            )
        except asyncio.CancelledError:
            cancelled.set()
            raise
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
