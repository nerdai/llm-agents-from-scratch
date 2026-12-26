"""LLMAgentA2AExecutor — wraps inbound A2A tasks for an LLMAgent."""

import asyncio

import a2a.helpers as a2a_helpers
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentCardSignature,
    AgentInterface,
    AgentProvider,
    AgentSkill,
    SecurityRequirement,
    SecurityScheme,
)
from a2a.utils.constants import PROTOCOL_VERSION_1_0, TransportProtocol
from a2a.utils.errors import TaskNotFoundError

from llm_agents_from_scratch.a2a.server.constants import (
    CONTINUE_NOT_SUPPORTED,
    TASK_FAILED_TEMPLATE,
)
from llm_agents_from_scratch.agent.llm_agent import LLMAgent
from llm_agents_from_scratch.data_structures import Task
from llm_agents_from_scratch.logger import get_logger

logger = get_logger(__name__)


class LLMAgentA2AExecutor(AgentExecutor):
    """Wraps inbound A2A tasks for an ``LLMAgent``.

    Per request: ``RequestContext`` -> ``Task(instruction=...)`` ->
    ``await agent.run()`` -> ``Artifact``. Results live in
    ``task.artifacts``, not in messages — the A2A v1.0 spec reserves
    messages for communication and artifacts for outputs.

    Every dispatch runs to completion or failure in one shot; there is
    no ``input_required`` support on this (server) side. §8.5's channel
    problem was already answered in Ch9 by dissolution (subagents run
    in-process, same terminal), so implementing a non-terminal
    ``SendMessage`` return here would mostly pay off a forward
    reference already paid — a named skip, alongside streaming,
    ``contextId``, auth, and push notifications. This does not affect
    ``UseA2AAgentTool`` (client side): resuming a task a *peer* parked
    in ``input_required`` is a different, much cheaper problem, and is
    in scope there.

    No concurrency limit: the SDK invokes ``execute()`` once per
    task_id with no cap on how many run at once — two clients dispatching
    at the same moment get two independent ``ActiveTask``s and two
    genuinely concurrent calls into this executor (the SDK only
    serializes repeat calls for the *same* task_id, not across
    different ones). Nothing here bounds how many concurrent
    ``agent.run()`` calls fan out to the backing LLM. Production use
    serving real traffic should guard this — e.g. an ``asyncio.
    Semaphore`` acquired at the top of ``execute()`` — left as a
    callout rather than built in, to keep this an educational
    framework rather than a production-hardened one.

    Attributes:
        agent (LLMAgent): The agent this executor serves.
        _task_handlers (dict[str, LLMAgent.TaskHandler]): In-flight
            runs, keyed by task_id. ``execute()`` and ``cancel()`` are
            separate calls with no shared local state connecting
            them — this registry is what lets ``cancel()`` find the
            specific ``TaskHandler`` a concurrent ``execute()`` call
            (for a different task_id) is driving. Entries are added
            when a run starts and removed in ``execute()``'s
            ``finally`` once that task settles.
    """

    def __init__(self, agent: LLMAgent) -> None:
        """Initialize with the agent to serve.

        Args:
            agent (LLMAgent): The agent to wrap inbound A2A tasks for.
        """
        self.agent = agent
        self._task_handlers: dict[str, LLMAgent.TaskHandler] = {}

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Runs the agent on the caller's instruction to completion.

        Only ``Exception`` is caught below, deliberately not
        ``BaseException``: ``asyncio.CancelledError`` (raised here when
        ``cancel()`` cancels ``task_handler``) must propagate uncaught.
        The SDK's own producer loop wrapping this call has its own
        ``except CancelledError`` that closes the event queue and lets
        the producer task actually terminate. Catching and returning
        normally here instead would make ``execute()`` look like it
        finished successfully, leaving that producer task running —
        parked awaiting a request that will never come.

        A run that raises, including while the agent is setting the run
        up, is reported ``TASK_STATE_FAILED`` with a generic message
        naming only the exception type (``TASK_FAILED_TEMPLATE``). The
        exception text can hold internal paths, URLs or provider error
        details, so it is never sent to the remote caller; the full
        exception is logged server-side with the A2A task id instead.

        Continuing an existing task is not supported: every run starts a
        fresh rollout, so there is nothing to resume. When
        ``context.current_task`` is set (the message names a task the
        server already holds), no rollout starts and the task is
        reported ``TASK_STATE_REJECTED`` with a message saying so.

        Args:
            context (RequestContext): The request context containing
                the task instruction.
            event_queue (EventQueue): The queue to publish task
                status/artifact events to.
        """
        if context.current_task:
            a2a_task = context.current_task
            updater = TaskUpdater(event_queue, a2a_task.id, a2a_task.context_id)
            await updater.reject(
                message=updater.new_agent_message(
                    [a2a_helpers.new_text_part(CONTINUE_NOT_SUPPORTED)],
                ),
            )
            return

        if context.message is None:
            raise ValueError(
                "RequestContext is missing the user's Message.",
            )
        a2a_task = a2a_helpers.new_task_from_user_message(context.message)
        await event_queue.enqueue_event(a2a_task)

        updater = TaskUpdater(event_queue, a2a_task.id, a2a_task.context_id)
        await updater.submit()
        await updater.start_work()

        instruction = context.get_user_input()
        try:
            task_handler = self.agent.run(Task(instruction=instruction))
            self._task_handlers[a2a_task.id] = task_handler
            result = await task_handler
        except Exception as e:
            logger.exception("A2A task %s failed.", a2a_task.id)
            failure = TASK_FAILED_TEMPLATE.format(error_type=type(e).__name__)
            await updater.failed(
                message=updater.new_agent_message(
                    [a2a_helpers.new_text_part(failure)],
                ),
            )
            return
        finally:
            self._task_handlers.pop(a2a_task.id, None)

        await updater.add_artifact(
            parts=[a2a_helpers.new_text_part(result.content)],
            name="task_result",
        )
        await updater.complete()

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Cancels the agent run backing an in-flight task.

        Args:
            context (RequestContext): The request context naming the
                task to cancel.
            event_queue (EventQueue): The queue to publish the
                cancellation status update to.

        Raises:
            TaskNotFoundError: If ``context.task_id`` names no
                in-flight task on this executor.
        """
        if context.task_id is None or context.context_id is None:
            raise ValueError(
                "RequestContext is missing a task_id or context_id.",
            )
        task_handler = self._task_handlers.get(context.task_id)
        if task_handler is None:
            raise TaskNotFoundError(
                f"No in-flight task found for id '{context.task_id}'.",
            )

        # Publish CANCELED before anything else, so a live streaming
        # subscriber sees it promptly. As of a2a-sdk 1.1.4,
        # ActiveTask.cancel() awaits this whole method to completion
        # before it cancels its own producer task (the one running
        # execute()) -- see its "Await the executor's cancel before
        # cancelling the producer" comment in active_task.py -- so
        # event_queue is not being torn down underneath this call the
        # way it was on 1.1.2, where the producer was already
        # cancelled before this method ran. a2a-sdk 1.1.4 also now
        # force-writes a CANCELED fallback to the task store if the
        # task is still non-terminal once the whole call returns, so
        # a dropped publish here would no longer leave the caller
        # stuck on a stale status either way. Confirmed live via a
        # real SDK producer loop: task_handler and background_task
        # are both still unsettled (`.done()` is False for both) at
        # the moment this method is entered.
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel()

        # TaskHandler is a plain asyncio.Future manually driven by
        # _process_loop -- cancelling background_task alone stops the
        # work but never settles task_handler itself (its except
        # Exception clause doesn't catch CancelledError), so anything
        # awaiting it would hang. Settle both, in order.
        #
        # As of a2a-sdk 1.1.4 (see the note above), this is the call
        # that actually stops the in-flight work: neither task_handler
        # nor background_task has been touched by the SDK by the time
        # this method runs, so without it the agent loop would keep
        # running after cancel() returns, orphaned under a task the
        # SDK is about to mark terminal regardless.
        task_handler.background_task.cancel()
        try:  # noqa: SIM105
            await task_handler.background_task
        except asyncio.CancelledError:
            pass
        if not task_handler.done():
            task_handler.cancel()


def build_agent_card(  # noqa: PLR0913, PLR0917
    name: str,
    description: str,
    url: str,
    version: str = "0.1.0",
    skills: list[AgentSkill] | None = None,
    provider: AgentProvider | None = None,
    documentation_url: str | None = None,
    security_schemes: dict[str, SecurityScheme] | None = None,
    security_requirements: list[SecurityRequirement] | None = None,
    signatures: list[AgentCardSignature] | None = None,
    icon_url: str | None = None,
) -> AgentCard:
    """Builds an ``AgentCard`` for serving an ``LLMAgentA2AExecutor``.

    A plain function returning the SDK's own type rather than a class
    of ours, so readers keep the protocol's vocabulary. Necessarily
    opinionated, not a neutral general-purpose ``AgentCard``
    constructor: its job is a card that's honest about what
    ``LLMAgentA2AExecutor`` specifically does, so every field
    describing executor *behavior* is fixed rather than exposed as a
    parameter — ``supported_interfaces`` is always a single
    JSON-RPC/v1.0 entry at ``url`` (the only transport
    ``DefaultRequestHandler``/``LLMAgentA2AExecutor`` speak),
    ``default_input_modes``/``default_output_modes`` are always
    ``["text/plain"]`` (``execute()`` only extracts text via
    ``context.get_user_input()`` and only emits text via
    ``new_text_part``), and ``capabilities`` is always
    ``AgentCapabilities(streaming=False)`` (``execute()`` publishes
    only the final terminal state, no incremental updates — see
    ``StreamingLLMAgentA2AExecutor`` for the variant that streams
    incremental progress instead).
    Everything else — pure descriptive metadata that doesn't claim
    anything about what the executor *does* — mirrors ``AgentCard``
    directly.

    Args:
        name (str): The agent's name, shown to peers.
        description (str): The agent's description, shown to peers.
        url (str): The deployment URL this agent will be served at.
            Must be supplied by the caller — nothing in this framework
            can infer where an ``LLMAgentA2AExecutor`` will actually be
            deployed.
        version (str): The agent's version string. Defaults to
            ``"0.1.0"``.
        skills (list[AgentSkill] | None): The agent's declared skills.
            Defaults to an empty list.
        provider (AgentProvider | None): The agent's provider
            organisation. Defaults to unset.
        documentation_url (str | None): URL to the agent's
            documentation. Defaults to unset.
        security_schemes (dict[str, SecurityScheme] | None): Named
            security schemes the agent supports. Defaults to none.
        security_requirements (list[SecurityRequirement] | None):
            Security requirements callers must satisfy. Defaults to
            none.
        signatures (list[AgentCardSignature] | None): Cryptographic
            signatures over the card. Defaults to none.
        icon_url (str | None): URL to an icon representing the agent.
            Defaults to unset.

    Returns:
        AgentCard: The constructed card, with a single
            ``supported_interfaces`` entry advertising the JSON-RPC
            transport at ``url``.
    """
    return AgentCard(
        # fixed: describes LLMAgentA2AExecutor's actual behavior, not
        # passed through as a parameter
        supported_interfaces=[
            AgentInterface(
                url=url,
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version=PROTOCOL_VERSION_1_0,
            ),
        ],
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        capabilities=AgentCapabilities(streaming=False),
        # descriptive metadata only -- mirrors AgentCard directly
        name=name,
        description=description,
        version=version,
        skills=skills or [],
        provider=provider,
        documentation_url=documentation_url,
        security_schemes=security_schemes,
        security_requirements=security_requirements,
        signatures=signatures,
        icon_url=icon_url,
    )
