"""End-to-end coverage for a message that names an existing task.

``LLMAgentA2AExecutor`` and ``StreamingLLMAgentA2AExecutor`` start a
fresh rollout per run, so neither can continue a task. These tests
drive the real SDK request-handler stack (``DefaultRequestHandler`` ->
its producer loop -> ``InMemoryTaskStore``) to pin down what a client
actually receives, since that depends on SDK behavior a bare call to
``execute()`` cannot show:

* While a run is in flight, the SDK queues a second message for the
  same task rather than calling ``execute()`` concurrently. It calls
  ``execute()`` for it only once the first run has returned, with
  ``context.current_task`` set. The task is terminal by then, so the
  SDK drops whatever that second call publishes and the second client
  receives the first run's result.
* For a task that is non-terminal in the store with no run in flight,
  ``execute()`` is called straight away with ``context.current_task``
  set, and what it publishes is what the client receives.

Only the LLM is a fake, gated so a run stays in flight until released.
"""

import asyncio
from typing import Any, Sequence

import pytest
from a2a.server.agent_execution import AgentExecutor
from a2a.server.context import ServerCallContext
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types.a2a_pb2 import (
    Message,
    Part,
    Role,
    SendMessageRequest,
    Task,
    TaskState,
    TaskStatus,
)

from llm_agents_from_scratch.a2a.server.constants import (
    CONTINUE_NOT_SUPPORTED,
)
from llm_agents_from_scratch.a2a.server.executor import (
    LLMAgentA2AExecutor,
    build_agent_card,
)
from llm_agents_from_scratch.a2a.server.streaming_executor import (
    StreamingLLMAgentA2AExecutor,
)
from llm_agents_from_scratch.agent.llm_agent import LLMAgent
from llm_agents_from_scratch.base.llm import BaseLLM, StructuredOutputType
from llm_agents_from_scratch.base.tool import Tool
from llm_agents_from_scratch.data_structures import (
    ChatMessage,
    CompleteResult,
    ToolCallResult,
)

EXECUTORS = [LLMAgentA2AExecutor, StreamingLLMAgentA2AExecutor]


class _GatedLLM(BaseLLM):
    """An LLM that waits for ``gate`` and counts the rollouts it serves.

    Attributes:
        gate: Released by the test to let in-flight runs finish.
        rollouts: Number of ``chat()`` calls, one per rollout here since
            every run takes a single step.
    """

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.rollouts = 0

    async def complete(self, prompt: str, **kwargs: Any) -> CompleteResult:
        return CompleteResult(response="mock", full_response="mock")

    async def structured_output(
        self,
        prompt: str,
        mdl: type[StructuredOutputType],
        **kwargs: Any,
    ) -> StructuredOutputType:
        await self.gate.wait()
        return mdl(kind="final_result", content="")

    async def chat(
        self,
        input: str,
        chat_history: Sequence[ChatMessage] | None = None,
        tools: Sequence[Tool] | None = None,
        **kwargs: Any,
    ) -> tuple[ChatMessage, ChatMessage]:
        self.rollouts += 1
        await self.gate.wait()
        return (
            ChatMessage(role="user", content=input),
            ChatMessage(role="assistant", content=f"answer to: {input}"),
        )

    async def continue_chat_with_tool_results(
        self,
        tool_call_results: Sequence[ToolCallResult],
        chat_history: Sequence[ChatMessage],
        tools: Sequence[Tool] | None = None,
        **kwargs: Any,
    ) -> tuple[list[ChatMessage], ChatMessage]:
        raise AssertionError("unreachable")


class _CountingExecutorMixin:
    """Records each ``execute()`` call and whether it named a task."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.execute_calls: list[bool] = []

    async def execute(self, context: Any, event_queue: Any) -> None:
        self.execute_calls.append(context.current_task is not None)
        await super().execute(context, event_queue)  # type: ignore[misc]


def _counting(executor_cls: type[AgentExecutor], llm: BaseLLM) -> Any:
    counting_cls = type(
        f"Counting{executor_cls.__name__}",
        (_CountingExecutorMixin, executor_cls),
        {},
    )
    return counting_cls(agent=LLMAgent(llm=llm))


def _handler(
    executor: AgentExecutor,
    store: InMemoryTaskStore,
) -> DefaultRequestHandler:
    return DefaultRequestHandler(
        agent_executor=executor,
        task_store=store,
        agent_card=build_agent_card(
            name="continue-task",
            description="continue-task",
            url="http://localhost:9999/",
        ),
    )


def _request(
    message_id: str,
    text: str,
    task_id: str | None = None,
    context_id: str | None = None,
) -> SendMessageRequest:
    message = Message(
        message_id=message_id,
        role=Role.ROLE_USER,
        parts=[Part(text=text)],
    )
    if task_id is not None:
        message.task_id = task_id
    if context_id is not None:
        message.context_id = context_id
    return SendMessageRequest(message=message)


async def _wait_for(predicate: Any, timeout: float = 5.0) -> Any:
    async def _poll() -> Any:
        while True:
            value = predicate()
            if asyncio.iscoroutine(value):
                value = await value
            if value:
                return value
            await asyncio.sleep(0.001)

    return await asyncio.wait_for(_poll(), timeout=timeout)


@pytest.mark.asyncio
@pytest.mark.parametrize("executor_cls", EXECUTORS)
async def test_second_message_while_first_run_is_in_flight(
    executor_cls: type[AgentExecutor],
) -> None:
    """Tests a same-task message sent mid-run starts no second rollout.

    The SDK holds the second message until the first run returns, so
    the in-flight ``TaskHandler`` is never replaced. Both clients get
    the first run's completed task.
    """
    llm = _GatedLLM()
    executor = _counting(executor_cls, llm)
    store = InMemoryTaskStore()
    handler = _handler(executor, store)
    ctx = ServerCallContext()

    first = asyncio.create_task(
        handler.on_message_send(_request("m1", "first"), ctx),
    )
    try:
        await _wait_for(lambda: executor._task_handlers)
        task_id = next(iter(executor._task_handlers))
        in_flight = executor._task_handlers[task_id]
        stored = await _wait_for(lambda: store.get(task_id, ctx))

        second = asyncio.create_task(
            handler.on_message_send(
                _request("m2", "second", task_id, stored.context_id),
                ctx,
            ),
        )
        # Give the SDK every chance to call execute() a second time.
        await asyncio.sleep(0.1)
        assert executor.execute_calls == [False]
        assert not second.done()
        assert executor._task_handlers == {task_id: in_flight}

        llm.gate.set()
        first_result, second_result = await asyncio.wait_for(
            asyncio.gather(first, second),
            timeout=5,
        )
    finally:
        llm.gate.set()
        await handler.aclose()

    assert llm.rollouts == 1
    assert not executor._task_handlers
    for result in (first_result, second_result):
        assert isinstance(result, Task)
        assert result.id == task_id
        assert result.status.state == TaskState.TASK_STATE_COMPLETED
        assert result.artifacts[0].parts[0].text == "answer to: first"


@pytest.mark.asyncio
@pytest.mark.parametrize("executor_cls", EXECUTORS)
async def test_message_for_stored_non_terminal_task_is_rejected(
    executor_cls: type[AgentExecutor],
) -> None:
    """Tests a message naming a stored working task is rejected."""
    llm = _GatedLLM()
    llm.gate.set()
    executor = _counting(executor_cls, llm)
    store = InMemoryTaskStore()
    handler = _handler(executor, store)
    ctx = ServerCallContext()
    await store.save(
        Task(
            id="existing",
            context_id="c1",
            status=TaskStatus(state=TaskState.TASK_STATE_WORKING),
        ),
        ctx,
    )

    try:
        result = await asyncio.wait_for(
            handler.on_message_send(
                _request("m1", "continue", "existing", "c1"),
                ctx,
            ),
            timeout=5,
        )
    finally:
        await handler.aclose()

    assert executor.execute_calls == [True]
    assert llm.rollouts == 0
    assert not executor._task_handlers
    assert isinstance(result, Task)
    assert result.status.state == TaskState.TASK_STATE_REJECTED
    assert result.status.message.parts[0].text == CONTINUE_NOT_SUPPORTED
    assert not result.artifacts
    persisted = await store.get("existing", ctx)
    assert persisted is not None
    assert persisted.status.state == TaskState.TASK_STATE_REJECTED
