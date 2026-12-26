"""Unit tests for StreamingLLMAgentA2AExecutor."""

import asyncio
import logging
from collections.abc import Callable
from unittest.mock import MagicMock, patch

import pytest
from a2a.server.events import EventQueueLegacy
from a2a.types import Message, Part, TaskState, TaskStatus
from a2a.types import Role as A2ARole
from a2a.types import Task as A2ATask
from a2a.utils.errors import TaskNotFoundError

from llm_agents_from_scratch import LLMAgent
from llm_agents_from_scratch.a2a.server.constants import (
    CONTINUE_NOT_SUPPORTED,
    TASK_FAILED_TEMPLATE,
)
from llm_agents_from_scratch.a2a.server.streaming_executor import (
    StreamingLLMAgentA2AExecutor,
)
from llm_agents_from_scratch.base.llm import BaseLLM
from llm_agents_from_scratch.data_structures import Task, TaskResult, TaskStep


def _context(
    task_id: str = "t1",
    context_id: str = "c1",
    instruction: str = "do the thing",
    current_task: object | None = None,
) -> MagicMock:
    context = MagicMock()
    context.task_id = task_id
    context.context_id = context_id
    context.current_task = current_task
    context.message = Message(
        role=A2ARole.ROLE_USER,
        parts=[Part(text=instruction)],
        task_id=task_id,
        context_id=context_id,
    )
    context.get_user_input.return_value = instruction
    return context


async def _drain(queue: EventQueueLegacy, timeout: float = 0.5) -> list:
    events = []
    try:
        while True:
            events.append(
                await asyncio.wait_for(queue.dequeue_event(), timeout=timeout),
            )
    except asyncio.TimeoutError:
        pass
    return events


async def _wait_until(predicate: Callable[[], bool]) -> None:
    while not predicate():
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_execute_completes_task(mock_llm: BaseLLM) -> None:
    """Tests a successful run publishes COMPLETED with the result artifact."""
    agent = LLMAgent(llm=mock_llm)
    executor = StreamingLLMAgentA2AExecutor(agent=agent)
    queue = EventQueueLegacy()
    context = _context()

    with patch.object(LLMAgent.TaskHandler, "get_next_step") as mock_next_step:
        mock_next_step.side_effect = [
            TaskStep(task_id="x", instruction="step 1"),
            TaskStep(task_id="x", instruction="step 2"),
            TaskResult(task_id="x", content="the answer"),
        ]
        await executor.execute(context, queue)

    events = await _drain(queue)

    statuses = [e.status.state for e in events if hasattr(e, "status")]
    assert TaskState.TASK_STATE_COMPLETED in statuses
    working_count = sum(
        1 for s in statuses if s == TaskState.TASK_STATE_WORKING
    )
    num_steps = 2
    updates_per_step = 2  # planned instruction + step result
    # +1 for start_work()'s own WORKING update.
    assert working_count == 1 + num_steps * updates_per_step
    artifacts = [e for e in events if hasattr(e, "artifact")]
    assert len(artifacts) == 1
    assert artifacts[0].artifact.parts[0].text == "the answer"
    assert context.task_id not in executor._task_handlers


@pytest.mark.asyncio
async def test_execute_enqueues_new_task_when_no_current_task(
    mock_llm: BaseLLM,
) -> None:
    """Tests a Task event is enqueued when context.current_task is None."""
    agent = LLMAgent(llm=mock_llm)
    executor = StreamingLLMAgentA2AExecutor(agent=agent)
    queue = EventQueueLegacy()
    context = _context(current_task=None)

    with patch.object(LLMAgent.TaskHandler, "get_next_step") as mock_next_step:
        mock_next_step.side_effect = [
            TaskStep(task_id="x", instruction="do the thing"),
            TaskResult(task_id="x", content="the answer"),
        ]
        await executor.execute(context, queue)

    events = await _drain(queue)

    task_events = [e for e in events if type(e).__name__ == "Task"]
    assert len(task_events) == 1
    assert task_events[0].id == "t1"


@pytest.mark.asyncio
async def test_execute_rejects_when_current_task_set(
    mock_llm: BaseLLM,
) -> None:
    """Tests a message for an existing task is rejected, with no rollout."""
    agent = LLMAgent(llm=mock_llm)
    executor = StreamingLLMAgentA2AExecutor(agent=agent)
    in_flight = MagicMock()
    executor._task_handlers["t1"] = in_flight
    queue = EventQueueLegacy()
    existing_task = A2ATask(
        id="t1",
        context_id="c1",
        status=TaskStatus(state=TaskState.TASK_STATE_WORKING),
    )
    context = _context(current_task=existing_task)

    with patch.object(LLMAgent, "run_supervised") as mock_run:
        await executor.execute(context, queue)

    events = await _drain(queue)

    mock_run.assert_not_called()
    assert executor._task_handlers == {"t1": in_flight}
    assert [type(e).__name__ for e in events] == ["TaskStatusUpdateEvent"]
    status = events[0].status
    assert status.state == TaskState.TASK_STATE_REJECTED
    assert status.message.parts[0].text == CONTINUE_NOT_SUPPORTED


@pytest.mark.asyncio
async def test_execute_raises_on_missing_message_when_no_current_task(
    mock_llm: BaseLLM,
) -> None:
    """Tests a missing Message raises when there's no current_task to resume."""
    executor = StreamingLLMAgentA2AExecutor(agent=LLMAgent(llm=mock_llm))
    context = _context()
    context.message = None

    with pytest.raises(ValueError, match="user's Message"):
        await executor.execute(context, EventQueueLegacy())


@pytest.mark.asyncio
async def test_execute_maps_exception_to_failed(
    mock_llm: BaseLLM,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tests a failed run sends a generic message and logs the exception."""
    agent = LLMAgent(llm=mock_llm)
    executor = StreamingLLMAgentA2AExecutor(agent=agent)
    queue = EventQueueLegacy()
    context = _context()
    secret = "boom at /srv/internal/path"

    with (
        caplog.at_level(logging.ERROR),
        patch.object(LLMAgent.TaskHandler, "get_next_step") as mock_next_step,
    ):
        mock_next_step.side_effect = RuntimeError(secret)
        await executor.execute(context, queue)

    events = await _drain(queue)

    failed = [
        e.status
        for e in events
        if hasattr(e, "status")
        and e.status.state == TaskState.TASK_STATE_FAILED
    ]
    assert len(failed) == 1
    assert failed[0].message.parts[0].text == TASK_FAILED_TEMPLATE.format(
        error_type="RuntimeError",
    )
    assert all(secret not in str(e) for e in events)
    assert "A2A task t1 failed." in caplog.text
    assert secret in caplog.text
    assert context.task_id not in executor._task_handlers


@pytest.mark.asyncio
async def test_execute_maps_setup_exception_to_failed(
    mock_llm: BaseLLM,
) -> None:
    """Tests a failure while starting the run is also reported generically."""
    executor = StreamingLLMAgentA2AExecutor(agent=LLMAgent(llm=mock_llm))
    queue = EventQueueLegacy()
    context = _context()
    secret = "boom at /srv/internal/path"

    with patch.object(LLMAgent, "run_supervised") as mock_run:
        mock_run.side_effect = RuntimeError(secret)
        await executor.execute(context, queue)

    events = await _drain(queue)

    failed = [
        e.status
        for e in events
        if hasattr(e, "status")
        and e.status.state == TaskState.TASK_STATE_FAILED
    ]
    assert len(failed) == 1
    assert failed[0].message.parts[0].text == TASK_FAILED_TEMPLATE.format(
        error_type="RuntimeError",
    )
    assert all(secret not in str(e) for e in events)
    assert context.task_id not in executor._task_handlers


@pytest.mark.asyncio
async def test_cancel_raises_task_not_found_for_unknown_id(
    mock_llm: BaseLLM,
) -> None:
    """Tests cancelling an untracked task_id raises TaskNotFoundError."""
    executor = StreamingLLMAgentA2AExecutor(agent=LLMAgent(llm=mock_llm))
    context = _context(task_id="unknown")

    with pytest.raises(TaskNotFoundError):
        await executor.cancel(context, EventQueueLegacy())


@pytest.mark.asyncio
async def test_cancel_raises_on_missing_task_id(mock_llm: BaseLLM) -> None:
    """Tests a missing task_id raises before any lookup."""
    executor = StreamingLLMAgentA2AExecutor(agent=LLMAgent(llm=mock_llm))
    context = _context(task_id=None)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="task_id or context_id"):
        await executor.cancel(context, EventQueueLegacy())


@pytest.mark.asyncio
async def test_execute_propagates_cancellation_mid_run(
    mock_llm: BaseLLM,
) -> None:
    """Tests execute() propagates cancellation of its own producer task.

    Unlike LLMAgentA2AExecutor, execute()'s step loop awaits
    get_next_step()/run_step() directly rather than a background-task-
    driven task_handler, so there's nothing for cancel() itself to
    interrupt -- the interruption comes from the SDK cancelling the
    producer task running execute() (here, execute_task) before it
    ever calls cancel(). This mirrors that ordering directly.
    """
    agent = LLMAgent(llm=mock_llm)
    executor = StreamingLLMAgentA2AExecutor(agent=agent)
    queue = EventQueueLegacy()
    context = _context()

    async def _hang(*args: object, **kwargs: object) -> None:
        await asyncio.sleep(300)

    with patch.object(LLMAgent.TaskHandler, "get_next_step") as mock_next_step:
        mock_next_step.side_effect = _hang
        execute_task = asyncio.create_task(executor.execute(context, queue))
        await asyncio.wait_for(
            _wait_until(lambda: "t1" in executor._task_handlers),
            timeout=1,
        )

        execute_task.cancel()
        await executor.cancel(context, queue)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(execute_task, timeout=1)

    assert execute_task.cancelled()
    assert "t1" not in executor._task_handlers

    events = await _drain(queue)
    statuses = [e.status.state for e in events if hasattr(e, "status")]
    assert TaskState.TASK_STATE_CANCELED in statuses


@pytest.mark.asyncio
async def test_cancel_cancels_in_flight_task(mock_llm: BaseLLM) -> None:
    """Tests cancel() settles the tracked task_handler, publishes CANCELED."""
    agent = LLMAgent(llm=mock_llm)
    executor = StreamingLLMAgentA2AExecutor(agent=agent)
    queue = EventQueueLegacy()

    task_handler = await agent.run_supervised(Task(instruction="hang forever"))
    executor._task_handlers["t1"] = task_handler

    context = _context()
    await executor.cancel(context, queue)

    assert task_handler.done()
    assert task_handler.cancelled()

    events = await _drain(queue)
    statuses = [e.status.state for e in events if hasattr(e, "status")]
    assert TaskState.TASK_STATE_CANCELED in statuses
