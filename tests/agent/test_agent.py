import asyncio
import contextlib
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from a2a.types import AgentCard, AgentInterface

from llm_agents_from_scratch.a2a import A2AAgentSpec
from llm_agents_from_scratch.agent import LLMAgent, LLMAgentBuilder
from llm_agents_from_scratch.base.llm import BaseLLM
from llm_agents_from_scratch.base.tool import BaseTool
from llm_agents_from_scratch.data_structures import (
    ApprovalResult,
    Episode,
    RejectedTaskResult,
)
from llm_agents_from_scratch.data_structures.agent import (
    Task,
    TaskResult,
    TaskStep,
    TaskStepResult,
)
from llm_agents_from_scratch.errors import (
    ApprovalNotReceivedError,
    LLMAgentError,
    MaxStepsReachedError,
    RecordMemoryError,
)
from llm_agents_from_scratch.memory.memory import Memory
from llm_agents_from_scratch.skills.constants import (
    EXPLICIT_SKILL_ACTIVATION_TEMPLATE,
    EXPLICIT_SKILL_ACTIVATION_WITH_PROMPT_TEMPLATE,
)
from llm_agents_from_scratch.subagents import SubAgentSpec


def test_init(mock_llm: BaseLLM) -> None:
    """Tests init of LLMAgent."""
    agent = LLMAgent(llm=mock_llm)

    assert agent.llm == mock_llm
    assert len(agent.tools) == 0


def test_init_raises_error_duplicated_tools(
    mock_llm: BaseLLM,
    _test_tool: BaseTool,
) -> None:
    """Tests init of LLMAgent."""
    with pytest.raises(LLMAgentError):
        LLMAgent(llm=mock_llm, tools=[_test_tool, _test_tool])


def test_add_tool(mock_llm: BaseLLM) -> None:
    """Tests add tool."""
    # arrange
    tool = MagicMock()
    agent = LLMAgent(llm=mock_llm)

    # act
    agent.add_tool(tool)

    # assert
    assert agent.tools == [tool]


def test_add_tool_raises_error(
    mock_llm: BaseLLM,
    _test_tool: BaseTool,
) -> None:
    """Tests add tool."""

    # arrange
    agent = LLMAgent(llm=mock_llm, tools=[_test_tool])

    with pytest.raises(LLMAgentError):
        agent.add_tool(_test_tool)


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests run method."""

    # arrange mocks
    task = Task(instruction="mock instruction")
    agent = LLMAgent(llm=mock_llm)

    mock_get_next_step.side_effect = [
        TaskStep(task_id=task.id_, instruction="mock step"),
        TaskStep(task_id=task.id_, instruction="another mock step"),
        TaskResult(task_id=task.id_, content="mock result"),
    ]

    # arrange
    agent = LLMAgent(llm=mock_llm)

    # act
    handler = agent.run(task)
    await handler

    # cleanup
    handler.background_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await handler.background_task
    assert str(handler.result()) == "mock result"
    expected_rollout = (
        "=== Task Step Start ===\n\n"
        "💬 assistant: My current instruction is 'mock step'\n\n"
        "💬 assistant: mock chat response\n\n"
        "=== Task Step End ===\n\n"
        "=== Task Step Start ===\n\n"
        "💬 assistant: My current instruction is 'another mock step'\n\n"
        "💬 assistant: mock chat response\n\n"
        "=== Task Step End ==="
    )
    assert handler.rollout == expected_rollout


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_exception(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests run method with exception."""
    err = RuntimeError("mock error")
    mock_get_next_step.side_effect = err

    # arrange
    agent = LLMAgent(llm=mock_llm)
    task = Task(instruction="mock instruction")

    # act
    handler = agent.run(task)
    await asyncio.sleep(0.1)  # Let it run

    assert handler.exception() == err


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_max_steps_reached_error(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests run method reaches max step."""

    # arrange
    task = Task(instruction="mock instruction")
    mock_get_next_step.side_effect = [
        TaskStep(
            instruction="mock 1",
            task_id=task.id_,
        ),
        TaskStep(
            instruction="mock 2",
            task_id=task.id_,
        ),
    ]
    agent = LLMAgent(llm=mock_llm)

    # act
    handler = agent.run(task, max_steps=1)
    await asyncio.sleep(0.1)  # Let it run

    assert isinstance(handler.exception(), MaxStepsReachedError)


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "run_step")
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_one_step_task_completes_with_max_steps_one(
    mock_get_next_step: AsyncMock,
    mock_run_step: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests max_steps=N lets a task that needs N steps finish."""
    task = Task(instruction="mock instruction")
    step = TaskStep(instruction="mock 1", task_id=task.id_)
    task_result = TaskResult(task_id=task.id_, content="mock result")
    mock_get_next_step.side_effect = [step, task_result]

    async def _run_step(_: TaskStep) -> TaskStepResult:
        handler.step_counter += 1
        return TaskStepResult(task_step_id=step.id_, content="done")

    mock_run_step.side_effect = _run_step
    agent = LLMAgent(llm=mock_llm)

    handler = agent.run(task, max_steps=1)
    result = await asyncio.wait_for(handler, timeout=1)

    assert result == task_result
    assert handler.step_counter == 1
    mock_run_step.assert_awaited_once()


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "run_step")
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_second_step_raises_with_max_steps_one(
    mock_get_next_step: AsyncMock,
    mock_run_step: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests a task asking for step N+1 raises without running it."""
    task = Task(instruction="mock instruction")
    first = TaskStep(instruction="mock 1", task_id=task.id_)
    second = TaskStep(instruction="mock 2", task_id=task.id_)
    mock_get_next_step.side_effect = [first, second]

    async def _run_step(_: TaskStep) -> TaskStepResult:
        handler.step_counter += 1
        return TaskStepResult(task_step_id=first.id_, content="done")

    mock_run_step.side_effect = _run_step
    agent = LLMAgent(llm=mock_llm)

    handler = agent.run(task, max_steps=1)
    with pytest.raises(MaxStepsReachedError, match="Max steps reached."):
        await asyncio.wait_for(handler, timeout=1)

    assert handler.step_counter == 1
    mock_run_step.assert_awaited_once_with(first)


def test_run_with_skill_no_prompt(mock_llm: BaseLLM) -> None:
    """Tests run_with_skill builds correct instruction without a prompt."""
    agent = LLMAgent(llm=mock_llm)

    with patch.object(agent, "run") as mock_run:
        agent.run_with_skill("summarize")

    task = mock_run.call_args.kwargs["task"]
    expected = EXPLICIT_SKILL_ACTIVATION_TEMPLATE.format(name="summarize")
    assert task.instruction == expected


def test_run_with_skill_with_prompt(mock_llm: BaseLLM) -> None:
    """Tests run_with_skill builds correct instruction with a prompt."""
    agent = LLMAgent(llm=mock_llm)

    with patch.object(agent, "run") as mock_run:
        agent.run_with_skill("summarize", prompt="Summarize this doc")

    task = mock_run.call_args.kwargs["task"]
    expected = EXPLICIT_SKILL_ACTIVATION_WITH_PROMPT_TEMPLATE.format(
        name="summarize",
        prompt="Summarize this doc",
    )
    assert task.instruction == expected


@pytest.mark.asyncio
async def test_run_supervised_with_skill_no_prompt(mock_llm: BaseLLM) -> None:
    """Tests run_supervised_with_skill builds instruction without prompt."""
    agent = LLMAgent(llm=mock_llm)

    with patch.object(
        agent,
        "run_supervised",
        new_callable=AsyncMock,
    ) as mock_sup:
        await agent.run_supervised_with_skill("summarize")

    task = mock_sup.call_args.kwargs["task"]
    expected = EXPLICIT_SKILL_ACTIVATION_TEMPLATE.format(name="summarize")
    assert task.instruction == expected


@pytest.mark.asyncio
async def test_run_supervised_with_skill_with_prompt(mock_llm: BaseLLM) -> None:
    """Tests run_supervised_with_skill builds instruction with prompt."""
    agent = LLMAgent(llm=mock_llm)

    with patch.object(
        agent,
        "run_supervised",
        new_callable=AsyncMock,
    ) as mock_sup:
        await agent.run_supervised_with_skill(
            "summarize",
            prompt="Summarize this doc",
        )

    task = mock_sup.call_args.kwargs["task"]
    expected = EXPLICIT_SKILL_ACTIVATION_WITH_PROMPT_TEMPLATE.format(
        name="summarize",
        prompt="Summarize this doc",
    )
    assert task.instruction == expected


@pytest.mark.asyncio
async def test_run_supervised_with_skill_returns_supervised_task_handler(
    mock_llm: BaseLLM,
) -> None:
    """Tests run_supervised_with_skill returns a SupervisedTaskHandler."""
    agent = LLMAgent(llm=mock_llm)

    handler = await agent.run_supervised_with_skill("summarize")

    assert isinstance(handler, LLMAgent.SupervisedTaskHandler)


# Memory record tests (Chapter 7)


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_records_episode_on_success(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests memory.record is called with the completed Episode on success."""
    task = Task(instruction="mock instruction")
    task_result = TaskResult(task_id=task.id_, content="mock result")
    mock_get_next_step.side_effect = [task_result]

    mock_memory = AsyncMock(spec=Memory)
    mock_memory.recall.return_value = ""
    agent = LLMAgent(llm=mock_llm, memories=[mock_memory])

    handler = agent.run(task)
    await handler

    mock_memory.record.assert_awaited_once()
    ep: Episode = mock_memory.record.call_args[0][0]
    assert isinstance(ep, Episode)
    assert ep.task == task
    assert ep.result == task_result


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_records_episode_on_failure(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests memory.record is called with a synthetic Episode on failure."""
    err = RuntimeError("boom")
    mock_get_next_step.side_effect = err

    mock_memory = AsyncMock(spec=Memory)
    mock_memory.recall.return_value = ""
    task = Task(instruction="mock instruction")
    agent = LLMAgent(llm=mock_llm, memories=[mock_memory])

    agent.run(task)
    await asyncio.sleep(0.1)

    mock_memory.record.assert_awaited_once()
    ep: Episode = mock_memory.record.call_args[0][0]
    assert isinstance(ep, Episode)
    assert ep.task == task
    assert ep.error is err


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_records_episode_for_each_memory(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests memory.record is called on every memory in agent.memories."""
    task = Task(instruction="mock instruction")
    task_result = TaskResult(task_id=task.id_, content="mock result")
    mock_get_next_step.side_effect = [task_result]

    mock_memory_a = AsyncMock(spec=Memory)
    mock_memory_a.recall.return_value = ""
    mock_memory_b = AsyncMock(spec=Memory)
    mock_memory_b.recall.return_value = ""
    agent = LLMAgent(llm=mock_llm, memories=[mock_memory_a, mock_memory_b])

    handler = agent.run(task)
    await handler

    mock_memory_a.record.assert_awaited_once()
    mock_memory_b.record.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_raises_when_memories_template_is_misconfigured(
    mock_llm: BaseLLM,
) -> None:
    """Tests a bad memories template fails the run instead of hanging."""
    mock_memory = AsyncMock(spec=Memory)
    mock_memory.recall.return_value = "recalled block"
    agent = LLMAgent(llm=mock_llm, memories=[mock_memory])
    agent.templates = {**agent.templates, "memories": "{episodes}"}

    handler = agent.run(Task(instruction="mock instruction"))
    with pytest.raises(KeyError, match="episodes"):
        await asyncio.wait_for(handler, timeout=1)


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_logs_and_continues_when_recall_fails(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tests a failing memory.recall is logged and the task completes."""
    task = Task(instruction="mock instruction")
    task_result = TaskResult(task_id=task.id_, content="mock result")
    mock_get_next_step.side_effect = [task_result]

    failing_memory = AsyncMock(spec=Memory)
    failing_memory.recall.side_effect = RuntimeError("recall down")
    working_memory = AsyncMock(spec=Memory)
    working_memory.recall.return_value = "recalled block"
    agent = LLMAgent(llm=mock_llm, memories=[failing_memory, working_memory])

    with caplog.at_level(logging.WARNING):
        handler = agent.run(task)
        result = await asyncio.wait_for(handler, timeout=1)

    assert "Memory recall failed" in caplog.text
    assert "RuntimeError: recall down" in caplog.text

    assert result == task_result
    assert "recalled block" in handler._recalled_memories
    working_memory.record.assert_awaited_once()


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_logs_and_returns_result_when_recording_success_fails(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tests a failing memory.record on success is logged; result returned."""
    task = Task(instruction="mock instruction")
    task_result = TaskResult(task_id=task.id_, content="mock result")
    mock_get_next_step.side_effect = [task_result]

    failing_memory = AsyncMock(spec=Memory)
    failing_memory.recall.return_value = ""
    failing_memory.record.side_effect = RuntimeError("memory down")
    working_memory = AsyncMock(spec=Memory)
    working_memory.recall.return_value = ""
    agent = LLMAgent(llm=mock_llm, memories=[failing_memory, working_memory])

    with caplog.at_level(logging.WARNING):
        handler = agent.run(task)
        result = await asyncio.wait_for(handler, timeout=1)

    assert "Memory record failed" in caplog.text
    assert "RuntimeError: memory down" in caplog.text

    assert result == task_result
    working_memory.record.assert_awaited_once()


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_logs_and_raises_task_error_when_recording_failure_fails(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tests a failing memory.record on failure is logged; task error raised."""
    mock_get_next_step.side_effect = RuntimeError("boom")

    mock_memory = AsyncMock(spec=Memory)
    mock_memory.recall.return_value = ""
    mock_memory.record.side_effect = RuntimeError("memory down")
    task = Task(instruction="mock instruction")
    agent = LLMAgent(llm=mock_llm, memories=[mock_memory])

    with caplog.at_level(logging.WARNING):
        handler = agent.run(task)
        with pytest.raises(RuntimeError, match="boom"):
            await asyncio.wait_for(handler, timeout=1)

    assert "Memory record failed" in caplog.text


@pytest.mark.asyncio
async def test_record_memory_raises_when_called_with_no_args(
    mock_llm: BaseLLM,
) -> None:
    """Tests record_memory raises RecordMemoryError with no result or error."""
    task = Task(instruction="mock instruction")
    agent = LLMAgent(llm=mock_llm)
    handler = agent.TaskHandler(llm_agent=agent, task=task)

    with pytest.raises(RecordMemoryError):
        await handler.record_memory()


class _UnprintableError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("__str__ is broken")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        None,
        RuntimeError("boom"),
        MaxStepsReachedError("Max steps reached."),
        KeyError("missing"),
        asyncio.InvalidStateError("already done"),
        _UnprintableError(),
    ],
)
async def test_record_memory_never_raises_for_run_loop_inputs(
    error: Exception | None,
    mock_llm: BaseLLM,
) -> None:
    """Tests record_memory() doesn't raise for anything the run loop passes.

    The run loop's ``except`` branch awaits ``record_memory(error=e)``
    before ``set_exception(e)`` with no ``try``/``finally``, which is only
    safe while this holds: Episode construction accepts any exception, and
    backend failures (even when there are several memories) are logged.
    """
    task = Task(instruction="mock instruction")
    failing_memory = AsyncMock(spec=Memory)
    failing_memory.record.side_effect = RuntimeError("store down")
    working_memory = AsyncMock(spec=Memory)
    agent = LLMAgent(llm=mock_llm, memories=[failing_memory, working_memory])
    handler = agent.TaskHandler(llm_agent=agent, task=task)

    if error is None:
        await handler.record_memory(
            result=TaskResult(task_id=task.id_, content="mock result"),
        )
    else:
        await handler.record_memory(error=error)

    working_memory.record.assert_awaited_once()


# ---------------------------------------------------------------------------
# Approval gate end-to-end loop tests (Chapter 8)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_approval_gate_fails_task_when_no_response(
    mock_get_next_step: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests EOF at the approval prompt fails the task; nothing is approved."""
    task = Task(instruction="mock instruction")
    task_result = TaskResult(task_id=task.id_, content="mock result")
    mock_get_next_step.side_effect = [task_result]

    mock_memory = AsyncMock(spec=Memory)
    mock_memory.recall.return_value = ""
    agent = LLMAgent(llm=mock_llm, memories=[mock_memory])

    with (
        patch("rich.console.Console.print"),
        patch("rich.prompt.Confirm.ask", side_effect=EOFError()),
    ):
        handler = agent.run(task, with_approval=True)
        with pytest.raises(ApprovalNotReceivedError):
            await handler

    assert isinstance(handler.exception(), ApprovalNotReceivedError)
    mock_get_next_step.assert_awaited_once()
    mock_memory.record.assert_awaited_once()
    recorded = mock_memory.record.call_args.args[0]
    assert recorded.result is None
    assert isinstance(recorded.error, ApprovalNotReceivedError)


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "request_approval")
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_approval_gate_approves_and_records_memory(
    mock_get_next_step: AsyncMock,
    mock_request_approval: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests approved result is recorded and set as the handler result."""
    task = Task(instruction="mock instruction")
    task_result = TaskResult(task_id=task.id_, content="mock result")
    mock_get_next_step.side_effect = [task_result]
    mock_request_approval.return_value = ApprovalResult(
        approved=True,
        feedback="",
    )

    mock_memory = AsyncMock(spec=Memory)
    mock_memory.recall.return_value = ""
    agent = LLMAgent(llm=mock_llm, memories=[mock_memory])

    handler = agent.run(task, with_approval=True)
    await handler

    mock_request_approval.assert_awaited_once_with(task_result)
    mock_memory.record.assert_awaited_once()
    assert str(handler.result()) == "mock result"


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "request_approval")
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_approval_gate_rejection_reenters_loop(
    mock_get_next_step: AsyncMock,
    mock_request_approval: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests rejection feedback re-enters the loop and is template-wrapped."""
    task = Task(instruction="mock instruction")
    first_result = TaskResult(task_id=task.id_, content="wrong answer")
    final_result = TaskResult(task_id=task.id_, content="correct answer")
    mock_get_next_step.side_effect = [first_result, final_result]
    mock_request_approval.side_effect = [
        ApprovalResult(approved=False, feedback="fix the math"),
        ApprovalResult(approved=True, feedback=""),
    ]

    mock_memory = AsyncMock(spec=Memory)
    mock_memory.recall.return_value = ""
    agent = LLMAgent(llm=mock_llm, memories=[mock_memory])

    handler = agent.run(task, with_approval=True)
    await handler

    # approval gate fires twice: reject then approve
    expected_approval_calls = 2
    assert mock_request_approval.await_count == expected_approval_calls
    # memory is recorded only once (on approval), never on rejection
    mock_memory.record.assert_awaited_once()
    ep: Episode = mock_memory.record.call_args[0][0]
    assert ep.result == final_result
    # the rejected result was never recorded
    assert str(handler.result()) == "correct answer"


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "request_approval")
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_approval_gate_rejection_feedback_is_template_wrapped(
    mock_get_next_step: AsyncMock,
    mock_request_approval: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests rejection feedback reaches get_next_step template-wrapped."""
    task = Task(instruction="mock instruction")
    first_result = TaskResult(task_id=task.id_, content="wrong answer")
    final_result = TaskResult(task_id=task.id_, content="correct answer")
    mock_get_next_step.side_effect = [first_result, final_result]
    mock_request_approval.side_effect = [
        ApprovalResult(approved=False, feedback="fix the math"),
        ApprovalResult(approved=True, feedback=""),
    ]

    agent = LLMAgent(llm=mock_llm)
    handler = agent.run(task, with_approval=True)
    await handler

    # second get_next_step call receives a RejectedTaskResult
    second_call_args = mock_get_next_step.await_args_list[1]
    step_result = second_call_args.args[0]
    assert isinstance(step_result, RejectedTaskResult)
    assert step_result.failed_result_content == "wrong answer"
    assert step_result.feedback == "fix the math"


@pytest.mark.asyncio
@patch.object(LLMAgent.TaskHandler, "request_approval")
@patch.object(LLMAgent.TaskHandler, "get_next_step")
async def test_run_approval_gate_rejection_does_not_increment_step_counter(
    mock_get_next_step: AsyncMock,
    mock_request_approval: AsyncMock,
    mock_llm: BaseLLM,
) -> None:
    """Tests a rejection does not count as a step toward max_steps."""
    task = Task(instruction="mock instruction")
    task_result = TaskResult(task_id=task.id_, content="answer")
    mock_get_next_step.side_effect = [task_result, task_result]
    mock_request_approval.side_effect = [
        ApprovalResult(approved=False, feedback="wrong"),
        ApprovalResult(approved=True, feedback=""),
    ]

    agent = LLMAgent(llm=mock_llm)
    handler = agent.run(task, with_approval=True)
    await handler

    # No run_step was ever called (get_next_step always returned TaskResult),
    # so the rejection must not have incremented step_counter.
    assert handler.step_counter == 0


# ---------------------------------------------------------------------------
# Subagents tests (Chapter 9)
# ---------------------------------------------------------------------------


def test_llm_agent_init_with_subagents(mock_llm: BaseLLM) -> None:
    """Tests LLMAgent builds subagents_registry from the provided list."""
    spec = SubAgentSpec(
        name="researcher",
        description="Looks things up.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    agent = LLMAgent(llm=mock_llm, subagents=[spec])

    assert "researcher" in agent.subagents_registry
    assert agent.subagents_registry["researcher"] is spec


def test_llm_agent_init_no_subagents_defaults_to_empty_dict(
    mock_llm: BaseLLM,
) -> None:
    """Tests LLMAgent.subagents_registry defaults to empty dict."""
    agent = LLMAgent(llm=mock_llm)

    assert agent.subagents_registry == {}


def test_llm_agent_init_raises_on_duplicate_subagent_names(
    mock_llm: BaseLLM,
) -> None:
    """Tests LLMAgent raises LLMAgentError on duplicate subagent names."""
    spec = SubAgentSpec(
        name="researcher",
        description="Looks things up.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    with pytest.raises(LLMAgentError, match="duplicate"):
        LLMAgent(llm=mock_llm, subagents=[spec, spec])


# ---------------------------------------------------------------------------
# A2A tests (Chapter 10)
# ---------------------------------------------------------------------------


def _a2a_spec(name: str) -> A2AAgentSpec:
    card = AgentCard(
        name=name,
        description="A peer agent.",
        supported_interfaces=[
            AgentInterface(url="http://peer:9999", protocol_binding="JSONRPC"),
        ],
    )
    return A2AAgentSpec(agent_card=card)


def test_llm_agent_init_with_a2a_agents(mock_llm: BaseLLM) -> None:
    """Tests LLMAgent builds a2a_agents_registry from the provided list."""
    spec = _a2a_spec("researcher")
    agent = LLMAgent(llm=mock_llm, a2a_agents=[spec])

    assert "researcher" in agent.a2a_agents_registry
    assert agent.a2a_agents_registry["researcher"] is spec


def test_llm_agent_init_no_a2a_agents_defaults_to_empty_dict(
    mock_llm: BaseLLM,
) -> None:
    """Tests LLMAgent.a2a_agents_registry defaults to empty dict."""
    agent = LLMAgent(llm=mock_llm)

    assert agent.a2a_agents_registry == {}


def test_llm_agent_init_raises_on_duplicate_a2a_agent_names(
    mock_llm: BaseLLM,
) -> None:
    """Tests LLMAgent raises LLMAgentError on duplicate a2a_agent names."""
    spec = _a2a_spec("researcher")
    with pytest.raises(LLMAgentError, match="duplicate"):
        LLMAgent(llm=mock_llm, a2a_agents=[spec, spec])
