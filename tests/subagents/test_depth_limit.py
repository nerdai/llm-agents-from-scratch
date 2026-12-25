"""Tests for the subagent dispatch depth limit.

Every test runs the real ``LLMAgent.run()`` loop, the real
``TaskHandler`` and the real ``UseSubAgentTool``. Only the LLM is
scripted: it delegates whenever it is offered the dispatch tool, which
is the worst case for runaway nesting.
"""

import asyncio
from typing import Any, Sequence

import pytest

from llm_agents_from_scratch.agent import LLMAgent, LLMAgentBuilder
from llm_agents_from_scratch.base.llm import BaseLLM, StructuredOutputType
from llm_agents_from_scratch.base.tool import BaseTool
from llm_agents_from_scratch.data_structures import (
    ChatMessage,
    CompleteResult,
    Task,
    ToolCall,
    ToolCallResult,
)
from llm_agents_from_scratch.errors import LLMAgentError
from llm_agents_from_scratch.subagents import (
    SubAgentSpec,
    UseSubAgentTool,
    explore_subagent,
    general_subagent,
)
from llm_agents_from_scratch.subagents.tools import subagent_remaining_depth

TOOL_NAME = "from_scratch__use_subagent"
RUN_TIMEOUT = 10


class AlwaysDelegatesLLM(BaseLLM):
    """Delegates to the first listed subagent whenever it can.

    Attributes:
        dispatch_tool_offers: One entry per ``chat()`` call: whether the
            dispatch tool was offered. Index ``i`` is the agent at depth
            ``i`` of a linear chain.
        system_messages: The system message of each ``chat()`` call.
    """

    def __init__(self) -> None:
        self.dispatch_tool_offers: list[bool] = []
        self.system_messages: list[str] = []

    @property
    def dispatches(self) -> int:
        return sum(self.dispatch_tool_offers)

    async def complete(self, prompt: str) -> CompleteResult:
        return CompleteResult(response="", full_response=prompt)

    async def structured_output(
        self,
        prompt: str,
        mdl: type[StructuredOutputType],
        **kwargs: Any,
    ) -> StructuredOutputType:
        # one step per agent: the first step's result is final
        return mdl(kind="final_result", content="")  # type: ignore[call-arg]

    async def chat(
        self,
        input: str,
        chat_history: Sequence[ChatMessage],
        tools: Sequence[BaseTool] | None = None,
        **kwargs: Any,
    ) -> tuple[ChatMessage, ChatMessage]:
        self.system_messages.append(chat_history[0].content)
        dispatch_tool = next(
            (t for t in tools or [] if t.name == TOOL_NAME),
            None,
        )
        self.dispatch_tool_offers.append(dispatch_tool is not None)
        user_message = ChatMessage(role="user", content=input)
        if dispatch_tool is None:
            return user_message, ChatMessage(role="assistant", content="leaf")
        names = dispatch_tool.parameters_json_schema["properties"]["name"][
            "enum"
        ]
        return user_message, ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(
                    tool_name=TOOL_NAME,
                    arguments={"name": names[0], "task": "go deeper"},
                ),
            ],
        )

    async def continue_chat_with_tool_results(
        self,
        tool_call_results: Sequence[ToolCallResult],
        chat_history: Sequence[ChatMessage],
        **kwargs: Any,
    ) -> tuple[list[ChatMessage], ChatMessage]:
        return (
            [
                ChatMessage.from_tool_call_result(result)
                for result in tool_call_results
            ],
            ChatMessage(
                role="assistant",
                content=f"got: {tool_call_results[0].content}",
            ),
        )


def self_referencing_spec(
    llm: BaseLLM,
    max_subagent_depth: int | None = 1,
) -> SubAgentSpec:
    """A spec whose own builder registers the spec again: a cycle."""
    builder = LLMAgentBuilder(llm=llm, max_subagent_depth=max_subagent_depth)
    spec = SubAgentSpec(
        name="looper",
        description="Dispatches to itself.",
        builder=builder,
    )
    builder.with_subagent(spec)
    return spec


async def run_main_agent(agent: LLMAgent) -> str:
    async with asyncio.timeout(RUN_TIMEOUT):
        result = await agent.run(Task(instruction="start"), max_steps=3)
    return result.content


async def test_default_recipes_dispatch_exactly_as_before() -> None:
    llm = AlwaysDelegatesLLM()
    agent = LLMAgent(
        llm=llm,
        subagents=[general_subagent(llm), explore_subagent(llm)],
    )

    content = await run_main_agent(agent)

    # main agent is offered the tool, the recipe subagent is not
    assert llm.dispatch_tool_offers == [True, False]
    assert content == "got: leaf"
    assert "general" in llm.system_messages[0]
    assert "explore" in llm.system_messages[0]


async def test_default_limit_withholds_tool_from_nested_subagent() -> None:
    llm = AlwaysDelegatesLLM()
    inner = SubAgentSpec(
        name="inner",
        description="Innermost.",
        builder=LLMAgentBuilder(llm=llm),
    )
    outer = SubAgentSpec(
        name="outer",
        description="Has a subagent of its own.",
        builder=LLMAgentBuilder(llm=llm, subagents=[inner]),
    )
    agent = LLMAgent(llm=llm, subagents=[outer])

    content = await run_main_agent(agent)

    # `outer` ran, but could not dispatch to `inner`
    assert llm.dispatch_tool_offers == [True, False]
    assert content == "got: leaf"
    # the catalog is withheld along with the tool
    assert "<available_subagents>" in llm.system_messages[0]
    assert "<available_subagents>" not in llm.system_messages[1]


@pytest.mark.parametrize("limit", [0, 1, 2, 3, 5])
async def test_nested_dispatch_works_up_to_the_limit(limit: int) -> None:
    llm = AlwaysDelegatesLLM()
    agent = LLMAgent(
        llm=llm,
        subagents=[self_referencing_spec(llm)],
        max_subagent_depth=limit,
    )

    content = await run_main_agent(agent)

    # `limit` levels dispatch, then one leaf runs without the tool
    assert llm.dispatch_tool_offers == [True] * limit + [False]
    assert content == "got: " * limit + "leaf"


async def test_self_referencing_spec_terminates_by_default() -> None:
    llm = AlwaysDelegatesLLM()
    agent = LLMAgent(llm=llm, subagents=[self_referencing_spec(llm)])

    content = await run_main_agent(agent)

    assert llm.dispatches == 1
    assert content == "got: leaf"


async def test_mutually_referencing_specs_terminate() -> None:
    llm = AlwaysDelegatesLLM()
    builder_a = LLMAgentBuilder(llm=llm)
    builder_b = LLMAgentBuilder(llm=llm)
    spec_a = SubAgentSpec(name="a", description="Calls b.", builder=builder_a)
    spec_b = SubAgentSpec(name="b", description="Calls a.", builder=builder_b)
    builder_a.with_subagent(spec_b)
    builder_b.with_subagent(spec_a)
    max_depth = 4
    agent = LLMAgent(llm=llm, subagents=[spec_a], max_subagent_depth=max_depth)

    await run_main_agent(agent)

    assert llm.dispatch_tool_offers == [True] * max_depth + [False]


async def test_main_agent_limit_governs_over_a_subagent_builders_limit() -> (
    None
):
    llm = AlwaysDelegatesLLM()
    # the subagent's own builder asks for unlimited depth
    spec = self_referencing_spec(llm, max_subagent_depth=None)
    max_depth = 2
    agent = LLMAgent(llm=llm, subagents=[spec], max_subagent_depth=max_depth)

    await run_main_agent(agent)

    assert llm.dispatch_tool_offers == [True] * max_depth + [False]


async def test_unlimited_depth_keeps_offering_the_tool() -> None:
    llm = AlwaysDelegatesLLM()
    depth_seen: list[int | None] = []
    stop_after = 6

    class StopsEventually(AlwaysDelegatesLLM):
        async def chat(self, *args: Any, **kwargs: Any) -> Any:
            if len(llm.dispatch_tool_offers) >= stop_after:
                kwargs["tools"] = []
            depth_seen.append(subagent_remaining_depth.get(-1))
            return await llm.chat(*args, **kwargs)

    stopper = StopsEventually()
    agent = LLMAgent(
        llm=stopper,
        subagents=[self_referencing_spec(stopper, max_subagent_depth=None)],
        max_subagent_depth=None,
    )

    await run_main_agent(agent)

    assert llm.dispatch_tool_offers == [True] * stop_after + [False]
    # unset for the main agent, None (unlimited) inside every dispatch
    assert depth_seen == [-1] + [None] * stop_after


async def test_depth_does_not_leak_between_sibling_or_later_runs() -> None:
    llm = AlwaysDelegatesLLM()
    agent = LLMAgent(
        llm=llm,
        subagents=[self_referencing_spec(llm)],
        max_subagent_depth=2,
    )

    first, second = await asyncio.gather(
        run_main_agent(agent),
        run_main_agent(agent),
    )
    third = await run_main_agent(agent)

    assert first == second == third == "got: got: leaf"
    assert subagent_remaining_depth.get(None) is None
    with pytest.raises(LookupError):
        subagent_remaining_depth.get()


async def test_builder_passes_limit_through() -> None:
    llm = AlwaysDelegatesLLM()
    max_depth = 2

    default_agent = await LLMAgentBuilder(llm=llm).build()
    agent = await (
        LLMAgentBuilder(llm=llm)
        .with_subagent(self_referencing_spec(llm))
        .with_max_subagent_depth(max_depth)
        .build()
    )
    await run_main_agent(agent)

    assert default_agent.max_subagent_depth == 1
    assert agent.max_subagent_depth == max_depth
    assert llm.dispatch_tool_offers == [True] * max_depth + [False]


def test_negative_limit_is_rejected() -> None:
    with pytest.raises(LLMAgentError, match="max_subagent_depth"):
        LLMAgent(llm=AlwaysDelegatesLLM(), max_subagent_depth=-1)


async def test_tool_constructed_directly_is_unlimited() -> None:
    llm = AlwaysDelegatesLLM()
    spec = SubAgentSpec(
        name="solo",
        description="No subagents.",
        builder=LLMAgentBuilder(llm=llm),
    )
    tool = UseSubAgentTool(subagents_registry={spec.name: spec})

    result = await tool(
        ToolCall(tool_name=TOOL_NAME, arguments={"name": "solo", "task": "x"}),
    )

    assert not result.error
    assert result.content == "leaf"
