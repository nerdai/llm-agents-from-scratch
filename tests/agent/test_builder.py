"""Unit tests for LLMAgentBuilder."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from a2a.types import AgentCard, AgentInterface

from llm_agents_from_scratch import LLMAgentBuilder
from llm_agents_from_scratch.a2a import A2AAgentSpec
from llm_agents_from_scratch.agent import LLMAgent
from llm_agents_from_scratch.agent.templates import default_templates
from llm_agents_from_scratch.base.llm import BaseLLM
from llm_agents_from_scratch.data_structures import Task
from llm_agents_from_scratch.errors import LLMAgentBuilderError, LLMAgentError
from llm_agents_from_scratch.memory.memory import Memory
from llm_agents_from_scratch.subagents import SubAgentSpec, UseSubAgentTool
from llm_agents_from_scratch.tools.mcp.tool import MCPTool

CLOSE_TIMEOUT_SECONDS = 5


def test_init_copies_caller_lists() -> None:
    """Tests `with_*` methods never mutate the lists passed to init."""
    tools: list[Any] = [MagicMock()]
    mcp_providers: list[Any] = [MagicMock()]
    memories: list[Any] = [MagicMock(spec=Memory)]
    subagents: list[Any] = [MagicMock(spec=SubAgentSpec)]
    a2a_agents: list[Any] = [MagicMock(spec=A2AAgentSpec)]

    builder = (
        LLMAgentBuilder(
            tools=tools,
            mcp_providers=mcp_providers,
            memories=memories,
            subagents=subagents,
            a2a_agents=a2a_agents,
        )
        .with_tool(MagicMock())
        .with_mcp_provider(MagicMock())
        .with_memory(MagicMock(spec=Memory))
        .with_subagent(MagicMock(spec=SubAgentSpec))
        .with_a2a_agent(MagicMock(spec=A2AAgentSpec))
    )

    for caller_list, builder_list in [
        (tools, builder.tools),
        (mcp_providers, builder.mcp_providers),
        (memories, builder.memories),
        (subagents, builder.subagents),
        (a2a_agents, builder.a2a_agents),
    ]:
        assert len(caller_list) == 1
        assert builder_list[0] is caller_list[0]
        assert len(builder_list) == 1 + 1


def test_init() -> None:
    """Tests init of builder with different patterns."""
    mock_llm = MagicMock()
    mock_tool = MagicMock()
    mock_mcp_provider = MagicMock()
    mock_memory = MagicMock(spec=Memory)

    # direct params
    builder = LLMAgentBuilder(
        llm=mock_llm,
        tools=[mock_tool],
        mcp_providers=[mock_mcp_provider],
        memories=[mock_memory],
    )
    assert builder.llm == mock_llm
    assert builder.tools == [mock_tool]
    assert builder.mcp_providers == [mock_mcp_provider]
    assert builder.templates == default_templates
    assert builder.memories == [mock_memory]

    # fluent chaining
    builder = (
        LLMAgentBuilder()
        .with_tool(mock_tool)
        .with_llm(mock_llm)
        .with_templates(default_templates)
        .with_mcp_provider(mock_mcp_provider)
        .with_memory(mock_memory)
    )
    assert builder.llm == mock_llm
    assert builder.tools == [mock_tool]
    assert builder.mcp_providers == [mock_mcp_provider]
    assert builder.templates == default_templates
    assert builder.memories == [mock_memory]

    # mix
    builder = (
        LLMAgentBuilder(llm=mock_llm)
        .with_tools([mock_tool])
        .with_mcp_providers([mock_mcp_provider])
        .with_memories([mock_memory])
    )
    assert builder.llm == mock_llm
    assert builder.tools == [mock_tool]
    assert builder.mcp_providers == [mock_mcp_provider]
    assert builder.templates == default_templates
    assert builder.memories == [mock_memory]


@pytest.mark.asyncio
async def test_build() -> None:
    """Tests build for LLMAgent."""
    mock_llm = MagicMock()
    mock_tool = MagicMock()
    mock_mcp_provider = MagicMock()
    mock_get_tools = AsyncMock()
    test_mcp_tool = MCPTool(
        provider=mock_mcp_provider,
        name="mock_provider.mock_mcp_tool",
        desc="mock desc",
        params_json_schema={"param1": {"type": "number"}},
    )
    mock_get_tools.return_value = [test_mcp_tool]
    mock_mcp_provider.get_tools = mock_get_tools

    # direct params
    builder = LLMAgentBuilder(
        llm=mock_llm,
        tools=[mock_tool],
        mcp_providers=[mock_mcp_provider],
    )
    agent = await builder.build()

    assert set(agent.tools) == {test_mcp_tool, mock_tool}
    mock_get_tools.assert_awaited_once()
    assert agent.llm == builder.llm
    assert agent.templates == builder.templates
    assert agent.memories == []


def _hung_provider() -> tuple[MagicMock, dict[str, bool]]:
    """A provider whose get_tools() never returns, and what close() saw."""
    provider = MagicMock()
    state = {"discovery_cancelled": False, "cancelled_before_close": False}

    async def hung_get_tools() -> list[MCPTool]:
        try:
            await asyncio.Event().wait()  # never set
        except asyncio.CancelledError:
            state["discovery_cancelled"] = True
            raise
        return []

    async def close() -> None:
        # recorded here and asserted by the test: an assert in close()
        # itself would be swallowed by build()'s cleanup gather
        state["cancelled_before_close"] = state["discovery_cancelled"]

    provider.get_tools = AsyncMock(side_effect=hung_get_tools)
    provider.close = AsyncMock(side_effect=close)
    return provider, state


@pytest.mark.asyncio
async def test_build_closes_all_providers_when_discovery_fails() -> None:
    """One provider failing discovery closes every provider's session."""
    good_provider = MagicMock()
    good_provider.get_tools = AsyncMock(return_value=[])
    good_provider.close = AsyncMock()
    bad_provider = MagicMock()
    bad_provider.get_tools = AsyncMock(
        side_effect=ConnectionError("server unreachable"),
    )
    # closing a provider whose session failed can itself raise
    bad_provider.close = AsyncMock(side_effect=ConnectionError("no session"))
    hung_provider, hung_state = _hung_provider()

    builder = LLMAgentBuilder(
        llm=MagicMock(),
        mcp_providers=[good_provider, bad_provider, hung_provider],
    )

    # a hung provider must not keep build() from raising
    with pytest.raises(ConnectionError, match="server unreachable"):
        await asyncio.wait_for(builder.build(), timeout=1)

    good_provider.close.assert_awaited_once()
    bad_provider.close.assert_awaited_once()
    hung_provider.close.assert_awaited_once()
    # the discovery still running was stopped before its provider closed
    assert hung_state["cancelled_before_close"]


@pytest.mark.asyncio
async def test_build_closes_all_providers_when_cancelled() -> None:
    """Cancelling build() stops discovery and closes every provider."""
    good_provider = MagicMock()
    good_provider.get_tools = AsyncMock(return_value=[])
    good_provider.close = AsyncMock()
    hung_provider, hung_state = _hung_provider()
    builder = LLMAgentBuilder(
        llm=MagicMock(),
        mcp_providers=[good_provider, hung_provider],
    )

    build_task = asyncio.ensure_future(builder.build())
    await asyncio.sleep(0.01)  # let discovery start
    assert not build_task.done()
    build_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await build_task

    good_provider.close.assert_awaited_once()
    hung_provider.close.assert_awaited_once()
    assert hung_state["cancelled_before_close"]


@pytest.mark.asyncio
async def test_build_cleanup_gives_up_on_a_provider_that_wont_close() -> None:
    """A close() that hangs is abandoned after a timeout."""
    bad_provider = MagicMock()
    bad_provider.get_tools = AsyncMock(
        side_effect=ConnectionError("server unreachable"),
    )
    bad_provider.close = AsyncMock()
    stuck_provider = MagicMock()
    stuck_provider.get_tools = AsyncMock(return_value=[])

    async def stuck_close() -> None:
        await asyncio.Event().wait()  # never set

    stuck_provider.close = AsyncMock(side_effect=stuck_close)
    builder = LLMAgentBuilder(
        llm=MagicMock(),
        mcp_providers=[bad_provider, stuck_provider],
    )
    real_wait_for = asyncio.wait_for
    timeouts = []

    async def short_wait_for(aw: Any, timeout: float) -> Any:
        timeouts.append(timeout)
        return await real_wait_for(aw, timeout=0.01)

    with (
        patch.object(asyncio, "wait_for", new=short_wait_for),
        pytest.raises(ConnectionError, match="server unreachable"),
    ):
        await builder.build()

    assert timeouts == [CLOSE_TIMEOUT_SECONDS, CLOSE_TIMEOUT_SECONDS]
    bad_provider.close.assert_awaited_once()
    stuck_provider.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_build_does_not_close_providers_on_success() -> None:
    """The happy path leaves provider sessions open for the agent."""
    mock_llm = MagicMock()
    providers = [MagicMock(), MagicMock()]
    mcp_tools = []
    for i, provider in enumerate(providers):
        tool = MCPTool(
            provider=provider,
            name=f"mcp__p{i}__tool",
            desc="mock desc",
            params_json_schema={},
        )
        mcp_tools.append(tool)
        provider.get_tools = AsyncMock(return_value=[tool])
        provider.close = AsyncMock()

    agent = await LLMAgentBuilder(
        llm=mock_llm,
        mcp_providers=providers,
    ).build()

    assert agent.tools == mcp_tools
    for provider in providers:
        provider.get_tools.assert_awaited_once()
        provider.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_build_passes_memories_to_agent() -> None:
    """Tests build passes memories through to the constructed LLMAgent."""
    mock_llm = MagicMock()
    mock_memory_a = MagicMock(spec=Memory)
    mock_memory_b = MagicMock(spec=Memory)

    agent = await (
        LLMAgentBuilder(llm=mock_llm)
        .with_memory(mock_memory_a)
        .with_memory(mock_memory_b)
        .build()
    )

    assert agent.memories == [mock_memory_a, mock_memory_b]


@pytest.mark.asyncio
async def test_build_raises_error_with_no_llm_set() -> None:
    """Tests build for LLMAgent."""
    mock_tool = MagicMock()

    with pytest.raises(LLMAgentBuilderError, match="`llm` must be set"):
        await LLMAgentBuilder().with_tool(mock_tool).build()


# ---------------------------------------------------------------------------
# Subagents tests (Chapter 9)
# ---------------------------------------------------------------------------


def test_init_with_subagents(mock_llm: BaseLLM) -> None:
    """Tests builder init stores subagents list."""
    spec = SubAgentSpec(
        name="researcher",
        description="Looks things up.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    builder = LLMAgentBuilder(subagents=[spec])

    assert builder.subagents == [spec]


def test_with_subagent_fluent(mock_llm: BaseLLM) -> None:
    """Tests with_subagent() appends a spec and returns self."""
    spec = SubAgentSpec(
        name="coder",
        description="Writes code.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    builder = LLMAgentBuilder().with_subagent(spec)

    assert builder.subagents == [spec]


def test_with_subagents_fluent(mock_llm: BaseLLM) -> None:
    """Tests with_subagents() extends specs and returns self."""
    spec_a = SubAgentSpec(
        name="researcher",
        description="Looks things up.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    spec_b = SubAgentSpec(
        name="coder",
        description="Writes code.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    builder = LLMAgentBuilder().with_subagents([spec_a, spec_b])

    assert builder.subagents == [spec_a, spec_b]


@pytest.mark.asyncio
async def test_build_passes_subagents_to_agent(mock_llm: BaseLLM) -> None:
    """Tests build() wires subagents registry into LLMAgent."""
    spec = SubAgentSpec(
        name="researcher",
        description="Looks things up.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    agent = await LLMAgentBuilder(llm=mock_llm).with_subagent(spec).build()

    assert "researcher" in agent.subagents_registry
    assert agent.subagents_registry["researcher"] is spec


@pytest.mark.asyncio
async def test_build_use_subagent_tool_present(mock_llm: BaseLLM) -> None:
    """Tests build() with subagents makes UseSubAgentTool available in run."""
    spec = SubAgentSpec(
        name="coder",
        description="Writes code.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    agent = await LLMAgentBuilder(llm=mock_llm).with_subagent(spec).build()

    handler = LLMAgent.TaskHandler(
        llm_agent=agent,
        task=Task(instruction="test"),
    )
    assert isinstance(handler._use_subagent_tool, UseSubAgentTool)


@pytest.mark.asyncio
async def test_build_raises_on_duplicate_subagent_names(
    mock_llm: BaseLLM,
) -> None:
    """Tests build() raises LLMAgentBuilderError on duplicate subagent names."""
    spec_a = SubAgentSpec(
        name="researcher",
        description="First.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    spec_b = SubAgentSpec(
        name="researcher",
        description="Second.",
        builder=LLMAgentBuilder(llm=mock_llm),
    )
    with pytest.raises(LLMAgentError, match="duplicate"):
        await (
            LLMAgentBuilder(llm=mock_llm)
            .with_subagents([spec_a, spec_b])
            .build()
        )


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


def test_init_with_a2a_agents() -> None:
    """Tests builder init stores a2a_agents list."""
    spec = _a2a_spec("researcher")
    builder = LLMAgentBuilder(a2a_agents=[spec])

    assert builder.a2a_agents == [spec]


def test_with_a2a_agent_fluent() -> None:
    """Tests with_a2a_agent() appends a spec and returns self."""
    spec = _a2a_spec("coder")
    builder = LLMAgentBuilder().with_a2a_agent(spec)

    assert builder.a2a_agents == [spec]


def test_with_a2a_agents_fluent() -> None:
    """Tests with_a2a_agents() extends specs and returns self."""
    spec_a = _a2a_spec("researcher")
    spec_b = _a2a_spec("coder")
    builder = LLMAgentBuilder().with_a2a_agents([spec_a, spec_b])

    assert builder.a2a_agents == [spec_a, spec_b]


@pytest.mark.asyncio
async def test_build_passes_a2a_agents_to_agent(mock_llm: BaseLLM) -> None:
    """Tests build() wires a2a_agents registry into LLMAgent."""
    spec = _a2a_spec("researcher")
    agent = await LLMAgentBuilder(llm=mock_llm).with_a2a_agent(spec).build()

    assert "researcher" in agent.a2a_agents_registry
    assert agent.a2a_agents_registry["researcher"] is spec


@pytest.mark.asyncio
async def test_build_raises_on_duplicate_a2a_agent_names(
    mock_llm: BaseLLM,
) -> None:
    """Tests build() raises LLMAgentError on duplicate a2a_agent names."""
    spec_a = _a2a_spec("researcher")
    spec_b = _a2a_spec("researcher")
    with pytest.raises(LLMAgentError, match="duplicate"):
        await (
            LLMAgentBuilder(llm=mock_llm)
            .with_a2a_agents([spec_a, spec_b])
            .build()
        )
