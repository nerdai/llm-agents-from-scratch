"""Unit tests for Memory."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_agents_from_scratch.base.memory_store import BaseMemoryStore
from llm_agents_from_scratch.data_structures import Task, TaskResult
from llm_agents_from_scratch.data_structures.memory import Episode
from llm_agents_from_scratch.memory import Memory


def make_episode(
    instruction: str = "do something",
    content: str = "done",
) -> Episode:
    task = Task(instruction=instruction)
    return Episode(
        task=task,
        rollout="",
        result=TaskResult(task_id=task.id_, content=content),
    )


def make_store(episodes: list[Episode] | None = None) -> AsyncMock:
    store = AsyncMock(spec=BaseMemoryStore)
    store.max_results = 5
    store.recall.return_value = episodes or []
    return store


# --- construction ---


def test_init_stores_attributes() -> None:
    store = MagicMock(spec=BaseMemoryStore)
    metadata_fn = AsyncMock(return_value="value")

    memory = Memory(
        store=store,
        metadata_fns={"note": metadata_fn},
    )

    assert memory.store is store
    assert memory.metadata_fns == {"note": metadata_fn}


def test_init_default_metadata_fns() -> None:
    store = MagicMock(spec=BaseMemoryStore)

    memory = Memory(store=store)

    assert memory.metadata_fns == {}


# --- recall ---


@pytest.mark.asyncio
async def test_recall_formats_episodes() -> None:
    ep1 = make_episode("task one", "result one")
    ep2 = make_episode("task two", "result two")
    store = make_store([ep1, ep2])

    memory = Memory(store=store)
    task = Task(instruction="new task")

    result = await memory.recall(task)

    store.recall.assert_awaited_once_with(task.instruction)
    assert str(ep1) in result
    assert str(ep2) in result


@pytest.mark.asyncio
async def test_recall_returns_empty_string_when_no_episodes() -> None:
    store = make_store([])

    memory = Memory(store=store)

    result = await memory.recall(Task(instruction="anything"))

    assert result == ""


# --- record ---


@pytest.mark.asyncio
async def test_record_writes_episode() -> None:
    store = make_store()
    ep = make_episode("summarise doc")
    memory = Memory(store=store)

    await memory.record(ep)

    store.write.assert_awaited_once()


@pytest.mark.asyncio
async def test_record_runs_metadata_fns_concurrently() -> None:
    store = make_store()
    ep = make_episode()

    async def reflect(episode: Episode) -> str:
        return "a lesson"

    def tag(episode: Episode) -> str:
        return "important"

    memory = Memory(
        store=store,
        metadata_fns={"reflection": reflect, "tag": tag},
    )

    await memory.record(ep)

    written: Episode = store.write.call_args.args[0]
    assert written.metadata["reflection"] == "a lesson"
    assert written.metadata["tag"] == "important"
    store.write.assert_awaited_once()


@pytest.mark.asyncio
async def test_record_does_not_mutate_original_episode() -> None:
    store = make_store()
    ep = make_episode()

    memory = Memory(
        store=store,
        metadata_fns={"note": lambda _: "enriched"},
    )

    await memory.record(ep)

    assert ep.metadata == {}


@pytest.mark.asyncio
async def test_record_all_metadata_fns_called() -> None:
    store = make_store()
    ep = make_episode()
    fn_a = AsyncMock(return_value="val_a")
    fn_b = AsyncMock(return_value="val_b")

    memory = Memory(
        store=store,
        metadata_fns={"a": fn_a, "b": fn_b},
    )

    await memory.record(ep)

    fn_a.assert_awaited_once()
    fn_b.assert_awaited_once()


@pytest.mark.asyncio
async def test_record_skips_failing_metadata_fn_and_still_writes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = make_store()
    ep = make_episode()

    async def reflect(episode: Episode) -> str:
        raise TimeoutError("llm timed out")

    def tag(episode: Episode) -> str:
        return "important"

    async def lesson(episode: Episode) -> str:
        return "a lesson"

    memory = Memory(
        store=store,
        metadata_fns={"reflection": reflect, "tag": tag, "lesson": lesson},
    )

    with caplog.at_level(logging.WARNING):
        await memory.record(ep)

    store.write.assert_awaited_once()
    written: Episode = store.write.call_args.args[0]
    assert written.metadata == {"tag": "important", "lesson": "a lesson"}
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "'reflection'" in warnings[0].getMessage()
    assert "skipping metadata key" in warnings[0].getMessage()
    assert "TimeoutError: llm timed out" in warnings[0].getMessage()


@pytest.mark.asyncio
async def test_record_skips_failing_sync_metadata_fn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = make_store()
    ep = make_episode()

    def tag(episode: Episode) -> str:
        raise ValueError("bad tag")

    memory = Memory(store=store, metadata_fns={"tag": tag})

    with caplog.at_level(logging.WARNING):
        await memory.record(ep)

    written: Episode = store.write.call_args.args[0]
    assert written.metadata == {}
    assert "ValueError: bad tag" in caplog.text


@pytest.mark.asyncio
async def test_record_drops_existing_value_of_failing_metadata_key() -> None:
    store = make_store()
    ep = make_episode()
    ep.metadata = {"reflection": "old", "tag": "old tag", "other": "kept"}

    async def reflect(episode: Episode) -> str:
        raise TimeoutError("llm timed out")

    memory = Memory(
        store=store,
        metadata_fns={"reflection": reflect, "tag": lambda _: "keep"},
    )

    await memory.record(ep)

    written: Episode = store.write.call_args.args[0]
    assert written.metadata == {"tag": "keep", "other": "kept"}
    assert ep.metadata["reflection"] == "old"


@pytest.mark.asyncio
async def test_record_cancelled_error_does_not_wait_for_other_fns() -> None:
    store = make_store()
    ep = make_episode()
    release = asyncio.Event()

    async def cancelled(episode: Episode) -> str:
        raise asyncio.CancelledError

    async def slow(episode: Episode) -> str:
        await release.wait()
        return "late"

    memory = Memory(
        store=store,
        metadata_fns={"reflection": cancelled, "slow": slow},
    )

    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(memory.record(ep), timeout=1)
    finally:
        release.set()
        await asyncio.sleep(0)

    store.write.assert_not_awaited()


@pytest.mark.asyncio
async def test_record_propagates_cancelled_error_from_metadata_fn() -> None:
    store = make_store()
    ep = make_episode()

    async def cancelled(episode: Episode) -> str:
        raise asyncio.CancelledError

    memory = Memory(
        store=store,
        metadata_fns={"tag": lambda _: "important", "reflection": cancelled},
    )

    with pytest.raises(asyncio.CancelledError):
        await memory.record(ep)

    store.write.assert_not_awaited()


@pytest.mark.asyncio
async def test_record_raises_when_store_write_fails() -> None:
    store = make_store()
    store.write.side_effect = RuntimeError("store down")
    memory = Memory(store=store, metadata_fns={"tag": lambda _: "important"})

    with pytest.raises(RuntimeError, match="store down"):
        await memory.record(make_episode())


# --- summary ---


@pytest.mark.asyncio
async def test_summary_includes_store_summary_and_config() -> None:
    store = AsyncMock()
    store.summary = AsyncMock(return_value="store summary")
    memory = Memory(store=store)

    result = await memory.summary()

    store.summary.assert_called_once()
    assert "store summary" in result
    assert "metadata_fns: none" in result


@pytest.mark.asyncio
async def test_summary_lists_metadata_fn_keys() -> None:
    store = AsyncMock()
    store.summary = AsyncMock(return_value="store summary")
    memory = Memory(
        store=store,
        metadata_fns={"reflection": AsyncMock(), "tag": AsyncMock()},
    )

    result = await memory.summary()

    assert "reflection" in result
    assert "tag" in result


# --- delete / update ---


@pytest.mark.asyncio
async def test_delete_delegates_to_store() -> None:
    store = AsyncMock()
    memory = Memory(store=store)

    await memory.delete("some-id")

    store.delete.assert_awaited_once_with("some-id")


@pytest.mark.asyncio
async def test_update_delegates_to_store() -> None:
    store = AsyncMock()
    memory = Memory(store=store)
    ep = make_episode()

    await memory.update(ep)

    store.update.assert_awaited_once_with(ep)
