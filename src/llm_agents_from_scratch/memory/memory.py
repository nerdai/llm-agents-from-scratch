"""Single concrete Memory class."""

import asyncio
import inspect
from typing import Awaitable, Callable, TypeAlias

from llm_agents_from_scratch.base.memory_store import BaseMemoryStore
from llm_agents_from_scratch.data_structures import Task
from llm_agents_from_scratch.data_structures.memory import Episode
from llm_agents_from_scratch.logger import get_logger

logger = get_logger(__name__)

MetadataFn: TypeAlias = Callable[[Episode], str | Awaitable[str]]


class Memory:
    """Episodic memory: owns a store and a metadata pipeline.

    At record time, ``metadata_fns`` are run concurrently and their results
    written into ``episode.metadata`` before the episode is persisted.

    At recall time, ``store.search`` is called with the task instruction and
    episodes are formatted for prompt injection.

    Attributes:
        store (BaseMemoryStore): The underlying store that handles
            persistence and retrieval.
        metadata_fns (dict[str, MetadataFn]): Mapping of metadata key
            to callable. Each callable receives the episode and returns
            a string written into ``episode.metadata[key]`` at record
            time. Callables may be sync or async.
    """

    def __init__(
        self,
        store: BaseMemoryStore,
        metadata_fns: dict[str, MetadataFn] | None = None,
    ) -> None:
        """Initialize a Memory instance.

        Args:
            store (BaseMemoryStore): The memory store to read from and
                write to.
            metadata_fns (dict[str, MetadataFn] | None): Optional
                mapping of metadata key to sync or async callable.
                Each callable receives the episode and its return value
                is stored under ``episode.metadata[key]``. All
                callables run concurrently at record time. Defaults to
                ``{}``.
        """
        self.store = store
        self.metadata_fns = metadata_fns or {}

    async def recall(self, task: Task) -> str:
        """Retrieve relevant past episodes for a task.

        Calls ``store.recall(task.instruction)`` and formats the result
        as a newline-separated XML string for injection into the system
        prompt.

        Args:
            task (Task): The incoming task used to search for relevant
                episodes.

        Returns:
            str: Formatted episode context, or an empty string if no
                episodes are available.
        """
        episodes = await self.store.recall(task.instruction)
        if not episodes:
            return ""
        return "\n".join(str(ep) for ep in episodes)

    async def record(self, episode: Episode) -> None:
        """Persist a completed episode.

        Works on a deep copy of ``episode`` so that ``metadata_fns``
        enrichment never mutates the caller's object. This is important
        when multiple ``Memory`` instances share the same episode: each
        writes into its own copy, preventing cross-memory metadata
        contamination.

        Runs all ``metadata_fns`` concurrently and writes their results
        into the copy's ``metadata``, then persists the copy via
        ``store.write()``.

        A metadata function that raises an ``Exception`` does not stop
        the episode from being written: its key is left out of
        ``metadata``, even if the episode already had a value for it,
        and the failure is logged as a warning. Results from the other
        functions are kept. Anything else, such as
        ``asyncio.CancelledError``, propagates straight away.

        Args:
            episode (Episode): The completed episode to enrich and
                store. The original object is not modified.
        """
        ep = episode.model_copy(deep=True)
        if self.metadata_fns:

            async def _call(fn: MetadataFn) -> str | Exception:
                try:
                    if inspect.iscoroutinefunction(fn):
                        return await fn(ep)  # type: ignore[no-any-return]
                    return fn(ep)  # type: ignore[return-value]
                except Exception as e:
                    return e

            values = await asyncio.gather(
                *[_call(fn) for fn in self.metadata_fns.values()],
            )
            for key, value in zip(
                self.metadata_fns.keys(),
                values,
                strict=True,
            ):
                if isinstance(value, Exception):
                    logger.warning(
                        f"Metadata function '{key}' failed; skipping "
                        f"metadata key: {type(value).__name__}: {value}",
                    )
                    ep.metadata.pop(key, None)
                    continue
                ep.metadata[key] = value

        await self.store.write(ep)

    async def summary(self) -> str:
        """Return a human-readable summary of this memory instance.

        Combines the backing store's summary with the names of the
        configured ``metadata_fns`` so the full configuration is visible
        at a glance.

        Returns:
            str: Multi-line summary of the store contents and memory
                configuration.
        """
        store_summary: str = await self.store.summary()  # type: ignore[no-any-return]
        lines = [store_summary]
        if self.metadata_fns:
            keys = ", ".join(self.metadata_fns.keys())
            lines.append(f"  metadata_fns: {keys}")
        else:
            lines.append("  metadata_fns: none")
        return "\n".join(lines)

    async def delete(self, id_: str) -> None:
        """Delete an episode from the store by its ID.

        Delegates to ``store.delete()``. Issues an
        ``EpisodeNotFoundWarning`` if no episode with ``id_`` exists.

        Args:
            id_ (str): The ``Episode.id_`` of the episode to delete.
        """
        await self.store.delete(id_)

    async def update(self, episode: Episode) -> None:
        """Replace an existing episode in the store.

        Delegates to ``store.update()``. Matches by ``episode.id_``.
        Issues an ``EpisodeNotFoundWarning`` if no matching episode exists.

        Args:
            episode (Episode): The updated episode. Matched by ``id_``.
        """
        await self.store.update(episode)
