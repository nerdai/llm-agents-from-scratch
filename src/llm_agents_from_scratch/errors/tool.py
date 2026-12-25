"""Warnings for tools."""

from .core import LLMAgentsFromScratchWarning


class UnsandboxedCodeExecutionWarning(LLMAgentsFromScratchWarning):
    """Emitted once per process when a tool first runs code unsandboxed."""

    pass
