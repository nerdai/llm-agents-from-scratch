"""Errors for Gemini integration."""

from llm_agents_from_scratch.errors.core import LLMAgentsFromScratchError


class GeminiIntegrationError(LLMAgentsFromScratchError):
    """Base error for all Gemini integration exceptions."""

    pass


class DataConversionError(GeminiIntegrationError):
    """Errors related to converting data structures."""

    pass


class StructuredOutputError(GeminiIntegrationError):
    """The model returned no parseable structured output."""

    pass


__all__ = [
    "DataConversionError",
    "GeminiIntegrationError",
    "StructuredOutputError",
]
