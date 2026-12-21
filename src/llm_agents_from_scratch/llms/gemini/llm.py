"""BONUS Material: Gemini LLM."""

from typing import TYPE_CHECKING, Any, Sequence, cast

from pydantic import ValidationError

from llm_agents_from_scratch.base.llm import LLM, StructuredOutputType
from llm_agents_from_scratch.base.tool import Tool
from llm_agents_from_scratch.data_structures import (
    ChatMessage,
    ChatRole,
    CompleteResult,
    ToolCallResult,
)
from llm_agents_from_scratch.utils import check_extra_was_installed

from .errors import StructuredOutputError
from .utils import (
    chat_message_to_gemini_steps,
    interaction_to_chat_message,
    tool_to_gemini_tool,
)

if TYPE_CHECKING:
    from google.genai.interactions import Interaction


class GeminiLLM(LLM):
    """Google Gemini LLM integration, built on the Interactions API.

    Requests are stateless by default (``store=False``). Each request
    includes the full conversation history as ``input`` steps, so the
    caller manages conversation state locally. A call can opt back in to
    server-side storage by passing its own ``store`` kwarg.

    Assistant turns come back as ``GeminiChatMessage``, which keeps the
    response's original steps; when a follow-up (tool results) replays
    that turn, the steps are sent verbatim -- ``thought`` steps included,
    with their signatures -- since a stateless request must resend them
    exactly as received.

    Structured output uses the API's JSON-schema response format
    (``response_format`` carrying ``mdl.model_json_schema()``); the reply
    is then validated into ``mdl``. The API does not enforce every JSON
    Schema keyword, so that validation is the real check. An interaction
    that did not complete (cut off at the token limit, say), or a reply
    that is empty or not valid for ``mdl``, surfaces as
    ``StructuredOutputError``.

    Current Gemini models think by default. ``thinking_level`` is a stored
    per-instance default (mirroring ``OpenAILLM.reasoning_effort``) that
    any call can override by passing its own ``generation_config`` kwarg.

    Attributes:
        model (str): The name of the Gemini model.
        thinking_level (str | None): Default thinking level sent on every
            request, or None to leave the model's own default in place.
        client (Client): The underlying SDK client.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        thinking_level: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Create a GeminiLLM instance.

        Args:
            model (str): The name of the Gemini model.
            api_key (str | None, optional): A Gemini api key. Defaults to
                None, falling back to the SDK's own resolution, which
                reads the GOOGLE_API_KEY env var, then GEMINI_API_KEY.
            thinking_level (str | None, optional): Default thinking level
                ("minimal", "low", "medium", "high", ...) applied to every
                request via ``generation_config``, unless a call sets its
                own ``thinking_level`` there. Defaults to None, which
                leaves the model's own default level in place.
            **kwargs (Any): Additional keyword arguments. Passed to the
                construction of a ~google.genai.Client
        """
        check_extra_was_installed(extra="gemini", packages="google.genai")
        from google import genai  # noqa: PLC0415

        # Avoid passing duplicate `api_key` if provided both explicitly and
        # in kwargs.
        kwargs.pop("api_key", None)
        self.model = model
        self.thinking_level = thinking_level
        self.client = genai.Client(api_key=api_key, **kwargs)

    def _with_request_defaults(
        self,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Applies `store=False` and `thinking_level` unless the call set them.

        Tools, the system instruction and the generation config are scoped
        to a single interaction, so they are resent on every request.
        """
        kwargs.setdefault("store", False)
        if self.thinking_level is not None:
            kwargs["generation_config"] = {
                "thinking_level": self.thinking_level,
                **(kwargs.get("generation_config") or {}),
            }
        return kwargs

    async def _create_interaction(self, **kwargs: Any) -> "Interaction":
        """Create an interaction with this instance's model and defaults."""
        interaction = await self.client.aio.interactions.create(
            model=self.model,
            **self._with_request_defaults(kwargs),
        )
        # only a `stream=True` request returns a stream instead
        return cast("Interaction", interaction)

    async def complete(self, prompt: str, **kwargs: Any) -> CompleteResult:
        """Implements complete LLM interaction mode."""
        interaction = await self._create_interaction(
            input=prompt,
            **kwargs,
        )
        return CompleteResult(
            response=interaction_to_chat_message(interaction).content,
            prompt=prompt,
        )

    async def structured_output(
        self,
        prompt: str,
        mdl: type[StructuredOutputType],
        **kwargs: Any,
    ) -> StructuredOutputType:
        """Implements structured output LLM interaction mode.

        Args:
            prompt (str): The prompt to elicit the structured output response.
            mdl (type[StructuredOutputType]): The ~pydantic.BaseModel to output.
            **kwargs (Any): Additional keyword arguments.

        Returns:
            StructuredOutputType: The structured output as the specified `mdl`
                type.

        Raises:
            StructuredOutputError: If the interaction did not complete, or
                the model returned nothing parseable into `mdl`.
        """
        interaction = await self._create_interaction(
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": mdl.model_json_schema(),
            },
            **kwargs,
        )
        # a cut-off reply can still be valid JSON for `mdl` (a truncated
        # list, say), so the status is checked before the text is trusted
        if interaction.status != "completed":
            raise StructuredOutputError(
                f"No {mdl.__name__} could be parsed from the response: "
                "the interaction did not complete "
                f"(status={interaction.status!r}).",
            )
        text = interaction_to_chat_message(interaction).content
        try:
            return mdl.model_validate_json(text)
        except ValidationError as e:
            raise StructuredOutputError(
                f"No {mdl.__name__} could be parsed from the response "
                f"(status={interaction.status!r}): {str(e)}",
            ) from e

    def _prepare_input_and_system_from_history(
        self,
        chat_history: Sequence[ChatMessage],
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Prepare Interactions API steps and the system prompt from history.

        System messages are lifted out into the API's `system_instruction`
        param. Every other message is flattened, in order, into the steps
        it stands for: an assistant turn may be several steps, and each
        tool result is its own `function_result` step, named after the
        tool call it answers.

        Returns:
            tuple[list[dict[str, Any]], str | None]: The steps and the
                system prompt (None when the history carries no system
                message).
        """
        steps: list[dict[str, Any]] = []
        system_parts: list[str] = []
        tool_names: dict[str, str] = {}

        for cm in chat_history:
            if cm.role == ChatRole.SYSTEM:
                system_parts.append(cm.content)
                continue
            for tool_call in cm.tool_calls or []:
                tool_names[tool_call.id_] = tool_call.tool_name
            steps.extend(chat_message_to_gemini_steps(cm, tool_names))

        system = "\n".join(system_parts) if system_parts else None
        return steps, system

    async def chat(
        self,
        input: str,
        chat_history: Sequence[ChatMessage] | None = None,
        tools: Sequence[Tool] | None = None,
        **kwargs: Any,
    ) -> tuple[ChatMessage, ChatMessage]:
        """Implements chat LLM interaction mode.

        Args:
            input (str): The user's current input.
            chat_history (list[ChatMessage] | None, optional): The chat
                history.
            tools (list[BaseTool] | None, optional): The tools available to the
                LLM.
            **kwargs (Any): Additional keyword arguments.

        Returns:
            tuple[ChatMessage, ChatMessage]: A tuple of ChatMessage with the
                first message corresponding to the ChatMessage created from the
                supplied input string, and the second ChatMessage is the
                response from the LLM.
        """
        steps, system = self._prepare_input_and_system_from_history(
            chat_history or [],
        )
        user_message = ChatMessage(role="user", content=input)
        steps.extend(chat_message_to_gemini_steps(user_message))

        if system is not None:
            kwargs["system_instruction"] = system
        if tools:
            kwargs["tools"] = [tool_to_gemini_tool(t) for t in tools]

        interaction = await self._create_interaction(
            input=steps,
            **kwargs,
        )
        return user_message, interaction_to_chat_message(interaction)

    async def continue_chat_with_tool_results(
        self,
        tool_call_results: Sequence[ToolCallResult],
        chat_history: Sequence[ChatMessage],
        tools: Sequence[Tool] | None = None,
        **kwargs: Any,
    ) -> tuple[list[ChatMessage], ChatMessage]:
        """Implements continue chat with tool results.

        Args:
            tool_call_results (Sequence[ToolCallResult]): The tool call results.
            chat_history (Sequence[ChatMessage]): The chat history.
            tools (Sequence[BaseTool]|None, optional): tools that the LLM
                can call.
            **kwargs (Any): Additional keyword arguments.

        Returns:
            tuple[list[ChatMessage], ChatMessage]: A tuple whose first element
                is a list of ChatMessage objects corresponding to the
                supplied ToolCallResult converted objects. The second element
                is the response ChatMessage from the LLM.
        """
        tool_messages = [
            ChatMessage.from_tool_call_result(tc) for tc in tool_call_results
        ]
        steps, system = self._prepare_input_and_system_from_history(
            [*chat_history, *tool_messages],
        )

        if system is not None:
            kwargs["system_instruction"] = system
        if tools:
            kwargs["tools"] = [tool_to_gemini_tool(t) for t in tools]

        interaction = await self._create_interaction(
            input=steps,
            **kwargs,
        )
        return tool_messages, interaction_to_chat_message(interaction)
