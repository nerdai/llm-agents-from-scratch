"""A2AAgentSpec — specification for a registered A2A peer agent."""

import httpx
from a2a.client import A2ACardResolver
from a2a.types import AgentCard
from a2a.utils.constants import TransportProtocol
from typing_extensions import Self

from llm_agents_from_scratch.errors import A2AAgentCardMissingInterfaceError
from llm_agents_from_scratch.utils import xml_escape

from .constants import (
    CATALOG_A2A_SKILLS_TEMPLATE,
    CATALOG_INDIVIDUAL_A2A_SKILL_TEMPLATE,
    CATALOG_SPEC_TEMPLATE,
)


class A2AAgentSpec:
    """Specification for a registered A2A peer agent.

    Each ``A2AAgentSpec`` entry registers a remote A2A-compliant peer. Its
    ``name`` and ``url`` are read-only properties derived from
    ``agent_card`` — there is no separate local alias, since the card is
    remote/peer-controlled data like the rest of the spec's inputs.
    ``name`` serves as the registry key on the coordinator and as the enum
    value ``UseA2AAgentTool`` presents to the LLM for dispatch. The spec
    holds a fully resolved card, not a lazy reference to one: pass a card
    you already have to the constructor, or fetch one with ``discover``.
    Treat the card as immutable once the spec is built: the coordinator
    registers the spec under its ``name`` once, so a card changed later
    would no longer match that registration.

    The spec is pure data: it never constructs or holds a live SDK
    ``Client``. Connecting to the peer is ``UseA2AAgentTool``'s job, done
    fresh on each dispatch from this spec's ``agent_card``, ``headers``
    and ``timeout``.

    A plain class, not a pydantic ``BaseModel``: ``agent_card`` is a
    non-pydantic SDK type, so ``BaseModel`` bought only
    ``arbitrary_types_allowed=True`` overhead here.

    ``url`` is the URL of the card's first JSON-RPC interface, which can
    differ from the base URL ``discover`` fetched the card from. A card
    may also declare gRPC or HTTP+JSON interfaces; they are skipped,
    because ``UseA2AAgentTool`` dispatches over JSON-RPC only. If a card
    declares several JSON-RPC interfaces, the SDK may select a different
    one at dispatch based on its protocol-version negotiation rules.
    Taking the first is a simplification; dispatch always uses the card,
    not ``url``.

    Attributes:
        name: Registry key for this A2A agent, read from
            ``agent_card.name``. Appears as an enum value in
            ``UseA2AAgentTool``'s dispatch schema. Read-only.
        url: URL of the first JSON-RPC interface ``agent_card`` declares.
            Read-only.
        agent_card: The peer's resolved ``AgentCard``.
        headers: Optional HTTP headers (e.g. auth) sent on requests to
            this peer, both for card resolution and for dispatch, mirroring
            ``MCPToolProvider.streamable_http_headers``. May carry
            credentials (e.g. ``Authorization``); stored as a plain
            ``str``, not masked. Production use should wrap values in
            pydantic's ``SecretStr`` so a stray repr/log/dump can't leak
            them — left as a callout rather than built in, to keep this
            an educational framework rather than a production-hardened
            one.
        timeout: Seconds ``UseA2AAgentTool`` allows a dispatch to this
            peer before timing out. Defaults to 60.0 rather than
            ``httpx``'s own default (5.0s, applied to connect/read/
            write/pool combined) — too low for a peer that makes one or
            more LLM calls per task. Explicitly setting this to
            ``None`` disables the timeout entirely (unbounded), since
            it is passed straight through to ``httpx.AsyncClient``.
    """

    def __init__(
        self,
        agent_card: AgentCard,
        headers: dict[str, str] | None = None,
        timeout: float | None = 60.0,
    ) -> None:
        """Initialize an A2AAgentSpec.

        Args:
            agent_card: The peer's resolved ``AgentCard``.
            headers: Optional HTTP headers sent on requests to this
                peer. Defaults to ``None``.
            timeout: Seconds ``UseA2AAgentTool`` allows a dispatch to
                this peer before timing out. ``None`` disables the
                timeout entirely. Defaults to ``60.0``.

        Raises:
            A2AAgentCardMissingInterfaceError: If ``agent_card`` declares
                no JSON-RPC interface.
        """
        if not any(
            interface.protocol_binding == TransportProtocol.JSONRPC
            for interface in agent_card.supported_interfaces
        ):
            raise A2AAgentCardMissingInterfaceError(
                f"AgentCard '{agent_card.name}' declares no JSON-RPC "
                "interface; cannot determine a dispatch URL.",
            )
        self.agent_card = agent_card
        self.headers = headers
        self.timeout = timeout

    @property
    def name(self) -> str:
        """Name of the A2A agent, from its card."""
        return self.agent_card.name

    @property
    def url(self) -> str:
        """URL of the first JSON-RPC interface the card declares."""
        url: str = next(
            interface.url
            for interface in self.agent_card.supported_interfaces
            if interface.protocol_binding == TransportProtocol.JSONRPC
        )
        return url

    def __repr__(self) -> str:
        """Readable repr listing every attribute."""
        return (
            f"{type(self).__name__}("
            f"name={self.name!r}, "
            f"url={self.url!r}, "
            f"headers={self.headers!r}, "
            f"agent_card={self.agent_card!r}, "
            f"timeout={self.timeout!r})"
        )

    @classmethod
    async def discover(
        cls,
        base_url: str,
        headers: dict[str, str] | None = None,
        agent_card_path: str | None = None,
        timeout: float | None = 60.0,
    ) -> Self:
        """Discovers a peer at ``base_url`` and builds a spec from its card.

        Fetches the peer's ``AgentCard`` over the wire via
        ``A2ACardResolver``. An unreachable peer raises the underlying
        ``httpx`` error to the caller.

        Two URLs are involved. ``base_url`` is where the agent card is
        discovered, at the well-known URI below it. The returned spec's
        ``url`` is the URL of the first JSON-RPC interface advertised by
        that card. They are often the same but may differ.

        Args:
            base_url: Base URL to resolve the peer's well-known
                ``AgentCard`` from.
            headers: Optional HTTP headers sent on requests to this peer.
            agent_card_path: Optional override for the well-known agent
                card path. ``None`` uses the SDK's own default.
            timeout: Timeout in seconds, applied both to this card
                resolution and, via the returned spec, to every future
                ``UseA2AAgentTool`` dispatch to this peer.

        Returns:
            A2AAgentSpec: The constructed spec.

        Raises:
            A2AAgentCardMissingInterfaceError: If the fetched card
                declares no JSON-RPC interface.
        """
        async with httpx.AsyncClient(
            headers=headers,
            timeout=timeout,
        ) as httpx_client:
            resolver_kwargs: dict[str, str] = {}
            if agent_card_path is not None:
                resolver_kwargs["agent_card_path"] = agent_card_path
            resolver = A2ACardResolver(
                httpx_client=httpx_client,
                base_url=base_url,
                **resolver_kwargs,
            )
            agent_card = await resolver.get_agent_card()

        return cls(
            agent_card=agent_card,
            headers=headers,
            timeout=timeout,
        )

    def catalog(self) -> str:
        """Return XML entry for this spec in the a2a agents catalog.

        Nests the peer's declared ``AgentSkill``s (its ``agent_card.skills``)
        as an ``<a2a_skills>`` block, one ``<a2a_skill>`` per skill holding
        its ``<name>`` and ``<description>``. The skill descriptions give
        the coordinator finer-grained routing signal than the top-level
        description alone. Omitted entirely when the peer declares no
        skills.
        """
        skills_block = ""
        if self.agent_card.skills:
            entries = "\n".join(
                CATALOG_INDIVIDUAL_A2A_SKILL_TEMPLATE.format(
                    name=xml_escape(skill.name),
                    description=xml_escape(skill.description),
                )
                for skill in self.agent_card.skills
            )
            skills_block = CATALOG_A2A_SKILLS_TEMPLATE.format(skills=entries)
        return CATALOG_SPEC_TEMPLATE.format(
            name=xml_escape(self.name),
            description=xml_escape(self.agent_card.description),
            skills=skills_block,
        )
