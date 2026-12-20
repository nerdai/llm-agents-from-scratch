"""Tools for Skills activation."""

import json
from typing import Any

from ..base.tool import BaseTool
from ..data_structures import ToolCall, ToolCallResult
from ..utils import xml_escape, xml_escape_attr
from .constants import ACTIVATION_CONTENT_TEMPLATE, SKILL_RESOURCES_TEMPLATE
from .skill import Skill


class UseSkillTool(BaseTool):
    """A dedicated tool for activating a skill.

    Attributes:
        skills_registry (dict[str, Skill]): All discovered skills, keyed by
            name. Skills in ``explicit_only_skills`` are excluded from the
            enum but remain loadable if called directly via
            ``run_with_skill()``.
    """

    def __init__(
        self,
        skills_registry: dict[str, Skill],
        explicit_only_skills: set[str] | None = None,
    ) -> None:
        """Initialize a UseSkillTool.

        Args:
            skills_registry (dict[str, Skill]): All discovered skills, keyed
                by name.
            explicit_only_skills (set[str] | None): Skill names excluded from
                the model-visible catalog. They remain loadable via
                ``run_with_skill()``. Defaults to None.
        """
        self._skills_registry = skills_registry
        self._explicit_only_skills = explicit_only_skills or set()
        self._visible = [
            name
            for name in skills_registry
            if name not in self._explicit_only_skills
        ]

    @property
    def name(self) -> str:
        """Name of skill activation tool."""
        return "from_scratch__use_skill"

    @property
    def description(self) -> str:
        """Description of the skill activation tool."""
        return (
            "Load and activate a skill by name, returning its full"
            " instructions. Only call this tool with a skill name from"
            " the <available_skills> catalog."
        )

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for tool parameters.

        The ``name`` field is constrained to an enum of visible skill names
        (i.e. skills that have not set ``disable-model-invocation``).
        """
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": self._visible},
            },
            "required": ["name"],
        }

    def _build_skill_content(self, name: str) -> str:
        """Build the ``<skill_content>`` block for a skill.

        Args:
            name: The skill name to build content for.

        Returns:
            Formatted ``<skill_content>`` XML string.
        """
        skill = self._skills_registry[name]
        resources = skill.resources
        skill_resources = (
            SKILL_RESOURCES_TEMPLATE.format(
                files="\n".join(
                    f"  <file>{xml_escape(r.as_posix())}</file>"
                    for r in resources
                ),
            )
            if resources
            else ""
        )
        return ACTIVATION_CONTENT_TEMPLATE.format(
            name=xml_escape_attr(skill.frontmatter.name),
            # not escaped: the body is Markdown for the LLM to read as is
            body=skill.read_body(),
            skill_dir=xml_escape(skill.location.parent.as_posix()),
            skill_resources=skill_resources,
        )

    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Execute the skill activation tool.

        Args:
            tool_call (ToolCall): The ToolCall to execute.
            *args (Any): Additional positional arguments.
            **kwargs (Any): Additional keyword arguments.

        Returns:
            ToolCallResult: The activated skill's full content.
        """
        # Validate only that "name" is a present string, not the enum.
        # parameters_json_schema is narrower — it only enumerates visible
        # (non-explicit-only) skills as a hint to the model. Explicit-only
        # skills are absent from that enum but must still be activatable here.
        skill_name = tool_call.arguments.get("name")
        if not isinstance(skill_name, str):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(
                    {
                        "error_type": "ValueError",
                        "message": "'name' argument must be a string.",
                    },
                ),
                error=True,
            )
        if skill_name not in self._skills_registry:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(
                    {
                        "error_type": "ValueError",
                        "message": f"Skill '{skill_name}' not found.",
                    },
                ),
                error=True,
            )
        content = self._build_skill_content(skill_name)

        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=content,
            error=False,
        )
