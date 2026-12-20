"""Unit tests for UseSkillTool."""

import xml.etree.ElementTree as ET
from pathlib import Path

from llm_agents_from_scratch.data_structures import ToolCall
from llm_agents_from_scratch.data_structures.skill import (
    SkillFrontmatter,
    SkillScope,
)
from llm_agents_from_scratch.skills.skill import Skill
from llm_agents_from_scratch.skills.tools import UseSkillTool


def make_skill(
    name: str = "my-skill",
    description: str = "Does things.",
    location: Path = Path("/fake/skill/SKILL.md"),
    scope: SkillScope = SkillScope.PROJECT,
) -> Skill:
    info = SkillFrontmatter(name=name, description=description)
    return Skill(
        frontmatter=info,
        location=location,
        scope=scope,
    )


def test_use_skill_tool_name() -> None:
    """Tests UseSkillTool.name returns 'use_skill'."""
    tool = UseSkillTool(skills_registry={})
    assert tool.name == "from_scratch__use_skill"


def test_use_skill_tool_description() -> None:
    """Tests UseSkillTool.description mentions activation."""
    tool = UseSkillTool(skills_registry={})
    assert "activate" in tool.description.lower()


def test_use_skill_tool_parameters_json_schema_enum() -> None:
    """Tests parameters_json_schema enum contains visible skill names."""
    skills = {
        "skill-a": make_skill(name="skill-a"),
        "skill-b": make_skill(name="skill-b"),
    }
    tool = UseSkillTool(skills_registry=skills)

    enum = tool.parameters_json_schema["properties"]["name"]["enum"]
    assert "skill-a" in enum
    assert "skill-b" in enum


def test_use_skill_tool_parameters_json_schema_excludes_explicit_only() -> None:
    """Tests parameters_json_schema enum excludes explicit_only_skills."""
    skills = {
        "visible": make_skill(name="visible"),
        "hidden": make_skill(name="hidden"),
    }
    tool = UseSkillTool(skills_registry=skills, explicit_only_skills={"hidden"})

    enum = tool.parameters_json_schema["properties"]["name"]["enum"]
    assert "visible" in enum
    assert "hidden" not in enum


def test_use_skill_tool_build_skill_content_without_resources(
    tmp_path: Path,
) -> None:
    """Tests _build_skill_content returns correct XML with no resource dirs."""
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text(
        "---\nname: my-skill\ndescription: Does things.\n---\n\n"
        "## Instructions\n\nDo the thing.\n",
    )
    skill = Skill(
        frontmatter=SkillFrontmatter(
            name="my-skill",
            description="Does things.",
        ),
        location=skill_md,
        scope=SkillScope.PROJECT,
    )
    tool = UseSkillTool(skills_registry={"my-skill": skill})

    content = tool._build_skill_content("my-skill")

    assert '<skill_content name="my-skill">' in content
    assert "## Instructions" in content
    assert f"Skill directory: {tmp_path.as_posix()}" in content
    assert "<skill_resources>" not in content
    assert content.endswith("</skill_content>")


def test_use_skill_tool_build_skill_content_with_resources(
    tmp_path: Path,
) -> None:
    """Tests _build_skill_content includes skill_resources when present."""
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text(
        "---\nname: my-skill\ndescription: Does things.\n---\n\n"
        "## Instructions\n\nDo the thing.\n",
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "run.py").write_text("print('hi')")
    skill = Skill(
        frontmatter=SkillFrontmatter(
            name="my-skill",
            description="Does things.",
        ),
        location=skill_md,
        scope=SkillScope.PROJECT,
    )
    tool = UseSkillTool(skills_registry={"my-skill": skill})

    content = tool._build_skill_content("my-skill")

    assert "<skill_resources>" in content
    assert "<file>scripts/run.py</file>" in content
    assert (
        "Relative paths in this skill are relative to the skill directory."
        in content
    )


def test_use_skill_tool_build_skill_content_is_unchanged_for_plain_text(
    tmp_path: Path,
) -> None:
    """Tests _build_skill_content output is the same for ordinary strings."""
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text(
        "---\nname: my-skill\ndescription: Does things.\n---\nDo the thing.\n",
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "run.py").write_text("print('hi')")
    skill = Skill(
        frontmatter=SkillFrontmatter(
            name="my-skill",
            description="Does things.",
        ),
        location=skill_md,
        scope=SkillScope.PROJECT,
    )
    tool = UseSkillTool(skills_registry={"my-skill": skill})

    assert tool._build_skill_content("my-skill") == (
        '<skill_content name="my-skill">\n'
        "Do the thing.\n"
        "\n"
        f"Skill directory: {tmp_path.as_posix()}\n"
        "Relative paths in this skill are relative to the skill directory.\n"
        "<skill_resources>\n"
        "  <file>scripts/run.py</file>\n"
        "</skill_resources></skill_content>"
    )


def test_use_skill_tool_build_skill_content_escapes_metadata(
    tmp_path: Path,
) -> None:
    """Tests the name attribute, skill dir and file paths are escaped."""
    name = 'my "quoted" <skill> & co'
    skill_dir = tmp_path / "a&b <dir>"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "scripts" / "run & <go>.py").write_text("print('hi')")
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        "---\nname: x\ndescription: Does things.\n---\nDo the thing.\n",
    )
    skill = Skill(
        frontmatter=SkillFrontmatter(name=name, description="Does things."),
        location=skill_md,
        scope=SkillScope.PROJECT,
    )
    tool = UseSkillTool(skills_registry={name: skill})

    block = ET.fromstring(tool._build_skill_content(name))  # noqa: S314

    assert block.tag == "skill_content"
    assert block.get("name") == name
    assert f"Skill directory: {skill_dir.as_posix()}\n" in (block.text or "")
    files = [el.text for el in block.iter("file")]
    assert files == ["scripts/run & <go>.py"]


def test_use_skill_tool_build_skill_content_does_not_escape_body(
    tmp_path: Path,
) -> None:
    """Tests the SKILL.md body is passed through as written."""
    body = "Use `a < b && c` and <placeholder> tags."
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text(
        f"---\nname: my-skill\ndescription: Does things.\n---\n{body}\n",
    )
    skill = Skill(
        frontmatter=SkillFrontmatter(
            name="my-skill",
            description="Does things.",
        ),
        location=skill_md,
        scope=SkillScope.PROJECT,
    )
    tool = UseSkillTool(skills_registry={"my-skill": skill})

    assert body in tool._build_skill_content("my-skill")


def test_use_skill_tool_call_returns_skill_content(tmp_path: Path) -> None:
    """Tests __call__ returns skill content on successful activation."""
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text(
        "---\nname: my-skill\ndescription: Does things.\n---\n\n"
        "## Instructions\n\nDo the thing.\n",
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "run.py").write_text("print('hi')")
    (tmp_path / "references").mkdir()
    (tmp_path / "references" / "guide.md").write_text("# Guide")
    skill = Skill(
        frontmatter=SkillFrontmatter(
            name="my-skill",
            description="Does things.",
        ),
        location=skill_md,
        scope=SkillScope.PROJECT,
    )
    tool = UseSkillTool(skills_registry={"my-skill": skill})
    tool_call = ToolCall(tool_name="use_skill", arguments={"name": "my-skill"})

    result = tool(tool_call=tool_call)

    assert result.error is False
    assert '<skill_content name="my-skill">' in result.content  # type: ignore
    assert "## Instructions" in result.content  # type: ignore
    assert "<skill_resources>" in result.content  # type: ignore
    assert "<file>scripts/run.py</file>" in result.content  # type: ignore
    assert "<file>references/guide.md</file>" in result.content  # type: ignore


def test_use_skill_tool_call_returns_error_on_invalid_name(
    tmp_path: Path,
) -> None:
    """Tests __call__ returns error ToolCallResult for unknown skill name."""
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text(
        "---\nname: my-skill\ndescription: Does things.\n---\n\nBody.\n",
    )
    skill = Skill(
        frontmatter=SkillFrontmatter(
            name="my-skill",
            description="Does things.",
        ),
        location=skill_md,
        scope=SkillScope.PROJECT,
    )
    tool = UseSkillTool(skills_registry={"my-skill": skill})
    tool_call = ToolCall(
        tool_name="use_skill",
        arguments={"name": "nonexistent"},
    )

    result = tool(tool_call=tool_call)

    assert result.error is True


def test_use_skill_tool_call_returns_error_when_skill_missing_from_registry(
    tmp_path: Path,
) -> None:
    """Tests __call__ guard when skill passes enum but is absent from registry.

    Simulates a case where _skills_registry and _visible diverge — the guard in
    __call__ catches this before _build_skill_content raises a KeyError.
    run_with_skill() piggybacks on this guard for unknown skill names.
    """
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text(
        "---\nname: my-skill\ndescription: Does things.\n---\n\nBody.\n",
    )
    skill = Skill(
        frontmatter=SkillFrontmatter(
            name="my-skill",
            description="Does things.",
        ),
        location=skill_md,
        scope=SkillScope.PROJECT,
    )
    tool = UseSkillTool(skills_registry={"my-skill": skill})
    # simulate divergence: name still in enum (_visible) but removed
    # from registry
    del tool._skills_registry["my-skill"]
    tool_call = ToolCall(
        tool_name="use_skill",
        arguments={"name": "my-skill"},
    )

    result = tool(tool_call=tool_call)

    assert result.error is True
    assert "not found" in result.content  # type: ignore


def test_use_skill_tool_call_returns_error_when_name_is_not_string() -> None:
    """Tests __call__ returns error when 'name' argument is not a string."""
    tool = UseSkillTool(skills_registry={})
    tool_call = ToolCall(
        tool_name="use_skill",
        arguments={"name": 42},
    )

    result = tool(tool_call=tool_call)

    assert result.error is True
    assert "'name' argument must be a string" in result.content  # type: ignore
