"""Utility functions for skills."""

from pathlib import Path

from ..data_structures.skill import SkillScope
from .constants import SKILL_SUBDIR

FENCE = "---"


def get_skills_path(scope: SkillScope) -> Path:
    """Return the skill directory to scan for a given scope.

    Paths are resolved at call time so that changes to the working directory
    between import and discovery are correctly reflected.

    Args:
        scope: The skill scope to resolve paths for.

    Returns:
        Path to scan for skills.
    """
    base = Path.cwd() if scope == SkillScope.PROJECT else Path.home()
    return base / SKILL_SUBDIR


def split_frontmatter(text: str) -> tuple[str, str]:
    """Split the text of a SKILL.md file into its frontmatter and body.

    The frontmatter sits between two fence lines, each exactly ``---``.
    The opening fence must be the first line of the file; the closing
    fence is the next such line. A ``---`` anywhere else, e.g. inside a
    YAML value or in the body, is left alone.

    A leading byte order mark and trailing whitespace on a fence line
    (including the carriage return of CRLF line endings) are tolerated.

    Args:
        text: The full text of a SKILL.md file.

    Returns:
        tuple[str, str]: The frontmatter YAML and the body, both without
            the fence lines. Neither is stripped.

    Raises:
        ValueError: If the first line is not a fence, or no closing fence
            follows it.

    Note:
        This helper deliberately raises a plain ValueError rather than
        InvalidFrontmatterError, and leaves the translation to its
        callers. This keeps the low-level-error -> domain-error pattern
        visible at each call site (as with OSError ->
        SkillValidationError in Skill.read_body()), which is the pattern
        the book teaches.
    """
    lines = text.removeprefix("\ufeff").splitlines(keepends=True)
    if not lines or lines[0].rstrip() != FENCE:
        raise ValueError(
            f"SKILL.md must start with a '{FENCE}' line that opens the "
            "frontmatter.",
        )

    for i, line in enumerate(lines[1:], start=1):
        if line.rstrip() == FENCE:
            return "".join(lines[1:i]), "".join(lines[i + 1 :])

    raise ValueError(
        f"SKILL.md frontmatter has no closing '{FENCE}' line.",
    )
