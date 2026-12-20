"""Unit tests for skills utils."""

import pytest

from llm_agents_from_scratch.errors import InvalidFrontmatterError
from llm_agents_from_scratch.skills.utils import split_frontmatter


def test_split_frontmatter_returns_frontmatter_and_body() -> None:
    """Tests split_frontmatter returns both parts without the fences."""
    frontmatter, body = split_frontmatter(
        "---\nname: my-skill\ndescription: A test skill.\n---\nBody.\n",
    )

    assert frontmatter == "name: my-skill\ndescription: A test skill.\n"
    assert body == "Body.\n"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no frontmatter here",
        "# Title\n---\nname: my-skill\n---\nBody.",
        "\n---\nname: my-skill\n---\nBody.",
        " ---\nname: my-skill\n---\nBody.",
        "----\nname: my-skill\n----\nBody.",
        "--- name: my-skill\n---\nBody.",
    ],
)
def test_split_frontmatter_raises_if_first_line_is_not_a_fence(
    text: str,
) -> None:
    """Tests split_frontmatter rejects text not opening with a fence line."""
    with pytest.raises(InvalidFrontmatterError, match="must start with"):
        split_frontmatter(text)


@pytest.mark.parametrize(
    "text",
    [
        "---\n",
        "---\nname: my-skill\ndescription: A test skill.\nBody.",
        "---\nname: my-skill\ndescription: a---b\nBody.",
        "---\nname: my-skill\n ---\nBody.",
    ],
)
def test_split_frontmatter_raises_if_no_closing_fence(text: str) -> None:
    """Tests split_frontmatter rejects text without a closing fence line."""
    with pytest.raises(InvalidFrontmatterError, match="no closing"):
        split_frontmatter(text)


def test_split_frontmatter_ignores_fence_inside_yaml_value() -> None:
    """Tests a '---' inside a YAML value does not close the frontmatter."""
    frontmatter, body = split_frontmatter(
        "---\nname: my-skill\ndescription: a---b\n---\nBody.",
    )

    assert frontmatter == "name: my-skill\ndescription: a---b\n"
    assert body == "Body."


def test_split_frontmatter_keeps_fence_lines_in_body() -> None:
    """Tests '---' lines in the body stay in the body."""
    _, body = split_frontmatter(
        "---\nname: my-skill\n---\nOne.\n\n---\n\nTwo --- three.\n",
    )

    assert body == "One.\n\n---\n\nTwo --- three.\n"


def test_split_frontmatter_handles_crlf_line_endings() -> None:
    """Tests split_frontmatter finds fences in a CRLF file."""
    frontmatter, body = split_frontmatter(
        "---\r\nname: my-skill\r\n---\r\nBody.\r\n",
    )

    assert frontmatter == "name: my-skill\r\n"
    assert body == "Body.\r\n"


def test_split_frontmatter_allows_bom_and_trailing_whitespace() -> None:
    """Tests a leading BOM and trailing fence whitespace are tolerated."""
    frontmatter, body = split_frontmatter(
        "\ufeff---  \nname: my-skill\n--- \t\nBody.",
    )

    assert frontmatter == "name: my-skill\n"
    assert body == "Body."
