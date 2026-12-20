"""Unit tests for top-level utils."""

import xml.etree.ElementTree as ET

import pytest

from llm_agents_from_scratch.utils import xml_escape, xml_escape_attr


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Handle PDF files.", "Handle PDF files."),
        ("a < b", "a &lt; b"),
        ("a > b", "a &gt; b"),
        ("R&D", "R&amp;D"),
        ("</description>", "&lt;/description&gt;"),
        ('say "hi"', 'say "hi"'),
    ],
)
def test_xml_escape(text: str, expected: str) -> None:
    """Tests xml_escape escapes the characters special in element text."""
    assert xml_escape(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("my-skill", "my-skill"),
        ('say "hi"', "say &quot;hi&quot;"),
        ('a<b & "c"', "a&lt;b &amp; &quot;c&quot;"),
    ],
)
def test_xml_escape_attr(text: str, expected: str) -> None:
    """Tests xml_escape_attr also escapes double quotes."""
    assert xml_escape_attr(text) == expected


def test_escaped_text_round_trips_through_an_xml_parser() -> None:
    """Tests a parser reads back the original text and attribute value."""
    text = 'a < b & "c" </x>'

    element = ET.fromstring(  # noqa: S314
        f'<x name="{xml_escape_attr(text)}">{xml_escape(text)}</x>',
    )

    assert element.text == text
    assert element.get("name") == text
