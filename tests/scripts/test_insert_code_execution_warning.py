"""Tests for _scripts/insert_code_execution_warning.py."""

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPTS = Path(__file__).parents[2] / "_scripts"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    sys.path.insert(0, str(SCRIPTS))
    try:
        import insert_code_execution_warning  # noqa: PLC0415
    finally:
        sys.path.remove(str(SCRIPTS))
    return insert_code_execution_warning


def _markdown(source: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": [source]}


def _code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": 1,
        "metadata": {},
        "outputs": [
            {"name": "stdout", "output_type": "stream", "text": ["hi 💡\n"]},
        ],
        "source": [source],
    }


def _notebook(tmp_path: Path, cells: list[dict[str, Any]]) -> Path:
    path = tmp_path / "nb.ipynb"
    nb = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 4}
    path.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def _cells(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


@pytest.mark.parametrize(
    "code",
    [
        "tools = [PythonInterpreterTool()]",
        "agent = LLMAgent(llm=llm, tools=DEFAULT_TOOLS)",
        "agent = LLMAgent(llm=llm, tools=TOOLS_FOR_SKILL_RESOURCES)",
        "subagents = [general_subagent(llm)]",
    ],
)
def test_inserts_warning_after_title_cell(
    script: ModuleType,
    tmp_path: Path,
    code: str,
) -> None:
    code_cell = _code(code)
    path = _notebook(
        tmp_path,
        [_markdown("# Title"), _markdown("## Setup"), code_cell],
    )

    action = script.process(path)

    cells = _cells(path)
    assert action == "inserted"
    assert "".join(cells[0]["source"]) == "# Title"
    assert "".join(cells[1]["source"]) == script.WARNING
    assert cells[1]["cell_type"] == "markdown"
    # code cells and their outputs are untouched
    assert cells[3] == code_cell
    assert len(cells) == 4  # noqa: PLR2004


def test_second_run_is_a_no_op(script: ModuleType, tmp_path: Path) -> None:
    path = _notebook(tmp_path, [_markdown("# T"), _code("DEFAULT_TOOLS")])
    script.process(path)
    first = path.read_bytes()

    action = script.process(path)

    assert action == "unchanged"
    assert path.read_bytes() == first


def test_stale_text_is_updated_in_place(
    script: ModuleType,
    tmp_path: Path,
) -> None:
    stale = f"{script.START_MARKER}\nold wording\n{script.END_MARKER}"
    path = _notebook(
        tmp_path,
        [
            _markdown("# T"),
            _markdown("intro"),
            _markdown(stale),
            _code("DEFAULT_TOOLS"),
            _markdown(stale),
        ],
    )

    action = script.process(path)

    cells = _cells(path)
    assert action == "updated"
    # rewritten where it was, and the duplicate is dropped
    assert [c["cell_type"] for c in cells] == [
        "markdown",
        "markdown",
        "markdown",
        "code",
    ]
    assert "".join(cells[2]["source"]) == script.WARNING


@pytest.mark.parametrize("position", ["after first code cell", "at the end"])
def test_misplaced_warning_is_moved_before_any_code(
    script: ModuleType,
    tmp_path: Path,
    position: str,
) -> None:
    setup, agent = _code("llm = make_llm()"), _code("DEFAULT_TOOLS")
    warning = _markdown(script.WARNING)
    cells = [_markdown("# T"), _markdown("## Setup"), setup, agent]
    cells.insert(3 if position == "after first code cell" else 4, warning)  # noqa: PLR2004
    path = _notebook(tmp_path, cells)

    assert script.process(path, check=True) == "moved"
    action = script.process(path)

    after = _cells(path)
    assert action == "moved"
    assert ["".join(c["source"]) for c in after] == [
        "# T",
        script.WARNING,
        "## Setup",
        "llm = make_llm()",
        "DEFAULT_TOOLS",
    ]
    # code cells and their outputs are untouched
    assert after[3] == setup
    assert after[4] == agent
    assert script.process(path) == "unchanged"


def test_warning_among_leading_markdown_is_left_where_it_is(
    script: ModuleType,
    tmp_path: Path,
) -> None:
    path = _notebook(
        tmp_path,
        [
            _markdown("# T"),
            _markdown("intro"),
            _markdown(script.WARNING),
            _code("DEFAULT_TOOLS"),
        ],
    )
    before = path.read_bytes()

    assert script.process(path) == "unchanged"
    assert path.read_bytes() == before


def test_notebook_without_interpreter_is_skipped(
    script: ModuleType,
    tmp_path: Path,
) -> None:
    path = _notebook(
        tmp_path,
        [
            # a mention in prose or a longer identifier is not a use
            _markdown("# T\n\nUnlike `DEFAULT_TOOLS`, this one is safe."),
            _code("spec = explore_subagent(llm)\nMY_DEFAULT_TOOLS_COPY = []"),
        ],
    )
    before = path.read_bytes()

    assert script.process(path) == "skipped"
    assert path.read_bytes() == before


def test_warning_is_removed_when_interpreter_no_longer_used(
    script: ModuleType,
    tmp_path: Path,
) -> None:
    path = _notebook(
        tmp_path,
        [_markdown("# T"), _markdown(script.WARNING), _code("print(1)")],
    )

    action = script.process(path)

    assert action == "removed"
    assert [c["cell_type"] for c in _cells(path)] == ["markdown", "code"]


def test_check_mode_reports_without_writing(
    script: ModuleType,
    tmp_path: Path,
) -> None:
    path = _notebook(tmp_path, [_markdown("# T"), _code("DEFAULT_TOOLS")])
    before = path.read_bytes()

    assert script.process(path, check=True) == "inserted"
    assert path.read_bytes() == before


def test_warning_text_is_the_agreed_wording(script: ModuleType) -> None:
    rendered = " ".join(script.WARNING_BODY.replace("**", "").split())

    assert rendered.startswith(
        "⚠️ Warning: this notebook runs LLM-generated code on your machine. "
        "Some examples here use our default `PythonInterpreterTool`, which "
        "executes the code it’s passed directly on your machine",
    )
    assert rendered.endswith(
        "or you can run it on a rented virtual machine from AWS, Google "
        "Cloud, or your preferred cloud provider.",
    )


def test_repository_notebooks_are_up_to_date(script: ModuleType) -> None:
    repo = SCRIPTS.parent
    notebooks = [
        nb
        for pattern in (
            "chapter-notebooks/ch*/ch*.ipynb",
            "more-examples/*/*.ipynb",
            "capstones/*/*.ipynb",
        )
        for nb in sorted(repo.glob(pattern))
    ]

    stale = [
        str(nb.relative_to(repo))
        for nb in notebooks
        if script.process(nb, check=True) not in {"unchanged", "skipped"}
    ]

    assert notebooks
    assert stale == []
