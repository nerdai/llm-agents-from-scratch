"""Unit tests for the logging module."""

import logging
import sys

import pytest

from llm_agents_from_scratch.logger import (
    ColoredFormatter,
    current_subagent_name,
    disable_console_logging,
    enable_console_logging,
    get_logger,
)


def make_record(msg: str = "a message") -> logging.LogRecord:
    return logging.LogRecord(
        name="llm_agents_fs.TaskHandler",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=(),
        exc_info=None,
    )


def test_colored_formatter_no_prefix_by_default() -> None:
    """Tests format() omits the subagent prefix when unset."""
    formatted = ColoredFormatter().format(make_record())

    assert not formatted.startswith("\x1b[36m")


def test_colored_formatter_includes_subagent_prefix() -> None:
    """Tests format() prepends the subagent name when the contextvar is set."""
    token = current_subagent_name.set("hailstone")
    try:
        formatted = ColoredFormatter().format(make_record())
    finally:
        current_subagent_name.reset(token)

    assert formatted.startswith("\x1b[36m[hailstone]")


def test_colored_formatter_prefix_reverts_after_reset() -> None:
    """Tests the prefix disappears once the contextvar is reset."""
    token = current_subagent_name.set("hailstone")
    current_subagent_name.reset(token)

    formatted = ColoredFormatter().format(make_record())

    assert "[hailstone]" not in formatted


def test_colored_formatter_includes_exception_traceback() -> None:
    """Tests format() appends the traceback of a logger.exception() record."""
    try:
        raise RuntimeError("the original error text")
    except RuntimeError:
        record = make_record("A2A task t1 failed.")
        record.exc_info = sys.exc_info()

    formatted = ColoredFormatter().format(record)

    first_line, _, traceback_text = formatted.partition("\n")
    assert first_line.endswith("A2A task t1 failed.")
    assert "Traceback (most recent call last)" in traceback_text
    assert "RuntimeError: the original error text" in traceback_text


def test_colored_formatter_no_traceback_without_exc_info() -> None:
    """Tests format() stays a single line when there is no exception."""
    assert "\n" not in ColoredFormatter().format(make_record())


def test_console_logging_prints_exception_details(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Tests logger.exception() shows its traceback on the console handler."""
    logging.disable(logging.NOTSET)  # lift conftest's suppress_logging
    enable_console_logging()
    try:
        try:
            raise RuntimeError("the original error text")
        except RuntimeError:
            get_logger("a2a.server.executor").exception("A2A task t1 failed.")
    finally:
        disable_console_logging()

    out = capsys.readouterr().out
    assert "A2A task t1 failed." in out
    assert "RuntimeError: the original error text" in out
