"""Unit tests for default tools."""

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from llm_agents_from_scratch.data_structures import ToolCall
from llm_agents_from_scratch.errors import UnsandboxedCodeExecutionWarning
from llm_agents_from_scratch.tools.default import (
    DEFAULT_TOOLS,
    HumanInputTool,
    PythonInterpreterTool,
    ReadFileTool,
    SharedConsoleHumanInputTool,
)
from llm_agents_from_scratch.tools.default.human_input import _prompt_human
from llm_agents_from_scratch.tools.default.interpreter import (
    DEFAULT_MAX_OUTPUT_CHARS,
    DEFAULT_TIMEOUT,
    PASSTHROUGH_ENV_VARS,
)

PATCH_TARGET = "llm_agents_from_scratch.tools.default.human_input._prompt_human"


def test_read_file_tool_name() -> None:
    """Tests ReadFileTool.name."""
    tool = ReadFileTool()
    assert tool.name == "from_scratch__read_file"


def test_read_file_tool_description() -> None:
    """Tests ReadFileTool.description mentions reading."""
    tool = ReadFileTool()
    assert "read" in tool.description.lower()


def test_read_file_tool_parameters_json_schema() -> None:
    """Tests ReadFileTool.parameters_json_schema has required path field."""
    tool = ReadFileTool()
    schema = tool.parameters_json_schema
    assert schema["type"] == "object"
    assert "path" in schema["properties"]
    assert schema["required"] == ["path"]


def test_read_file_tool_reads_file(tmp_path: Path) -> None:
    """Tests ReadFileTool returns file contents."""
    f = tmp_path / "hello.txt"
    f.write_text("hello world")
    tool = ReadFileTool()
    tool_call = ToolCall(
        tool_name="from_scratch__read_file",
        arguments={"path": str(f)},
    )

    result = tool(tool_call=tool_call)

    assert result.error is False
    assert result.content == "hello world"


def test_read_file_tool_error_on_missing_file(tmp_path: Path) -> None:
    """Tests ReadFileTool returns error for non-existent file."""
    tool = ReadFileTool()
    tool_call = ToolCall(
        tool_name="from_scratch__read_file",
        arguments={"path": str(tmp_path / "nonexistent.txt")},
    )

    result = tool(tool_call=tool_call)

    assert result.error is True
    assert "FileNotFoundError" in result.content


def test_read_file_tool_error_on_missing_path_argument() -> None:
    """Tests ReadFileTool returns error when path argument is absent."""
    tool = ReadFileTool()
    tool_call = ToolCall(
        tool_name="from_scratch__read_file",
        arguments={},
    )

    result = tool(tool_call=tool_call)

    assert result.error is True
    assert "Missing" in result.content


def test_read_file_tool_error_on_os_error(tmp_path: Path) -> None:
    """Tests ReadFileTool returns error on generic OSError."""
    f = tmp_path / "file.txt"
    f.write_text("data")

    tool = ReadFileTool()
    tool_call = ToolCall(
        tool_name="from_scratch__read_file",
        arguments={"path": str(f)},
    )

    with patch.object(
        Path,
        "read_text",
        side_effect=OSError("permission denied"),
    ):
        result = tool(tool_call=tool_call)

    assert result.error is True
    assert "OSError" in result.content


def test_default_tools_contains_read_file_tool() -> None:
    """Tests DEFAULT_TOOLS includes a ReadFileTool instance."""
    assert any(isinstance(t, ReadFileTool) for t in DEFAULT_TOOLS)


# --- PythonInterpreterTool ---


def test_python_interpreter_tool_name() -> None:
    """Tests PythonInterpreterTool.name."""
    tool = PythonInterpreterTool()
    assert tool.name == "from_scratch__python_interpreter"


def test_python_interpreter_tool_description() -> None:
    """Tests PythonInterpreterTool.description mentions executing."""
    tool = PythonInterpreterTool()
    assert "execut" in tool.description.lower()


def test_python_interpreter_tool_parameters_json_schema() -> None:
    """Tests PythonInterpreterTool schema has path, code, stdin, cwd."""
    tool = PythonInterpreterTool()
    schema = tool.parameters_json_schema
    assert schema["type"] == "object"
    assert "path" in schema["properties"]
    assert "code" in schema["properties"]
    assert "stdin" in schema["properties"]
    assert "cwd" in schema["properties"]
    assert "required" not in schema


def test_python_interpreter_tool_runs_script(tmp_path: Path) -> None:
    """Tests PythonInterpreterTool returns stdout of a script."""
    script = tmp_path / "hello.py"
    script.write_text('print("hello from script")')
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"path": str(script)},
    )

    result = tool(tool_call=tool_call)

    assert result.error is False
    assert "hello from script" in result.content


def test_python_interpreter_tool_error_on_missing_script(
    tmp_path: Path,
) -> None:
    """Tests PythonInterpreterTool returns error for non-existent script."""
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"path": str(tmp_path / "missing.py")},
    )

    result = tool(tool_call=tool_call)

    assert result.error is True
    assert "FileNotFoundError" in result.content


def test_python_interpreter_tool_error_on_missing_path_and_code() -> None:
    """Tests PythonInterpreterTool returns error when neither path nor code."""
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={},
    )

    result = tool(tool_call=tool_call)

    assert result.error is True
    assert "Missing" in result.content


def test_python_interpreter_tool_runs_inline_code() -> None:
    """Tests PythonInterpreterTool executes inline code via 'code' param."""
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"code": 'print("hello from inline")'},
    )

    result = tool(tool_call=tool_call)

    assert result.error is False
    assert "hello from inline" in result.content


def test_python_interpreter_tool_inline_code_imports_from_cwd(
    tmp_path: Path,
) -> None:
    """Tests inline code can import modules from cwd."""
    (tmp_path / "mymod.py").write_text("VALUE = 42\n")
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={
            "code": "import mymod; print(mymod.VALUE)",
            "cwd": str(tmp_path),
        },
    )

    result = tool(tool_call=tool_call)

    assert result.error is False
    assert "42" in result.content


def test_python_interpreter_tool_inline_code_error() -> None:
    """Tests inline code that raises returns a RuntimeError result."""
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"code": "raise ValueError('boom')"},
    )

    result = tool(tool_call=tool_call)

    assert result.error is True
    assert "RuntimeError" in result.content


def test_python_interpreter_tool_error_on_script_failure(
    tmp_path: Path,
) -> None:
    """Tests PythonInterpreterTool returns error when script raises."""
    script = tmp_path / "bad.py"
    script.write_text("raise ValueError('oops')")
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"path": str(script)},
    )

    result = tool(tool_call=tool_call)

    assert result.error is True
    assert "RuntimeError" in result.content


def test_python_interpreter_tool_passes_stdin(tmp_path: Path) -> None:
    """Tests PythonInterpreterTool pipes stdin text into the script."""
    script = tmp_path / "echo_stdin.py"
    script.write_text("import sys\nprint(sys.stdin.read().strip())")
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"path": str(script), "stdin": "hello stdin"},
    )

    result = tool(tool_call=tool_call)

    assert result.error is False
    assert "hello stdin" in result.content


def test_python_interpreter_tool_defaults() -> None:
    tool = PythonInterpreterTool()

    assert tool.timeout == DEFAULT_TIMEOUT
    assert tool.max_output_chars == DEFAULT_MAX_OUTPUT_CHARS


def test_python_interpreter_tool_timeout_returns_error(tmp_path: Path) -> None:
    tool = PythonInterpreterTool(timeout=0.5)
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={
            "code": "import time\ntime.sleep(60)",
            "cwd": str(tmp_path),
        },
    )

    started = time.monotonic()
    result = tool(tool_call=tool_call)
    elapsed = time.monotonic() - started

    assert result.error is True
    details = json.loads(result.content)
    assert details["error_type"] == "TimeoutError"
    assert "0.5 seconds" in details["message"]
    assert elapsed < 30  # noqa: PLR2004
    # the temp file holding the inline code is still cleaned up
    assert list(tmp_path.iterdir()) == []


def test_python_interpreter_tool_timeout_can_be_disabled() -> None:
    tool = PythonInterpreterTool(timeout=None)
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"code": "print('done')"},
    )

    result = tool(tool_call=tool_call)

    assert result.error is False
    assert result.content.strip() == "done"


def test_python_interpreter_tool_hides_api_keys_from_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secrets = {
        "OLLAMA_API_KEY": "dummy-ollama",
        "OPENAI_API_KEY": "dummy-openai",
        "ANTHROPIC_API_KEY": "dummy-anthropic",
        "GEMINI_API_KEY": "dummy-gemini",
        "SOME_OTHER_VARIABLE": "dummy-other",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={
            "code": "import json, os\nprint(json.dumps(dict(os.environ)))",
        },
    )

    result = tool(tool_call=tool_call)

    assert result.error is False
    script_env = json.loads(result.content)
    for name, value in secrets.items():
        assert name not in script_env
        assert value not in result.content
    assert script_env["PATH"] == os.environ["PATH"]
    assert script_env["PYTHONIOENCODING"] == "utf-8"
    assert set(script_env) - set(PASSTHROUGH_ENV_VARS) <= {
        "PYTHONIOENCODING",
        # set by the interpreter itself at startup, not inherited
        "LC_CTYPE",
        "__CF_USER_TEXT_ENCODING",
    }


def test_python_interpreter_tool_non_ascii_round_trip() -> None:
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={
            "code": "import sys\nprint('café 💡 ' + sys.stdin.read())",
            "stdin": "naïve",
        },
    )

    result = tool(tool_call=tool_call)

    assert result.error is False
    assert result.content.strip() == "café 💡 naïve"


def test_python_interpreter_tool_works_under_a_non_utf8_locale(
    tmp_path: Path,
) -> None:
    """The caller's locale must not decide how script output is decoded.

    Runs the tool from a parent interpreter in the ASCII ``C`` locale,
    where the scrubbed environment would otherwise leave parent and
    script disagreeing about the encoding.
    """
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import locale\n"
        "from llm_agents_from_scratch.data_structures import ToolCall\n"
        "from llm_agents_from_scratch.tools.default import (\n"
        "    PythonInterpreterTool,\n"
        ")\n"
        "tool = PythonInterpreterTool()\n"
        "result = tool(tool_call=ToolCall(\n"
        "    tool_name=tool.name,\n"
        "    arguments={\n"
        "        'code': 'import sys\\n'\n"
        "                'print(\"' + chr(233) + chr(128161) + '\"'\n"
        "                ' + sys.stdin.read())',\n"
        "        'cwd': r'" + str(tmp_path / "work") + "',\n"
        "        'stdin': chr(239),\n"
        "    },\n"
        "))\n"
        "print(locale.getpreferredencoding(False))\n"
        "print(result.error, ascii(result.content))\n",
        encoding="utf-8",
    )
    env = {
        name: os.environ[name]
        for name in ("PATH", "HOME", "SYSTEMROOT")
        if name in os.environ
    }
    env |= {"LC_ALL": "C", "PYTHONCOERCECLOCALE": "0"}
    (tmp_path / "work").mkdir()

    completed = subprocess.run(
        [sys.executable, "-X", "utf8=0", str(parent)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode == 0, completed.stderr
    parent_encoding, outcome = completed.stdout.splitlines()[-2:]
    if "utf" in parent_encoding.lower():  # pragma: no cover
        pytest.skip("could not get a non-UTF-8 parent on this platform")
    assert outcome == "False '\\xe9\\U0001f4a1\\xef\\n'"
    # the inline script's temp file is gone
    assert list((tmp_path / "work").iterdir()) == []


@pytest.mark.parametrize(
    "kwargs",
    [{"max_output_chars": -1}, {"timeout": 0}, {"timeout": -5}],
)
def test_python_interpreter_tool_rejects_invalid_limits(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="|".join(kwargs)):
        PythonInterpreterTool(**kwargs)


def test_python_interpreter_tool_zero_output_cap_returns_only_marker() -> None:
    tool = PythonInterpreterTool(max_output_chars=0)
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"code": "print('hello')"},
    )

    result = tool(tool_call=tool_call)

    assert result.content == "...[TRUNCATED]"


async def test_python_interpreter_tool_warns_exactly_once_per_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PythonInterpreterTool, "_warned", False)
    first, second = PythonInterpreterTool(), PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"code": "print('ok')"},
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # the way an agent runs a sync tool: in worker threads, at once
        results = await asyncio.gather(
            *[
                asyncio.to_thread(tool, tool_call=tool_call)
                for tool in (first, second, first, second)
            ],
        )
        results.append(first(tool_call=tool_call))

    assert all(r.content.strip() == "ok" for r in results)
    unsandboxed = [
        w for w in caught if w.category is UnsandboxedCodeExecutionWarning
    ]
    assert len(unsandboxed) == 1
    assert "without a sandbox" in str(unsandboxed[0].message)


def test_python_interpreter_tool_does_not_warn_before_running_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PythonInterpreterTool, "_warned", False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tool = PythonInterpreterTool()
        # rejected before anything runs
        result = tool(
            tool_call=ToolCall(
                tool_name="from_scratch__python_interpreter",
                arguments={},
            ),
        )

        missing = tool(
            tool_call=ToolCall(
                tool_name="from_scratch__python_interpreter",
                arguments={"path": "/no/such/script.py"},
            ),
        )

    assert result.error is True
    assert missing.error is True
    assert "FileNotFoundError" in missing.content
    # nothing ran, so the one warning is still to come
    assert caught == []
    assert PythonInterpreterTool._warned is False


def test_python_interpreter_tool_runs_nothing_when_warning_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(PythonInterpreterTool, "_warned", False)
    marker = tmp_path / "ran.txt"
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={
            "code": f"open(r'{marker}', 'w').close()",
            "cwd": str(tmp_path),
        },
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", UnsandboxedCodeExecutionWarning)
        # raises on every call, not only the first
        for _ in range(2):
            with pytest.raises(UnsandboxedCodeExecutionWarning):
                tool(tool_call=tool_call)

    assert PythonInterpreterTool._warned is False
    assert not marker.exists()
    # the inline script's temp file is cleaned up all the same
    assert list(tmp_path.iterdir()) == []


def test_python_interpreter_tool_truncates_stdout() -> None:
    max_chars = 100
    tool = PythonInterpreterTool(max_output_chars=max_chars)
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"code": "print('x' * 5000)"},
    )

    result = tool(tool_call=tool_call)

    assert result.error is False
    assert result.content == "x" * max_chars + "...[TRUNCATED]"


def test_python_interpreter_tool_truncates_stderr_on_failure() -> None:
    max_chars = 100
    tool = PythonInterpreterTool(max_output_chars=max_chars)
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={
            "code": "import sys\nsys.stderr.write('e' * 5000)\nsys.exit(1)",
        },
    )

    result = tool(tool_call=tool_call)

    assert result.error is True
    details = json.loads(result.content)
    assert details["error_type"] == "RuntimeError"
    assert details["message"] == "e" * max_chars + "...[TRUNCATED]"


def test_python_interpreter_tool_leaves_short_output_untouched() -> None:
    tool = PythonInterpreterTool()
    tool_call = ToolCall(
        tool_name="from_scratch__python_interpreter",
        arguments={"code": "print('x' * 5000)"},
    )

    result = tool(tool_call=tool_call)

    assert result.content == "x" * 5000 + "\n"


def test_default_tools_contains_python_interpreter_tool() -> None:
    """Tests DEFAULT_TOOLS includes a PythonInterpreterTool instance."""
    assert any(isinstance(t, PythonInterpreterTool) for t in DEFAULT_TOOLS)


# --- HumanInputTool ---


def test_human_input_tool_name() -> None:
    """Tests HumanInputTool.name."""
    tool = HumanInputTool()
    assert tool.name == "from_scratch__human_input"


def test_human_input_tool_description() -> None:
    """Tests HumanInputTool.description mentions human and input."""
    tool = HumanInputTool()
    assert "human" in tool.description.lower()


def test_human_input_tool_parameters_json_schema() -> None:
    """Tests HumanInputTool schema has required, non-empty prompt."""
    tool = HumanInputTool()
    schema = tool.parameters_json_schema
    assert schema["type"] == "object"
    assert "prompt" in schema["properties"]
    assert schema["properties"]["prompt"]["minLength"] == 1
    assert "choices" in schema["properties"]
    assert schema["required"] == ["prompt"]


def test_human_input_tool_returns_response() -> None:
    """Tests HumanInputTool returns the human's response as content."""
    tool = HumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "What is your name?"},
    )

    with patch("rich.prompt.Prompt.ask", return_value="Alice"):
        result = tool(tool_call=tool_call)

    assert result.error is False
    assert result.content == "Alice"


def test_human_input_tool_passes_prompt_to_input() -> None:
    """Tests HumanInputTool renders the prompt in a Panel and uses > inline."""
    tool = HumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "How old are you?"},
    )

    with (
        patch("rich.console.Console.print"),
        patch("rich.prompt.Prompt.ask", return_value="30") as mock_ask,
    ):
        tool(tool_call=tool_call)

    mock_ask.assert_called_once_with(
        ">",
        console=mock_ask.call_args.kwargs["console"],
    )


def test_human_input_tool_missing_prompt_returns_error() -> None:
    """Tests HumanInputTool returns error when prompt is absent."""
    tool = HumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={},
    )
    result = tool(tool_call=tool_call)
    expected_content = (
        '{"error_type": "ValidationError", "message": "\'prompt\' is a '
        'required property"}'
    )
    assert result.content == expected_content
    assert result.error is True


def test_human_input_tool_empty_prompt_returns_error() -> None:
    """Tests HumanInputTool returns error when prompt is an empty string."""
    tool = HumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": ""},
    )
    result = tool(tool_call=tool_call)
    expected_content = (
        '{"error_type": "ValidationError", "message": "\'\' should be '
        'non-empty"}'
    )
    assert result.content == expected_content
    assert result.error is True


def test_human_input_tool_choices_passed_to_prompt() -> None:
    """Tests HumanInputTool passes choices to Prompt.ask when provided."""
    tool = HumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "Pick one:", "choices": ["yes", "no"]},
    )

    with (
        patch("rich.console.Console.print"),
        patch("rich.prompt.Prompt.ask", return_value="yes") as mock_ask,
    ):
        result = tool(tool_call=tool_call)

    mock_ask.assert_called_once_with(
        ">",
        choices=["yes", "no"],
        console=mock_ask.call_args.kwargs["console"],
    )
    assert result.error is False
    assert result.content == "yes"


def test_human_input_tool_eof_error() -> None:
    """Tests HumanInputTool returns error result on EOFError."""
    tool = HumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "Enter value:"},
    )

    with patch("rich.prompt.Prompt.ask", side_effect=EOFError):
        result = tool(tool_call=tool_call)

    assert result.error is True
    assert result.content is not None
    assert "stdin" in result.content.lower()


def test_human_input_tool_direct_call_propagates_keyboard_interrupt() -> None:
    """Tests a direct call on the main thread lets Ctrl+C propagate.

    The tool no longer turns KeyboardInterrupt into an error result.
    """
    tool = HumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "Enter value:"},
    )

    with (
        patch("rich.console.Console.print"),
        patch("rich.prompt.Prompt.ask", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        tool(tool_call=tool_call)


@pytest.mark.asyncio
async def test_human_input_tool_cancelled_at_prompt() -> None:
    """Tests cancelling the run (Ctrl+C) during the prompt cancels the call.

    An LLMAgent runs this sync tool via asyncio.to_thread, so Ctrl+C
    reaches the event loop as a cancellation, never as a
    KeyboardInterrupt in the prompt's worker thread.
    """
    tool = HumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "Enter value:"},
    )
    prompt_started = threading.Event()
    release_prompt = threading.Event()

    def blocked_prompt(*args: Any, **kwargs: Any) -> str:
        prompt_started.set()
        release_prompt.wait(timeout=5)
        return "late reply"

    with (
        patch("rich.console.Console.print"),
        patch("rich.prompt.Prompt.ask", side_effect=blocked_prompt),
    ):
        call = asyncio.create_task(
            asyncio.to_thread(tool, tool_call=tool_call),
        )
        try:
            async with asyncio.timeout(5):
                while not prompt_started.is_set():
                    await asyncio.sleep(0.01)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        finally:
            release_prompt.set()

    assert call.cancelled()


# --- _prompt_human ---


def test_prompt_human_with_agent_name_sets_panel_title() -> None:
    """Tests _prompt_human includes the agent_name in the panel title."""
    with (
        patch("rich.console.Console.print") as mock_print,
        patch("rich.prompt.Prompt.ask", return_value="answer"),
    ):
        result = _prompt_human("Ask something?", None, "researcher")

    assert result == "answer"
    panel = mock_print.call_args[0][0]
    assert "researcher" in str(panel.title)


def test_prompt_human_without_agent_name_uses_default_title() -> None:
    """Tests _prompt_human uses 'Human Input' title when agent_name is None."""
    with (
        patch("rich.console.Console.print") as mock_print,
        patch("rich.prompt.Prompt.ask", return_value="answer"),
    ):
        result = _prompt_human("Ask something?", None)

    assert result == "answer"
    panel = mock_print.call_args[0][0]
    assert panel.title == "Human Input"


# --- SharedConsoleHumanInputTool ---


def test_shared_console_human_input_tool_name() -> None:
    """Tests SharedConsoleHumanInputTool.name matches HumanInputTool."""
    assert SharedConsoleHumanInputTool().name == "from_scratch__human_input"


def test_shared_console_human_input_tool_description() -> None:
    """Tests SharedConsoleHumanInputTool.description mentions human."""
    assert "human" in SharedConsoleHumanInputTool().description.lower()


def test_shared_console_human_input_tool_parameters_json_schema() -> None:
    """Tests SharedConsoleHumanInputTool schema matches HumanInputTool."""
    schema = SharedConsoleHumanInputTool().parameters_json_schema
    assert schema["type"] == "object"
    assert "prompt" in schema["properties"]
    assert schema["properties"]["prompt"]["minLength"] == 1
    assert "choices" in schema["properties"]
    assert schema["required"] == ["prompt"]


def test_shared_console_human_input_tool_agent_name_defaults_to_none() -> None:
    """Tests SharedConsoleHumanInputTool.agent_name defaults to None."""
    assert SharedConsoleHumanInputTool().agent_name is None


def test_shared_console_human_input_tool_agent_name_stored() -> None:
    """Tests SharedConsoleHumanInputTool stores the agent_name label."""
    tool = SharedConsoleHumanInputTool(agent_name="researcher")
    assert tool.agent_name == "researcher"


def _human_input_call() -> ToolCall:
    return ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "Enter value:"},
    )


class _PeakTrackingPrompt:
    """Stand-in for _prompt_human that records overlapping prompts."""

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self._guard = threading.Lock()

    def __call__(
        self,
        prompt: str,
        choices: list[str] | None,
        agent_name: str | None = None,
    ) -> str:
        with self._guard:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.05)  # hold the console, as a real operator would
        with self._guard:
            self.active -= 1
        return f"reply-{agent_name}"


class _WorkerTracker:
    """Counts worker threads entering and leaving _prompt_with_lock."""

    def __init__(self) -> None:
        self.entered = threading.Semaphore(0)
        self.exited = threading.Semaphore(0)

    async def wait_entered(self) -> None:
        assert await asyncio.to_thread(self.entered.acquire, timeout=5)

    async def wait_exited(self) -> None:
        assert await asyncio.to_thread(self.exited.acquire, timeout=5)


@contextlib.contextmanager
def _track_workers() -> Iterator[_WorkerTracker]:
    """Track the worker threads that run _prompt_with_lock.

    A cancelled call returns at once but its worker thread lives on,
    so tests wait for the thread to leave before asserting on what it
    did, and before the next test needs the console lock. Waiting for
    a thread to enter makes sure it has started: a call cancelled
    before its worker starts never runs at all.
    """
    tracker = _WorkerTracker()
    original = SharedConsoleHumanInputTool._prompt_with_lock

    def tracked(self: SharedConsoleHumanInputTool, *args: Any) -> str:
        tracker.entered.release()
        try:
            return original(self, *args)
        finally:
            tracker.exited.release()

    with patch.object(
        SharedConsoleHumanInputTool,
        "_prompt_with_lock",
        tracked,
    ):
        yield tracker


async def _wait_for(event: threading.Event) -> None:
    async with asyncio.timeout(5):
        while not event.is_set():
            await asyncio.sleep(0.01)


def test_shared_console_human_input_tool_lock_is_class_level() -> None:
    """Tests all instances share the same threading lock."""
    a = SharedConsoleHumanInputTool(agent_name="researcher")
    b = SharedConsoleHumanInputTool(agent_name="coder")

    assert a._console_lock is b._console_lock
    assert a._console_lock is SharedConsoleHumanInputTool._console_lock
    assert isinstance(a._console_lock, type(threading.Lock()))


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_lock_shared_by_subclass() -> (
    None
):
    """Tests a subclass takes turns with the base class.

    The subclass shadows _console_lock on purpose: the tool names the
    lock on SharedConsoleHumanInputTool, so the shadow is never used.
    """

    class ShadowingTool(SharedConsoleHumanInputTool):
        _console_lock = threading.Lock()

    fake_prompt = _PeakTrackingPrompt()
    with patch(PATCH_TARGET, side_effect=fake_prompt):
        results = await asyncio.gather(
            ShadowingTool(agent_name="sub")(tool_call=_human_input_call()),
            SharedConsoleHumanInputTool(agent_name="base")(
                tool_call=_human_input_call(),
            ),
        )

    assert fake_prompt.peak == 1
    assert {r.content for r in results} == {"reply-sub", "reply-base"}


def test_shared_console_human_input_tool_lock_across_event_loops() -> None:
    """Tests concurrent prompts work in a second asyncio.run().

    A class-level asyncio.Lock is bound to the loop in which a caller
    first has to wait for it, and raised "is bound to a different
    event loop" on the second run. A threading.Lock has no loop.
    """
    fake_prompt = _PeakTrackingPrompt()

    async def contend() -> set[Any]:
        results = await asyncio.gather(
            *(
                SharedConsoleHumanInputTool(agent_name=name)(
                    tool_call=_human_input_call(),
                )
                for name in ("first", "second")
            ),
        )
        return {r.content for r in results}

    with patch(PATCH_TARGET, side_effect=fake_prompt):
        first_run = asyncio.run(contend())
        second_run = asyncio.run(contend())

    assert first_run == second_run == {"reply-first", "reply-second"}
    assert fake_prompt.peak == 1


def test_shared_console_human_input_tool_serializes_across_live_loops() -> None:
    """Tests two event loops running at the same time take turns."""
    fake_prompt = _PeakTrackingPrompt()
    start = threading.Barrier(2)
    replies: list[Any] = []

    def run_loop(name: str) -> None:
        async def prompt_once() -> Any:
            tool = SharedConsoleHumanInputTool(agent_name=name)
            result = await tool(tool_call=_human_input_call())
            return result.content

        start.wait(timeout=5)
        replies.append(asyncio.run(prompt_once()))

    with patch(PATCH_TARGET, side_effect=fake_prompt):
        threads = [
            threading.Thread(target=run_loop, args=(name,))
            for name in ("loop-a", "loop-b")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

    assert set(replies) == {"reply-loop-a", "reply-loop-b"}
    assert fake_prompt.peak == 1


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_returns_response() -> None:
    """Tests SharedConsoleHumanInputTool returns the human's response."""
    tool = SharedConsoleHumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "What is your name?"},
    )
    with patch(
        "llm_agents_from_scratch.tools.default.human_input._prompt_human",
        return_value="Alice",
    ):
        result = await tool(tool_call=tool_call)

    assert result.error is False
    assert result.content == "Alice"


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_passes_agent_name() -> None:
    """Tests SharedConsoleHumanInputTool passes agent_name to _prompt_human."""
    tool = SharedConsoleHumanInputTool(agent_name="researcher")
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "Help?"},
    )
    with patch(
        "llm_agents_from_scratch.tools.default.human_input._prompt_human",
        return_value="yes",
    ) as mock_prompt:
        await tool(tool_call=tool_call)

    mock_prompt.assert_called_once_with("Help?", None, "researcher")


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_missing_prompt_error() -> None:
    """Tests SharedConsoleHumanInputTool returns error when prompt is absent."""
    tool = SharedConsoleHumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={},
    )
    result = await tool(tool_call=tool_call)
    expected_content = (
        '{"error_type": "ValidationError", "message": "\'prompt\' is a '
        'required property"}'
    )
    assert result.content == expected_content
    assert result.error is True


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_empty_prompt_returns_error() -> (
    None
):
    """Tests SharedConsoleHumanInputTool returns error for empty prompt."""
    tool = SharedConsoleHumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": ""},
    )
    result = await tool(tool_call=tool_call)
    expected_content = (
        '{"error_type": "ValidationError", "message": "\'\' should be '
        'non-empty"}'
    )
    assert result.content == expected_content
    assert result.error is True


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_choices_passed() -> None:
    """Tests SharedConsoleHumanInputTool passes choices to _prompt_human."""
    tool = SharedConsoleHumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "Pick one:", "choices": ["yes", "no"]},
    )
    with patch(
        "llm_agents_from_scratch.tools.default.human_input._prompt_human",
        return_value="yes",
    ) as mock_prompt:
        result = await tool(tool_call=tool_call)

    mock_prompt.assert_called_once_with("Pick one:", ["yes", "no"], None)
    assert result.error is False
    assert result.content == "yes"


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_eof_error() -> None:
    """Tests SharedConsoleHumanInputTool returns error on EOFError."""
    tool = SharedConsoleHumanInputTool()
    tool_call = ToolCall(
        tool_name="from_scratch__human_input",
        arguments={"prompt": "Enter value:"},
    )
    with patch(
        "llm_agents_from_scratch.tools.default.human_input._prompt_human",
        side_effect=EOFError,
    ):
        result = await tool(tool_call=tool_call)

    assert result.error is True
    assert "stdin" in result.content.lower()


class _BlockingFirstPrompt:
    """Stand-in for _prompt_human whose "first" prompt stays open."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.prompted: list[str | None] = []

    def __call__(
        self,
        prompt: str,
        choices: list[str] | None,
        agent_name: str | None = None,
    ) -> str:
        self.prompted.append(agent_name)
        if agent_name == "first":
            self.started.set()
            self.release.wait(timeout=5)
        return f"reply-{agent_name}"


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_cancelled_at_prompt() -> None:
    """Tests cancelling the run (Ctrl+C) during the prompt cancels the call.

    Ctrl+C reaches the event loop as a cancellation, never as a
    KeyboardInterrupt in the prompt's worker thread, so the call raises
    CancelledError. The console is free once the prompt returns.
    """
    tool = SharedConsoleHumanInputTool(agent_name="first")
    fake_prompt = _BlockingFirstPrompt()

    with (
        patch(PATCH_TARGET, side_effect=fake_prompt),
        _track_workers() as workers,
    ):
        call = asyncio.create_task(tool(tool_call=_human_input_call()))
        try:
            await _wait_for(fake_prompt.started)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        finally:
            fake_prompt.release.set()
        await workers.wait_exited()

    assert call.cancelled()
    assert not SharedConsoleHumanInputTool._console_lock.locked()


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_cancelled_while_queued() -> None:
    """Tests a call cancelled while waiting its turn never prompts."""
    first = SharedConsoleHumanInputTool(agent_name="first")
    second = SharedConsoleHumanInputTool(agent_name="second")
    fake_prompt = _BlockingFirstPrompt()

    with (
        patch(PATCH_TARGET, side_effect=fake_prompt),
        _track_workers() as workers,
    ):
        first_call = asyncio.create_task(first(tool_call=_human_input_call()))
        try:
            await _wait_for(fake_prompt.started)
            queued = asyncio.create_task(second(tool_call=_human_input_call()))
            for _ in range(2):  # both workers started; one holds the lock
                await workers.wait_entered()
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
        finally:
            fake_prompt.release.set()
        first_result = await first_call
        for _ in range(2):  # both workers, including the cancelled one
            await workers.wait_exited()

    assert first_result.content == "reply-first"
    assert fake_prompt.prompted == ["first"]
    assert not SharedConsoleHumanInputTool._console_lock.locked()


@pytest.mark.asyncio
async def test_shared_console_cancelled_prompt_keeps_console() -> None:
    """Tests a cancelled prompt that is still open keeps the next one out.

    A worker thread cannot be cancelled, so the first prompt stays on
    screen after its call is cancelled. The lock is held in that
    thread, so the second prompt must not start until the first one
    returns. An asyncio.Lock around the await was released at
    cancellation and let the two prompts share stdin.
    """
    first = SharedConsoleHumanInputTool(agent_name="first")
    second = SharedConsoleHumanInputTool(agent_name="second")
    fake_prompt = _BlockingFirstPrompt()

    with patch(PATCH_TARGET, side_effect=fake_prompt):
        first_call = asyncio.create_task(first(tool_call=_human_input_call()))
        try:
            await _wait_for(fake_prompt.started)
            first_call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first_call

            next_call = asyncio.create_task(
                second(tool_call=_human_input_call()),
            )
            await asyncio.sleep(0.1)  # time enough to barge in, if it could
            prompted_while_open = list(fake_prompt.prompted)
            console_held = SharedConsoleHumanInputTool._console_lock.locked()
            next_done_early = next_call.done()
        finally:
            fake_prompt.release.set()
        async with asyncio.timeout(5):
            next_result = await next_call

    assert prompted_while_open == ["first"]
    assert console_held
    assert not next_done_early
    assert fake_prompt.prompted == ["first", "second"]
    assert next_result.content == "reply-second"


@pytest.mark.asyncio
async def test_shared_console_human_input_tool_serializes_prompts() -> None:
    """Tests the console lock serializes concurrent prompts to one console.

    The lock is the only reason this class exists separately from
    HumanInputTool, so assert the behaviour and not just that the
    attribute is shared: without it both calls sit inside _prompt_human
    at once, interleaving their panels and racing for a single stdin.

    _prompt_human runs via asyncio.to_thread, so the two calls land on
    different worker threads and the counter needs its own threading
    lock.
    """
    active = 0
    peak = 0
    guard = threading.Lock()

    def fake_prompt(
        prompt: str,
        choices: list[str] | None,
        agent_name: str | None = None,
    ) -> str:
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)  # hold the console, as a real operator would
        with guard:
            active -= 1
        return f"reply-{agent_name}"

    def make_tool_call() -> ToolCall:
        return ToolCall(
            tool_name="from_scratch__human_input",
            arguments={"prompt": "Enter value:"},
        )

    first = SharedConsoleHumanInputTool(agent_name="first")
    second = SharedConsoleHumanInputTool(agent_name="second")
    with patch(
        "llm_agents_from_scratch.tools.default.human_input._prompt_human",
        side_effect=fake_prompt,
    ):
        results = await asyncio.gather(
            first(tool_call=make_tool_call()),
            second(tool_call=make_tool_call()),
        )

    assert peak == 1, f"two prompts overlapped (peak={peak}); lock not held"
    assert {r.content for r in results} == {"reply-first", "reply-second"}


def test_python_interpreter_tool_relative_path_resolves_against_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests a relative path is looked up in cwd, not the caller's cwd."""
    skill_dir = tmp_path / "skill"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "scripts" / "x.py").write_text("print('ran from cwd')")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    tool = PythonInterpreterTool()
    result = tool(
        tool_call=ToolCall(
            tool_name="from_scratch__python_interpreter",
            arguments={"path": "scripts/x.py", "cwd": str(skill_dir)},
        ),
    )

    assert result.error is False
    assert result.content.strip() == "ran from cwd"


def test_python_interpreter_tool_relative_path_and_relative_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests a relative path works when cwd is itself relative."""
    (tmp_path / "skill" / "scripts").mkdir(parents=True)
    (tmp_path / "skill" / "scripts" / "x.py").write_text("print('ok')")
    monkeypatch.chdir(tmp_path)

    tool = PythonInterpreterTool()
    result = tool(
        tool_call=ToolCall(
            tool_name="from_scratch__python_interpreter",
            arguments={"path": "scripts/x.py", "cwd": "skill"},
        ),
    )

    assert result.error is False
    assert result.content.strip() == "ok"


def test_python_interpreter_tool_relative_path_missing_in_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests a script in the caller's cwd is not found when cwd lacks it."""
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    (caller_dir / "x.py").write_text("print('wrong script')")
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    monkeypatch.chdir(caller_dir)

    tool = PythonInterpreterTool()
    result = tool(
        tool_call=ToolCall(
            tool_name="from_scratch__python_interpreter",
            arguments={"path": "x.py", "cwd": str(work_dir)},
        ),
    )

    assert result.error is True
    assert json.loads(result.content) == {
        "error_type": "FileNotFoundError",
        "message": "Script not found: 'x.py'.",
    }


def test_python_interpreter_tool_absolute_path_ignores_cwd(
    tmp_path: Path,
) -> None:
    """Tests an absolute path is used as given when cwd is set."""
    script = tmp_path / "x.py"
    script.write_text("print('absolute')")
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    tool = PythonInterpreterTool()
    result = tool(
        tool_call=ToolCall(
            tool_name="from_scratch__python_interpreter",
            arguments={"path": str(script), "cwd": str(work_dir)},
        ),
    )

    assert result.error is False
    assert result.content.strip() == "absolute"
