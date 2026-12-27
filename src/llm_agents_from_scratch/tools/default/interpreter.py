"""PythonInterpreterTool default tool."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Any, ClassVar

from ...base.tool import BaseTool
from ...data_structures import ToolCall, ToolCallResult
from ...errors import UnsandboxedCodeExecutionWarning

DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_OUTPUT_CHARS = 20_000
TRUNCATION_MARKER = "...[TRUNCATED]"

# The only environment variables a script gets to see. Everything else,
# API keys included, stays with the caller.
PASSTHROUGH_ENV_VARS = (
    "PATH",
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    # Windows: needed to start Python, and its equivalents of HOME
    "SYSTEMROOT",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
)


UNSANDBOXED_WARNING = (
    "PythonInterpreterTool is about to run code on this machine, with "
    "your permissions and without a sandbox. When an LLM agent uses "
    "this tool, the code is written by the LLM and can read, modify or "
    "delete your files. Run it in a container or virtual machine if "
    "that is a concern. This warning is shown once per process."
)


class PythonInterpreterTool(BaseTool):
    """A tool for executing a local Python script.

    Warning:
        PythonInterpreterTool runs code on this machine, with your
        permissions and without a sandbox. When an LLM agent uses this
        tool, the code is written by the LLM and can read, modify or
        delete your files. Run it in a container or virtual machine if
        that is a concern. The first run in a process emits an
        ``UnsandboxedCodeExecutionWarning`` saying so.

    The script runs as a local process with the caller's permissions.
    This is not a sandbox: the script can still read and write files.
    Three guards limit accidents: a timeout, a scrubbed environment
    (only ``PASSTHROUGH_ENV_VARS`` reach the script, so API keys do
    not), and a cap on the output returned to the LLM.

    The cap protects the LLM's context window, not memory: the script's
    whole output is still buffered before it is cut.

    The timeout stops the script's own process only. Processes the
    script started itself, such as ``multiprocessing`` workers, are not
    stopped and can outlive the tool call.

    Text is exchanged with the script as UTF-8 in both directions,
    whatever the caller's locale.

    Attributes:
        timeout (float | None): Seconds a script may run before it is
            stopped. ``None`` disables the timeout.
        max_output_chars (int): Longest stdout, or stderr on failure,
            returned before truncation.
    """

    # One warning per process, whichever instance or thread runs first.
    _warned: ClassVar[bool] = False
    _warned_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        timeout: float | None = DEFAULT_TIMEOUT,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        """Initialize a PythonInterpreterTool.

        Args:
            timeout (float | None): Seconds a script may run before it
                is stopped. ``None`` disables the timeout. Defaults to
                60.
            max_output_chars (int): Longest stdout, or stderr on
                failure, returned before truncation. Defaults to
                20,000.

        Raises:
            ValueError: If ``timeout`` is not positive, or
                ``max_output_chars`` is negative.
        """
        if timeout is not None and timeout <= 0:
            raise ValueError("`timeout` must be positive, or None.")
        if max_output_chars < 0:
            raise ValueError("`max_output_chars` cannot be negative.")
        self.timeout = timeout
        self.max_output_chars = max_output_chars

    @classmethod
    def _warn_once(cls) -> None:
        """Emit ``UnsandboxedCodeExecutionWarning`` the first time only.

        Called from ``__call__()`` rather than ``__init__()``, because
        ``DEFAULT_TOOLS`` and ``TOOLS_FOR_SKILL_RESOURCES`` build an
        instance at import time. The flag is class-level and guarded by
        a lock, since an agent runs this tool in a worker thread.

        The flag is set only after the warning is emitted. If warnings
        are turned into errors, the warning raises here every time and
        no code runs.
        """
        with cls._warned_lock:
            if cls._warned:
                return
            warnings.warn(
                UNSANDBOXED_WARNING,
                UnsandboxedCodeExecutionWarning,
                stacklevel=2,
            )
            cls._warned = True

    def _truncate(self, text: str) -> str:
        """Cut text to ``max_output_chars``, marking the cut."""
        if len(text) <= self.max_output_chars:
            return text
        return text[: self.max_output_chars] + TRUNCATION_MARKER

    @staticmethod
    def _scrubbed_env() -> dict[str, str]:
        """The caller's environment, reduced to ``PASSTHROUGH_ENV_VARS``.

        Locale variables are among those dropped, so the script's stdio
        encoding is pinned to UTF-8 to match how its output is decoded.
        """
        env = {
            name: os.environ[name]
            for name in PASSTHROUGH_ENV_VARS
            if name in os.environ
        }
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    @staticmethod
    def _script_exists(path: str, cwd: Path | None) -> bool:
        """Whether ``path`` names a script, as seen from ``cwd``.

        A relative ``path`` is resolved against ``cwd`` when one is
        given, matching where the script's process looks for it.
        """
        script = Path(path)
        if cwd is not None and not script.is_absolute():
            script = cwd / script
        return script.exists()

    @property
    def name(self) -> str:
        """Name of the Python interpreter tool."""
        return "from_scratch__python_interpreter"

    @property
    def description(self) -> str:
        """Description of the Python interpreter tool."""
        return (
            "Execute a Python script and return its stdout output. "
            "Provide either 'path' to run an existing script or 'code' to "
            "run inline code. Optionally pipe text to the script via stdin. "
            "Use 'cwd' to set the working directory — modules in that "
            "directory will be importable."
        )

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for tool parameters."""
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Path to an existing Python script. A relative "
                        "path is resolved against 'cwd' when 'cwd' is given."
                    ),
                },
                "code": {
                    "type": "string",
                    "description": (
                        "Inline Python code to execute. Use instead of 'path'."
                    ),
                },
                "stdin": {
                    "type": "string",
                    "description": (
                        "Optional text to pass to the script via stdin."
                    ),
                },
                "cwd": {
                    "type": "string",
                    "description": (
                        "Optional working directory for execution. "
                        "Modules inside this directory are importable."
                    ),
                },
            },
        }

    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Execute the Python interpreter tool.

        Args:
            tool_call (ToolCall): The ToolCall to execute.
            *args (Any): Additional positional arguments.
            **kwargs (Any): Additional keyword arguments.

        Returns:
            ToolCallResult: The script stdout, or an error result.
        """
        raw_path = tool_call.arguments.get("path")
        code = tool_call.arguments.get("code")
        stdin_text = tool_call.arguments.get("stdin")
        raw_cwd = tool_call.arguments.get("cwd")

        if not raw_path and not code:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(
                    {
                        "error_type": "ValueError",
                        "message": "Missing 'path' or 'code'.",
                    },
                ),
                error=True,
            )

        cwd = Path(raw_cwd) if raw_cwd else None

        # the script runs with `cwd` as its working directory, so a
        # relative `path` is looked up there, not in the caller's
        if not code and not self._script_exists(
            raw_path,  # type: ignore[arg-type]
            cwd,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(
                    {
                        "error_type": "FileNotFoundError",
                        "message": f"Script not found: '{raw_path}'.",
                    },
                ),
                error=True,
            )

        tmp_path: Path | None = None

        try:
            if code:
                # written as UTF-8, Python's source encoding, whatever
                # the caller's locale
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix=".py",
                    dir=cwd or Path(tempfile.gettempdir()),
                    delete=False,
                    encoding="utf-8",
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    tmp_file.write(code)
                script_path: str = str(tmp_path)
            else:
                script_path = raw_path  # type: ignore[assignment]

            # only now is code certain to run
            self._warn_once()
            result = subprocess.run(
                [sys.executable, script_path],
                check=False,
                capture_output=True,
                text=True,
                # matches PYTHONIOENCODING in the script's environment
                encoding="utf-8",
                errors="replace",
                input=stdin_text,
                cwd=cwd,
                env=self._scrubbed_env(),
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(
                    {
                        "error_type": "TimeoutError",
                        "message": (
                            f"Script timed out after {self.timeout} seconds."
                        ),
                    },
                ),
                error=True,
            )
        finally:
            if tmp_path:
                tmp_path.unlink(missing_ok=True)

        if result.returncode != 0:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(
                    {
                        "error_type": "RuntimeError",
                        "message": self._truncate(result.stderr),
                    },
                ),
                error=True,
            )

        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=self._truncate(result.stdout),
            error=False,
        )
