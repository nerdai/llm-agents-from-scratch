"""Run notebooks against a chosen LLM provider and record the result.

The runner behind `docs/notebook-status.md`. For each notebook it starts
a fresh kernel with the environment `make_llm()` needs for the requested
provider, executes every code cell, answers any human-input prompt with
a scripted reply, and writes one ledger entry per (notebook, provider)
into `notebook_status.yaml` at the repo root:

    chapter-notebooks/ch04/ch04.ipynb:
      openai: {status: pass, last_tested: '2026-09-29', model: gpt-6.2-sol,
               commit: 1c0c22b0, seconds: 84}

Statuses:

    pass       ran to completion
    fail       a cell raised or timed out (the `note` says which)
    not-wired  the provider setting cannot reach the notebook's LLM, so
               it is not run: a hard-coded local `OllamaLLM(...)` is
               not-wired everywhere, and a notebook that follows
               OLLAMA_API_KEY but not LLM_PROVIDER (`ollama_settings()`,
               or a key check of its own) is not-wired for OpenAI,
               Anthropic and Gemini
    no-llm     nothing in the notebook builds an LLM; it is only executed
               for `ollama-cloud`, where a failure is still recorded as
               `fail`
    opted-out  the notebook's metadata limits it to other providers (see
               below), so it is not run; the `note` names the providers
               it is run on

Local Ollama is deliberately not a provider here: its results depend on
the machine's hardware, not on the notebook.

A notebook can tune its own run through an optional `notebook_status`
block in its notebook-level metadata (`metadata` in the .ipynb JSON):

    "metadata": {
      "notebook_status": {"timeout": 1800, "providers": ["ollama-cloud"]}
    }

    timeout    per-cell timeout in seconds for this notebook; it takes
               precedence over --timeout (higher or lower), for a
               notebook with a cell known to run longer than the rest
    providers  the provider keys the notebook is run on; on any other
               provider it is recorded as `opted-out` and not run, for a
               notebook too slow or too costly to sweep everywhere

Both keys are optional. A malformed block is recorded as a `fail` naming
the problem, so a typo can't silently skip a notebook.

Why not nbclient: it starts kernels with allow_stdin=False, so every
`input()`, and therefore every rich Prompt/Confirm the HITL notebooks
use, fails instantly. Driving the kernel over jupyter_client directly
lets us answer `input_request`s: "y" to an approval gate, a number to a
number question, a name to a name question.

A cell tagged `await:<name>` (for example `await:handler`) makes the
runner wait on that future before running the cell, standing in for the
pause a reader takes between starting background work and reading its
result.

A cell tagged `swap-llm` is the one cell that builds a notebook's LLM
directly (ch03's `OllamaLLM(**settings)`). Run against OpenAI, Anthropic
or Gemini, the runner replaces it with `llm = make_llm()`, the swap the notebook
tells readers to make, so the notebook is checked on every provider.
Outputs from a swapped run are never saved over the notebook.

Outputs are discarded by default so committed notebooks are never
overwritten by a verification run; pass --keep-outputs to write the
executed cells back (serialization mirrors the file, as
insert_provider_note.py does).

Options for unattended runs. The notebook-status workflow always passes
--budget-minutes, --run-url, --regressions-out, --max-memory-gb and
--retries 1, and reruns every notebook; it adds --changed-only only when
a manual run opts in. --exclude is for manual use.

    --changed-only     skip a notebook whose last result still holds: it
                       passed (or was no-llm) and nothing it depends on,
                       the notebook itself, src/, extra/, pyproject.toml
                       or uv.lock, changed since the recorded commit
    --budget-minutes   stop starting notebooks once the next one, judged
                       by its last recorded duration, would overrun the
                       budget; the stalest notebooks run first, so the
                       ones deferred now go first next time
    --run-url          record a link to the run's log on every entry
    --regressions-out  write the notebooks that last passed but fail now
                       as JSON, for the workflow to open issues from
    --max-memory-gb    fail a notebook whose kernel, with everything it
                       started, uses more memory than this, instead of
                       letting it take the whole machine down
    --exclude          comma-separated glob patterns of notebooks not to
                       run; their ledger entries are left as they are
    --retries          rerun a failed notebook up to this many times; a
                       pass on retry is recorded with a caveat naming the
                       first failure, and only a notebook that still
                       fails counts as a regression

Usage:

    uv run python _scripts/run_notebook.py chapter-notebooks/ch04/ch04.ipynb
    uv run python _scripts/run_notebook.py --all --provider anthropic
    uv run python _scripts/run_notebook.py --all --timeout 1500
    uv run python _scripts/run_notebook.py --all --changed-only
"""

import contextlib
import fnmatch
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from queue import Empty
from typing import Any

import fire
import nbformat
import psutil
import yaml
from jupyter_client import KernelManager
from nbformat.v4.rwbase import split_lines

from llm_agents_from_scratch.notebook_utils.llm import _resolve_model

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "notebook_status.yaml"
PROVIDERS = ("ollama-cloud", "openai", "anthropic", "gemini")
#: The provider no-llm notebooks are executed under.
PRIMARY = "ollama-cloud"
NOTEBOOK_GLOBS = (
    "chapter-notebooks/ch*/ch*.ipynb",
    "more-examples/*/*.ipynb",
    "capstones/*/*.ipynb",
)
#: What make_llm() prints, mapped back to the provider key it means.
_USING = re.compile(
    r"✓ Using (Ollama Cloud|Ollama|OpenAI|Anthropic|Gemini) \(([^)]+)\)",
)
_USING_KEY = {
    "Ollama": "ollama",
    "Ollama Cloud": "ollama-cloud",
    "OpenAI": "openai",
    "Anthropic": "anthropic",
    "Gemini": "gemini",
}
_DIRECT = re.compile(r"(?:Ollama|OpenAI|Anthropic|Gemini)LLM\(")
_DIRECT_MODEL = re.compile(
    r"(?:Ollama|OpenAI|Anthropic|Gemini)LLM\(\s*model=\"([^\"]+)\"",
)
_PROVIDER_VARS = (
    "LLM_PROVIDER",
    "OLLAMA_API_KEY",
    "OLLAMA_HOST",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    # the Gemini SDK prefers this one over GEMINI_API_KEY when both are set
    "GOOGLE_API_KEY",
)
_POLL = 0.05
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_CHOICES = re.compile(r"\[([^\[\]/]+(?:/[^\[\]/]+)+)\]:?\s*$")
#: Cell tag prefix: wait on the named future before running the cell.
AWAIT_TAG = "await:"
#: Cell tag: the one cell that builds the notebook's LLM directly (ch03's
#: `OllamaLLM(**settings)`). For a provider other than Ollama Cloud it is
#: replaced by what the notebook tells readers to swap in, so the swap is
#: checked on every provider instead of the notebook reading "not wired".
SWAP_LLM_TAG = "swap-llm"
SWAP_LLM_SOURCE = (
    "from llm_agents_from_scratch.notebook_utils import make_llm\n"
    "\n"
    "llm = make_llm()"
)
#: Besides the notebook itself, what a change to can change its result.
DEPENDS_ON = ("src", "extra", "pyproject.toml", "uv.lock")
#: Statuses that --changed-only trusts while nothing has changed.
_HOLDS = ("pass", "no-llm")
#: Seconds between memory checks while a cell runs (--max-memory-gb).
_MEMORY_CHECK = 1.0


def _tracked_notebooks() -> list[Path]:
    roots = sorted({g.split("/", maxsplit=1)[0] for g in NOTEBOOK_GLOBS})
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--", *roots],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return sorted(Path(p) for g in NOTEBOOK_GLOBS for p in glob.glob(g))
    return sorted(Path(p) for p in listed if p.endswith(".ipynb"))


def _head_commit() -> str:
    done = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def _unchanged_since(commit: str, path: Path) -> bool:
    """Whether nothing `path` depends on changed since `commit`.

    Compares against the working tree, so uncommitted edits count as
    changes, and so do new files git doesn't ignore (`git diff` alone
    skips untracked files). An unknown commit (e.g. a pre-squash branch
    SHA) counts as changed too.
    """
    if not commit:
        return False
    scope = ["--", str(path), *DEPENDS_ON]
    diff = subprocess.run(
        ["git", "diff", "--quiet", commit, *scope],
        capture_output=True,
        check=False,
        cwd=REPO,
    )
    if diff.returncode != 0:
        return False
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", *scope],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    return untracked.returncode == 0 and not untracked.stdout.strip()


def _kernel_env(provider: str) -> dict[str, str]:
    """The environment a kernel needs for `make_llm()` to pick `provider`."""
    env = {k: v for k, v in os.environ.items() if k not in _PROVIDER_VARS}
    key = os.environ.get("OLLAMA_API_KEY")
    if not key:
        raise SystemExit("OLLAMA_API_KEY must be set: every run uses it")
    # Passed on every run: helper processes a notebook starts (ch10's A2A
    # peer servers) use Ollama Cloud with it. make_llm() follows the
    # explicit LLM_PROVIDER below, so the key cannot reroute the notebook.
    env["OLLAMA_API_KEY"] = key
    if provider == "ollama-cloud":
        return env
    var = f"{provider.upper()}_API_KEY"
    key = os.environ.get(var)
    if not key:
        raise SystemExit(f"{provider} needs {var} set")
    env[var] = key
    env["LLM_PROVIDER"] = provider
    return env


def _answer(recent_text: str, prompt: str) -> str:
    """The scripted human's reply to an input prompt."""
    text = f"{recent_text}\n{prompt}"
    if "Approve this result?" in text:
        return "y"
    # rich Prompt with choices renders "> [a/b/c]: "; anything else is
    # rejected and re-asked forever, so pick the first listed choice
    last = _ANSI.sub("", text).rstrip().splitlines()[-1:] or [""]
    if m := _CHOICES.search(last[0]):
        return m.group(1).split("/")[0]
    # classify by the question being asked now, not the whole recent
    # output: concurrent subagents (ch09) interleave their prompts, so an
    # earlier "what's your name?" panel can sit right above a "give me a
    # starting number" one. rich draws each prompt in a panel starting
    # with "╭", so the last panel is the current question
    # from the last panel's top border to its bottom border: output another
    # subagent prints after the panel must not decide this answer
    clean = _ANSI.sub("", text)
    start = clean.rfind("╭")
    if start == -1:
        question = clean[-300:]
    else:
        end = clean.find("╰", start)
        question = clean[start : end if end != -1 else None]
    if re.search(r"\b(number|integer|start|value)\b", question, re.I):
        return "6"
    if re.search(r"\bname\b", question, re.I):
        return "Andrei"
    return "yes"


@dataclass
class _CellRun:
    outputs: list[dict[str, Any]] = field(default_factory=list)
    tail: str = ""
    error: str | None = None
    idle: bool = False
    replied: bool = False


def _pump_stdin(kc: Any, msg_id: str, run: _CellRun) -> None:
    try:
        m = kc.stdin_channel.get_msg(timeout=_POLL)
    except Empty:
        return
    if m["header"]["msg_type"] != "input_request":
        return
    # the prompt text is printed before input() is called; make sure it
    # has been read from iopub before choosing the reply
    _pump_iopub(kc, msg_id, run)
    ans = _answer(run.tail[-1500:], m["content"].get("prompt", ""))
    run.outputs.append(
        {
            "output_type": "stream",
            "name": "stdout",
            "text": f"[scripted human] > {ans}\n",
        },
    )
    kc.input(ans)


#: Outputs of the cells already run in the current kernel, by execute
#: msg_id. Background work a cell started (ch04's agent run) keeps
#: printing after the cell finishes; ipykernel parents that output to the
#: starting cell, and Jupyter appends it there, so the runner does too.
_EARLIER: dict[str, list[dict[str, Any]]] = {}


def _append_stream(outputs: list[dict[str, Any]], c: dict[str, Any]) -> None:
    last = outputs[-1] if outputs else None
    if (
        last is not None
        and last["output_type"] == "stream"
        and last["name"] == c["name"]
    ):
        last["text"] += c["text"]  # coalesce like Jupyter does
    else:
        outputs.append(
            {"output_type": "stream", "name": c["name"], "text": c["text"]},
        )


def _pump_iopub(kc: Any, msg_id: str, run: _CellRun) -> None:
    try:
        while True:
            m = kc.get_iopub_msg(timeout=_POLL)
            parent = m["parent_header"].get("msg_id")
            kind, c = m["header"]["msg_type"], m["content"]
            if parent != msg_id:
                earlier = _EARLIER.get(parent)
                if earlier is not None and kind == "stream":
                    _append_stream(earlier, c)
                continue
            if kind == "stream":
                run.tail += c["text"]
                _append_stream(run.outputs, c)
            elif kind in ("execute_result", "display_data"):
                # rich renders prompts through display() under ipykernel,
                # so the prompt text arrives here, not on the stream
                run.tail += c["data"].get("text/plain", "")
                out = {
                    "output_type": kind,
                    "data": c["data"],
                    "metadata": c.get("metadata", {}),
                }
                if kind == "execute_result":
                    out["execution_count"] = c.get("execution_count")
                run.outputs.append(out)
            elif kind == "error":
                run.error = f"{c['ename']}: {c['evalue']}"
                run.outputs.append(
                    {
                        "output_type": kind,
                        "ename": c["ename"],
                        "evalue": c["evalue"],
                        "traceback": c["traceback"],
                    },
                )
            elif kind == "status" and c["execution_state"] == "idle":
                run.idle = True
    except Empty:
        pass


def _pump_shell(kc: Any, msg_id: str, run: _CellRun) -> None:
    try:
        r = kc.shell_channel.get_msg(timeout=_POLL)
    except Empty:
        return
    if r["parent_header"].get("msg_id") != msg_id:
        return
    run.replied = True
    # the iopub `error` message doesn't always arrive (seen with an
    # ExceptionGroup raised by a top-level await), but the execute reply
    # still says the cell failed; without this the failure surfaces as a
    # NameError in a later cell
    content = r.get("content", {})
    if run.error is None and content.get("status") == "error":
        run.error = f"{content.get('ename')}: {content.get('evalue')}"
    elif run.error is None and content.get("status") == "aborted":
        run.error = "execution aborted"


def _tree_memory_gb(pid: int) -> float:
    """Resident memory of `pid` and every process under it, in GB."""
    try:
        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0.0
    total = 0
    for proc in procs:
        with contextlib.suppress(psutil.Error):
            total += proc.memory_info().rss
    return total / 1024**3


def _run_cell(
    kc: Any,
    cell: dict[str, Any],
    timeout: float,
    memory: tuple[int, float] | None = None,
) -> None:
    """Execute one cell in place, answering stdin prompts.

    Outputs are written into the cell as they arrive, so a failed cell
    keeps what it produced. Raises on error/timeout, and with `memory`
    (kernel pid, limit in GB) also when the kernel and everything it
    started use more than the limit.
    """
    msg_id = kc.execute("".join(cell["source"]), allow_stdin=True)
    run = _CellRun()
    cell["outputs"] = run.outputs
    _EARLIER[msg_id] = run.outputs
    start = checked = time.time()
    while not (run.replied and run.idle):
        now = time.time()
        if now - start > timeout:
            raise TimeoutError(f"cell exceeded {timeout:.0f}s")
        if memory is not None and now - checked >= _MEMORY_CHECK:
            checked = now
            pid, limit = memory
            used = _tree_memory_gb(pid)
            if used > limit:
                raise MemoryError(
                    f"kernel and its processes used {used:.1f} GB"
                    f" (limit {limit:g} GB)",
                )
        _pump_stdin(kc, msg_id, run)
        _pump_iopub(kc, msg_id, run)
        _pump_shell(kc, msg_id, run)
    if run.error:
        raise RuntimeError(run.error)


def _code(nb: dict[str, Any]) -> str:
    return "".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )


def _wiring(nb: dict[str, Any]) -> tuple[str, str]:
    """How the notebook gets its LLM.

    Returns (wiring, model hint), where wiring is one of `wired`
    (`make_llm()`: every provider), `ollama-wired` (`ollama_settings()`:
    Ollama Cloud only), `direct` or `none`.
    """
    source = _code(nb)
    if "make_llm(" in source:
        return "wired", ""
    if "ollama_settings(" in source or "OLLAMA_API_KEY" in source:
        # follows OLLAMA_API_KEY (itself, or via the helper processes it
        # starts) but not LLM_PROVIDER
        # when the LLM lives in a helper process (ch10's A2A servers), the
        # notebook never prints make_llm()'s "Using" line; report the model
        # those processes resolve via ollama_settings() instead
        return "ollama-wired", _resolve_model("ollama-cloud", "default", None)
    if _DIRECT.search(source):
        m = _DIRECT_MODEL.search(source)
        return "direct", m.group(1) if m else "constructed directly"
    if "ensure_ollama(" in source:
        # no LLM in the notebook itself, but something it starts (an A2A
        # server app, say) needs a local Ollama service
        return "direct", "local Ollama via a helper process"
    return "none", ""


def _positive_seconds(value: object) -> bool:
    """Whether `value` is a positive number of seconds a float can hold.

    Rejects booleans, NaN and infinity, and integers too large for a
    float (JSON allows them; `float()` would raise `OverflowError`).
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        seconds = float(value)
    except OverflowError:
        return False
    return math.isfinite(seconds) and seconds > 0


def _status_settings(
    nb: dict[str, Any],
) -> tuple[float | None, tuple[str, ...] | None]:
    """The notebook's own `notebook_status` metadata settings.

    Returns:
        tuple[float | None, tuple[str, ...] | None]: (per-cell timeout in
            seconds, providers the notebook is run on), each None when
            the notebook doesn't set it.

    Raises:
        ValueError: When the block or one of its keys is malformed.
    """
    settings = nb.get("metadata", {}).get("notebook_status")
    if settings is None:
        return None, None
    if not isinstance(settings, dict):
        raise ValueError("notebook_status metadata must be a mapping")
    unknown = set(settings) - {"timeout", "providers"}
    if unknown:
        raise ValueError(
            f"unknown notebook_status keys: {', '.join(sorted(unknown))}",
        )
    timeout = settings.get("timeout")
    if timeout is not None and not _positive_seconds(timeout):
        raise ValueError(
            "notebook_status timeout must be positive, finite seconds:"
            f" {timeout!r}",
        )
    providers = settings.get("providers")
    if providers is not None:
        if not isinstance(providers, list) or not all(
            p in PROVIDERS for p in providers
        ):
            raise ValueError(
                "notebook_status providers must be a list drawn from"
                f" {', '.join(PROVIDERS)}: {providers!r}",
            )
        providers = tuple(providers)
    return (float(timeout) if timeout is not None else None), providers


def _swap_llm(nb: dict[str, Any]) -> bool:
    """Swap every `swap-llm`-tagged cell for `llm = make_llm()`.

    Returns whether any cell was swapped.
    """
    swapped = False
    for cell in nb["cells"]:
        if SWAP_LLM_TAG in cell.get("metadata", {}).get("tags", []):
            cell["source"] = SWAP_LLM_SOURCE.splitlines(keepends=True)
            swapped = True
    return swapped


def _stream_text(nb: dict[str, Any]) -> str:
    return "".join(
        o["text"]
        for c in nb["cells"]
        for o in c.get("outputs", [])
        if o.get("output_type") == "stream"
    )


def _reported_llm(text: str, provider: str) -> re.Match[str] | None:
    """The "Using" line that names the LLM the examples ran on.

    Prefers the last line naming `provider`: a notebook may also print
    a helper's log (ch10's A2A server always reports Ollama Cloud).
    Otherwise the last line (ch03's setup cell reports ollama_settings()
    before a swapped make_llm()), so a wrong provider is still caught.
    """
    matches = list(_USING.finditer(text))
    for match in reversed(matches):
        if _USING_KEY[match[1]] == provider:
            return match
    return matches[-1] if matches else None


def _progress(path: Path, index: int, t0: float, err: str = "") -> None:
    state = f"failed: {err}" if err else "ok"
    print(
        f"  {path.name} cell {index}: {state} ({time.time() - t0:.0f}s)",
        file=sys.stderr,
        flush=True,
    )


def _dump(path: Path, nb: dict[str, Any], provider: str) -> Path:
    """Write an executed notebook where a failure can be inspected."""
    out = Path(tempfile.gettempdir()) / "notebook_runs" / provider / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return out


def _await_tagged(
    kc: Any,
    cell: dict[str, Any],
    timeout: float,
    memory: tuple[int, float] | None = None,
) -> None:
    """Stand in for a reader's pause before a cell tagged `await:<name>`.

    Some notebooks start work in one cell and read its result a few cells
    later, relying on the reader's pace for it to finish. The tag names the
    future, or list of futures, to wait on (for example `await:handler`);
    the runner waits for it without raising, so the tagged cell still
    sees any exception the way it would interactively. Tags are hidden
    from readers.
    """
    for tag in cell.get("metadata", {}).get("tags", []):
        if not tag.startswith(AWAIT_TAG):
            continue
        name = tag.removeprefix(AWAIT_TAG)
        if not name.isidentifier():
            raise ValueError(f"bad tag {tag!r}: expected await:<name>")
        # the name may be one future or a list of them (a replication
        # loop's handlers); wait for all of them either way
        code = (
            "import asyncio as _nb\n"
            f"_nb_x = {name}\n"
            "_nb_fs = _nb_x if isinstance(_nb_x, (list, tuple, set)) "
            "else [_nb_x]\n"
            "await _nb.wait(list(_nb_fs))"
        )
        pause = {"source": [code]}
        _run_cell(kc, pause, timeout, memory)


def _shutdown(km: Any) -> None:
    """Shut the kernel down and stop anything it left running.

    A notebook that starts server subprocesses (ch10's A2A peers) cleans
    them up itself on success, but a failed or timed-out cell can skip
    that, leaving a server bound to its port for the next run to reuse.
    """
    pid = getattr(km.provisioner, "pid", None)
    children: list[psutil.Process] = []
    if pid is not None:
        with contextlib.suppress(psutil.Error):
            children = psutil.Process(pid).children(recursive=True)
    km.shutdown_kernel(now=True)
    for child in children:
        with contextlib.suppress(psutil.Error):
            child.terminate()
    _, alive = psutil.wait_procs(children, timeout=5)
    for child in alive:
        with contextlib.suppress(psutil.Error):
            child.kill()


def _execute(
    path: Path,
    nb: dict[str, Any],
    provider: str,
    timeout: float,
    max_memory_gb: float | None = None,
) -> str | None:
    """Run every code cell in a fresh kernel; return the first failure."""
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            # drop committed outputs so only this run's are classified
            cell["outputs"] = []
            cell["execution_count"] = None
    _EARLIER.clear()
    km = KernelManager(kernel_name="python3")
    km.start_kernel(cwd=str(path.parent), env=_kernel_env(provider))
    kc = km.client()
    kc.start_channels()
    kc.wait_for_ready(timeout=60)
    pid = getattr(km.provisioner, "pid", None)
    memory = (
        (pid, max_memory_gb)
        if pid is not None and max_memory_gb is not None
        else None
    )
    count = 0
    try:
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            count += 1
            t0 = time.time()
            try:
                _await_tagged(kc, cell, timeout, memory)
                _run_cell(kc, cell, timeout, memory)
                cell["execution_count"] = count
            except Exception as e:  # noqa: BLE001
                _progress(path, i, t0, str(e))
                return f"cell {i}: {e}"
            _progress(path, i, t0)
    finally:
        kc.stop_channels()
        _shutdown(km)
    return None


def _entry(
    status: str,
    model: str = "",
    note: str = "",
    seconds: int = 0,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "status": status,
        "last_tested": date.today().isoformat(),
        "model": model,
        "commit": _head_commit(),
        "seconds": seconds,
    }
    if note:
        entry["note"] = note
    return entry


def _skip(wiring: str, provider: str) -> dict[str, Any] | None:
    """The entry for a run that would not exercise `provider`, if any."""
    if wiring == "none" and provider != PRIMARY:
        return _entry("no-llm")
    if wiring == "ollama-wired" and provider != "ollama-cloud":
        return _entry(
            "not-wired",
            note="follows OLLAMA_API_KEY, not LLM_PROVIDER; not run",
        )
    if wiring == "direct":
        return _entry("not-wired", note="constructs its LLM directly; not run")
    return None


def _own_settings(
    nb: dict[str, Any],
    provider: str,
) -> tuple[float | None, dict[str, Any] | None]:
    """The notebook's own timeout, and its entry if it isn't run here.

    Returns:
        tuple[float | None, dict[str, Any] | None]: (the per-cell timeout
            from the notebook's `notebook_status` metadata, or None; the
            ledger entry to record instead of running it on `provider`,
            or None): `opted-out` when its `providers` leave `provider`
            out, `fail` when the metadata is malformed.
    """
    try:
        timeout, providers = _status_settings(nb)
    except ValueError as e:
        return None, _entry("fail", note=str(e))
    if providers is not None and provider not in providers:
        return timeout, _entry(
            "opted-out",
            note=f"metadata limits it to {', '.join(providers)}; not run",
        )
    return timeout, None


def _settled_by_metadata(path: Path, provider: str) -> bool:
    """Whether the notebook's metadata decides its entry without a run.

    True when its `notebook_status` metadata opts it out of `provider`
    or is malformed: either way it records an entry without executing,
    so the time budget has no reason to defer it.
    """
    nb = json.loads(path.read_text(encoding="utf-8"))
    return _own_settings(nb, provider)[1] is not None


def run_one(
    path: Path,
    provider: str,
    timeout: float,
    keep_outputs: bool,
    max_memory_gb: float | None = None,
) -> dict[str, Any]:
    """Run one notebook against `provider` and return its ledger entry.

    A `timeout` set in the notebook's `notebook_status` metadata takes
    precedence over the `timeout` passed here.
    """
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    own_timeout, not_run = _own_settings(nb, provider)
    if own_timeout is not None:
        timeout = own_timeout
    wiring, hint = _wiring(nb)
    # a provider the notebook doesn't build itself: run the documented swap
    swapped = provider != PRIMARY and _swap_llm(nb)
    if swapped:
        wiring = "wired"
    if skipped := not_run or _skip(wiring, provider):
        return skipped
    t0 = time.time()
    failure = _execute(path, nb, provider, timeout, max_memory_gb)
    seconds = round(time.time() - t0)
    used = _reported_llm(_stream_text(nb), provider)
    model = used.group(2) if used else hint
    if failure:
        print(
            f"  executed notebook: {_dump(path, nb, provider)}",
            file=sys.stderr,
        )
        return _entry("fail", model, failure, seconds)
    if wiring == "none":
        return _entry("no-llm", seconds=seconds)
    if wiring == "wired" and not used:
        return _entry("fail", model, "make_llm() never reported", seconds)
    if used and _USING_KEY[used[1]] != provider:
        return _entry("fail", model, f"ran on {used[1]}", seconds)
    if keep_outputs and swapped:
        print(
            f"  not saving outputs: {SWAP_LLM_TAG} cell was swapped",
            file=sys.stderr,
        )
    elif keep_outputs:
        # store multiline text as lists of lines, the way Jupyter saves
        # notebooks; single strings are valid nbformat but some viewers
        # (ReviewNB) don't render them
        nb = split_lines(nbformat.from_dict(nb))
        with path.open("w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1, ensure_ascii=raw.isascii())
            f.write("\n")
    return _entry("pass", model, seconds=seconds)


def _run_with_retries(  # noqa: PLR0913 - run_one's arguments plus retries
    path: Path,
    provider: str,
    timeout: float,
    keep_outputs: bool,
    *,
    max_memory_gb: float | None,
    retries: int,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run `path`, rerunning it up to `retries` times while it fails.

    A pass after a failure carries a `caveat` naming the first failure,
    which the status page shows as a footnote. With a `deadline` (the
    time budget's end, from `time.time()`), a retry is only started if
    the failed attempt's duration still fits before it, the same gate
    `main()` applies before starting any notebook.
    """
    entry = run_one(path, provider, timeout, keep_outputs, max_memory_gb)
    first = str(entry.get("note", ""))
    for attempt in range(retries):
        if entry["status"] != "fail":
            break
        if deadline is not None and time.time() + entry["seconds"] > deadline:
            entry["note"] = f"{entry.get('note', '')} (not retried: budget)"
            break
        print(
            f"{path}  {provider}: failed ({entry.get('note', '')});"
            f" retry {attempt + 1}",
            flush=True,
        )
        entry = run_one(path, provider, timeout, keep_outputs, max_memory_gb)
        if entry["status"] != "fail":
            entry["caveat"] = f"passed on retry; first attempt: {first}"
    return entry


def main(  # noqa: PLR0913 - one keyword per CLI flag
    *paths: str,
    provider: str = PRIMARY,
    all: bool = False,  # noqa: A002 - mirrors the CLI flag
    timeout: float = 1200,
    keep_outputs: bool = False,
    ledger: str = str(LEDGER),
    changed_only: bool = False,
    budget_minutes: float | None = None,
    run_url: str = "",
    regressions_out: str = "",
    max_memory_gb: float | None = None,
    exclude: str = "",
    retries: int = 0,
) -> None:
    """Run notebooks against `provider` and record results in the ledger.

    Args:
        *paths (str): Notebooks to run. Ignored when --all is given.
        provider (str): One of ollama-cloud, openai, anthropic, gemini.
            Defaults to "ollama-cloud".
        all (bool): Run every tracked notebook. Defaults to False.
        timeout (float): Per-cell timeout in seconds; a notebook's own
            `notebook_status` metadata timeout overrides it. Defaults to
            1200.
        keep_outputs (bool): Write executed outputs back into the notebook
            on a pass. Defaults to False (outputs discarded).
        ledger (str): Path of the YAML ledger to update.
        changed_only (bool): Skip notebooks whose last pass (or no-llm)
            still holds because nothing they depend on changed since the
            recorded commit. Defaults to False.
        budget_minutes (float | None): Stop starting notebooks once the
            next one would overrun this many minutes, judged by its last
            recorded duration; the stalest notebooks run first. Defaults
            to None (no budget).
        run_url (str): Link to this run's log, recorded on every entry.
            Defaults to "" (not recorded).
        regressions_out (str): Write the notebooks that last passed (or
            were no-llm) but fail now to this path as JSON. Defaults to ""
            (not written).
        max_memory_gb (float | None): Fail a notebook, and stop its
            kernel, once the kernel and every process it started use
            more than this many GB. Defaults to None (no limit).
        exclude (str): Comma-separated glob patterns (e.g. "capstones/*")
            of notebooks not to run; their ledger entries are left as
            they are. Defaults to "" (none).
        retries (int): Rerun a failed notebook up to this many times. A
            pass on retry is recorded with a `caveat` naming the first
            failure and isn't a regression. Defaults to 0.
    """
    if provider not in PROVIDERS:
        raise SystemExit(f"provider must be one of {', '.join(PROVIDERS)}")
    targets = _tracked_notebooks() if all else [Path(p) for p in paths]
    patterns = [p.strip() for p in exclude.split(",") if p.strip()]
    targets = [
        t
        for t in targets
        if not any(fnmatch.fnmatch(str(t), pat) for pat in patterns)
    ]
    if not targets:
        raise SystemExit("nothing to run: pass notebook paths or --all")
    ledger_path = Path(ledger)
    data: dict[str, Any] = {}
    if ledger_path.exists():
        data = yaml.safe_load(ledger_path.read_text(encoding="utf-8")) or {}

    def key_of(path: Path) -> str:
        return str(path.relative_to(REPO)) if path.is_absolute() else str(path)

    def previous(path: Path) -> dict[str, Any]:
        return data.get(key_of(path), {}).get(provider) or {}

    if budget_minutes is not None:
        # never-run first, then oldest; stable, so ties keep path order
        targets = sorted(
            targets,
            key=lambda p: str(previous(p).get("last_tested", "")),
        )
    started = time.time()
    deadline = (
        started + budget_minutes * 60 if budget_minutes is not None else None
    )
    ran = 0
    deferred: list[str] = []
    regressions: list[dict[str, str]] = []
    failed = 0
    for path in targets:
        key = key_of(path)
        prev = previous(path)
        if (
            changed_only
            and prev.get("status") in _HOLDS
            and _unchanged_since(str(prev.get("commit", "")), path)
        ):
            print(
                f"{key}  {provider}: unchanged since {prev['commit']}, skipped",
                flush=True,
            )
            continue
        if budget_minutes is not None and ran:
            expected = float(prev.get("seconds", 0))
            if time.time() - started + expected > budget_minutes * 60 and (
                not _settled_by_metadata(path, provider)
            ):
                deferred.append(key)
                continue
        entry = _run_with_retries(
            path,
            provider,
            timeout,
            keep_outputs,
            max_memory_gb=max_memory_gb,
            retries=retries,
            deadline=deadline,
        )
        # an entry recorded without executing (opted-out, not-wired) took
        # no time, so it mustn't count as the run the budget lets through
        ran += entry["seconds"] > 0
        if run_url:
            entry["run_url"] = run_url
        if prev.get("status") in _HOLDS and entry["status"] == "fail":
            regressions.append(
                {
                    "notebook": key,
                    "provider": provider,
                    "note": str(entry.get("note", "")),
                    "run_url": run_url,
                },
            )
        data.setdefault(key, {})[provider] = entry
        ledger_path.write_text(
            yaml.safe_dump(data, sort_keys=True),
            encoding="utf-8",
        )
        failed += entry["status"] == "fail"
        model = f" ({entry['model']})" if entry["model"] else ""
        note = f"  {entry['note']}" if entry.get("note") else ""
        print(
            f"{key}  {provider}: {entry['status']}{model}"
            f"  {entry['seconds']}s{note}",
            flush=True,
        )
    if deferred:
        print(
            f"budget of {budget_minutes:g} min reached; deferred"
            f" {len(deferred)}: {', '.join(deferred)}",
            flush=True,
        )
    if regressions_out:
        Path(regressions_out).write_text(
            json.dumps(regressions, indent=2) + "\n",
            encoding="utf-8",
        )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    fire.Fire(main)
