<!-- markdownlint-disable-file MD024 -->

# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## Unreleased

### Added

- feat(llms): `GeminiLLM` (in `llms/gemini/`), a `BaseLLM` for Google Gemini built on the Interactions API of the `google-genai` SDK, plus a `gemini` extra (`google-genai>=3.12.0`). Requests are stateless by default (`store=False`): each request includes the full conversation history, so the caller manages conversation state locally. Assistant turns come back as `GeminiChatMessage`, which keeps the response's original steps so that `thought` steps and their signatures are replayed unchanged on the tool-result follow-up. `thinking_level` sets a default thinking level for every request; a per-call `generation_config` wins. `structured_output()` sends the model's JSON schema as the response format and raises `StructuredOutputError` when the interaction did not complete (for example, cut off at the token limit) or the reply is empty or not valid for the model. `make_llm(provider="gemini")` builds one, reading `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and `GEMINI_MODEL`, with `thinking_level="low"` by default (#1240)

### Changed

- refactor(data-structures): `ChatMessage` no longer sets `model_config = ConfigDict(arbitrary_types_allowed=True)`. None of its fields (`ChatRole`, `str`, `list[ToolCall]`) need it, and neither do the `list[Any]` fields of its subclasses `AnthropicChatMessage` and `GeminiChatMessage`. Behaviour is unchanged for these classes; a user subclass that adds a field of a non-Pydantic type must now set the option itself (#1278)
- fix: four code-only fixes. `JSONMemoryStore` reads and writes its file as UTF-8 whatever the locale (on a cp1252 Windows machine a rollout containing an emoji could not be written) and creates its directory before writing; both failures were only logged, so episodes were lost silently. The store does not detect a file's encoding: an existing file that was written under a non-UTF-8 locale encoding and holds non-ASCII characters must be re-saved as UTF-8 before it is loaded. **Behaviour change:** `TaskHandler.cancel()` also cancels the background task running the processing loop, so a run stops when its handler is cancelled, when `asyncio.wait_for()` times out on it, or when a task awaiting it is cancelled (for example a coordinator cancelled while a subagent dispatch is in flight); before, the loop kept running. Cancelling a handler that is already done returns `False` without touching the background task, so a repeated `cancel()` cannot interrupt cleanup still running there. `PythonInterpreterTool` resolves a relative `path` against `cwd` when `cwd` is given, where it used to report "Script not found" unless the path also existed in the caller's working directory. Packaging: the unneeded `asyncio` PyPI dependency is removed, `httpx` and `httpx2` are declared as dependencies, and `ipython` is added to the `notebook-utils` extra (#1277)
- fix(agent): three fixes. **Behaviour change:** `LLMAgent.run()` checks `max_steps` in the `TaskStep` branch, just before `run_step()`, instead of at the top of the loop, so `max_steps` bounds the number of executed steps: a task that needs N steps now completes with `max_steps=N` (it needed `N+1`, and `max_steps=1` always raised `MaxStepsReachedError`). `LLMAgentBuilder.__init__()` copies its list parameters (`tools`, `mcp_providers`, `memories`, `subagents`, `a2a_agents`), so `with_tool()` and the other `with_*` methods no longer mutate the caller's list; before, `general_subagent(llm).builder.with_tool(x)` added `x` to the shared `DEFAULT_TOOLS`. `TaskHandler.load_memories()` skips empty recall blocks, so a memory with no stored episodes no longer adds an empty memories block to the system prompt (#1276)
- fix(a2a): `LLMAgentA2AExecutor.execute()` and `StreamingLLMAgentA2AExecutor.execute()` no longer send `str(e)` to the remote caller when a run raises, since exception text can leak internal paths, URLs or provider error details. The failed status now carries the generic `TASK_FAILED_TEMPLATE` message (new in `a2a/server/constants.py`), which names only the exception type, and the full exception is logged server-side with the A2A task id via `logger.exception()`. The `try` block now also covers `agent.run()`/`agent.run_supervised()`, so a failure while starting the run is reported the same way instead of reaching the client as an `InternalError` with the exception text. `ColoredFormatter.format()` appends the traceback when a record has `exc_info`, so `enable_console_logging()` shows `logger.exception()` details (#1273)
- refactor(a2a): `LLMAgentA2AExecutor.execute()` and `StreamingLLMAgentA2AExecutor.execute()` report a failed run with `updater.failed(message=...)` instead of `updater.update_status(TaskState.TASK_STATE_FAILED, message=...)`, matching the other `TaskUpdater` convenience methods they already call. Behaviour is unchanged; `executor.py` no longer imports `TaskState` (#1272)
- fix(a2a): `LLMAgentA2AExecutor.execute()` and `StreamingLLMAgentA2AExecutor.execute()` no longer start a second rollout for a message that names an existing task (`context.current_task` set). Neither executor can continue a task, so they reject it (`TASK_STATE_REJECTED`, via `updater.reject()`) with the new `CONTINUE_NOT_SUPPORTED` agent message (in the new `a2a/server/constants.py`) and return, without submitting, starting work or touching `_task_handlers` (#1271)
- fix(a2a): `A2AAgentSpec.catalog()` includes each A2A skill's description: every `<a2a_skill>` entry now nests `<name>` and `<description>` (both XML-escaped) instead of holding the skill name alone, so the coordinator can see what a peer's skills do when routing. `CATALOG_INDIVIDUAL_A2A_SKILL_TEMPLATE` changes shape accordingly (#1270)
- fix(a2a): `A2AAgentSpec.catalog()` escapes the agent `name`, the Agent Card `description` and each A2A skill name with `xml_escape()` before inserting them into the `<a2a_agent>` catalog entry. These values come from a remote peer's Agent Card; before this, one containing `<`, `&` or a closing tag produced a malformed entry. Output is unchanged for strings without those characters (#1246)
- refactor(a2a): **breaking API change:** `A2AAgentSpec` is built from the card alone, `A2AAgentSpec(agent_card, headers, timeout)`. `name` and `url` are now read-only properties derived from `agent_card`, `from_agent_card()` is removed (call the constructor instead), and `from_url(url)` is renamed to `discover(base_url)`, with no alias. `url` is the card's first JSON-RPC interface instead of its first interface of any binding, matching `UseA2AAgentTool`, which dispatches over JSON-RPC only; a card with no JSON-RPC interface now raises `A2AAgentCardMissingInterfaceError` at construction, where it used to fail at dispatch (#1268)
- fix(subagents): `SubAgentSpec.catalog()` escapes `name` and `description` with `xml_escape()` before inserting them into the `<subagent>` catalog entry, so a description containing `<`, `&` or a closing tag no longer produces a malformed entry. Output is unchanged for strings without those characters (#1245)
- fix(tools): `SharedConsoleHumanInputTool` serializes prompts with a class-level `threading.Lock` held in the worker thread (new `_prompt_with_lock()` method), instead of an `asyncio.Lock` around the `await`. The `asyncio.Lock` raised `RuntimeError: ... is bound to a different event loop` when prompts were contended in a second `asyncio.run()`, and it was released when a call was cancelled while its prompt was still open, so the next prompt could share stdin with it. A call cancelled while it waits for its turn no longer prompts (a `threading.Event` set by `__call__()`). (#1265)
- feat(tools): `PythonInterpreterTool` runs scripts with a timeout (default 60 seconds, returned as a `TimeoutError` tool result), a scrubbed environment (only `PATH`, `HOME` and the temp-dir variables, plus Windows equivalents, reach the script, so API keys do not) and an output cap (default 20,000 characters, marked `...[TRUNCATED]`); the timeout and cap are validated constructor arguments. Text is exchanged with the script as UTF-8 whatever the caller's locale. The first run in a process emits the new `UnsandboxedCodeExecutionWarning` (#1263)
- fix(ch08): Example 3 of `chapter-notebooks/ch08/ch08.ipynb` names its variable `step_or_task_result`, as the book does, and its last cell prints that result. It printed `result`, a stale variable from Example 2, so the saved output showed the wrong sequence (#1259)
- fix(ch08): `HumanInputTool.__call__()` and `SharedConsoleHumanInputTool.__call__()` no longer have an `except KeyboardInterrupt` branch that returned an error result. When an agent calls either tool the prompt runs in a worker thread, so the branch could not fire: Ctrl+C cancels the run (`CancelledError`). **Behaviour change** for a direct `HumanInputTool()(tool_call)` call on the main thread only: Ctrl+C there now raises `KeyboardInterrupt` instead of returning "Human declined to provide input (KeyboardInterrupt)." The tool is meant to be called by an `LLMAgent`. `EOFError` handling is unchanged (#1258)
- fix(ch08): **behaviour change:** `TaskHandler.request_approval()` fails closed. When the approval prompt gets no response (`EOFError`, e.g. a headless run or Ctrl+D), it raises the new `ApprovalNotReceivedError` (a `TaskHandlerError`), chained from the `EOFError`. The result is neither approved nor rejected: the task fails with that error. Before, it logged "auto-approving" and returned an approved result (#1257)
- fix(ch08): `TaskHandler.request_approval()` no longer has an `except KeyboardInterrupt` branch that auto-approves. It could not fire: the prompt runs in a worker thread, so Ctrl+C cancels the run (`CancelledError`) and never reaches the prompt as `KeyboardInterrupt`. Docstrings of `request_approval()` and `_prompt_for_approval()` updated (#1256)
- fix(memory): `Memory.record()` still writes the episode when a metadata function fails. The failing key is left out of `metadata`, even if the episode already had a value for it, and logged as a warning (key name and `ErrorType: message`); the other keys are kept. Before, one failure, such as the reflection LLM call in `reflective_memory()` timing out, raised out of `asyncio.gather()` and the episode was never written. `CancelledError` and other non-`Exception` `BaseException`s propagate straight away, without waiting for the other functions (#1255)
- docs(ch07): `Episode._error_as_text()`'s docstring no longer says the helper is omitted from the book's listings and figures; Figure 7.3 now shows it as a static member. `_serialize_error()` keeps that sentence (#1254)
- fix(ch07): `step_counter_fn` in Example 3 of `chapter-notebooks/ch07/ch07.ipynb` counts the steps of a Hailstone sequence (the transitions), not its terms, so the sequence for 6 records 8 steps, matching Example 2a (#1252)
- fix(utils): `check_extra_was_installed()` raises `MissingExtraError` for a dotted package name whose parent package is not installed (for example `google.genai` without `google`). Before this, `find_spec()` raised a bare `ModuleNotFoundError` (#1240)
- fix(agent): the `New Step` and `New Step (rejection)` log lines now start with 💡. No other logger emoji changes (#1248)
- fix(skills): skill metadata is escaped before it is inserted into XML prompt blocks. `Skill.catalog()` escapes `name` and `description`; `UseSkillTool._build_skill_content()` escapes the `name` attribute of `<skill_content>`. Only author-written text is escaped: filesystem paths (`location`, the skill directory, each `<file>` path) are left as they are because the LLM copies them into tool calls, and the `SKILL.md` body is not escaped. Two helpers in `utils.py` do the work: `xml_escape()` for element text and `xml_escape_attr()` for a double-quoted attribute. Before this, a description containing `<`, `&` or a closing tag such as `</description>` produced a malformed catalog entry. Output is unchanged for strings without those characters (#1244)
- fix(skills): **behaviour change:** `SKILL.md` frontmatter is split on fence lines instead of on any `---` substring. `validate_skill_dir()` and `Skill.read_body()` share a new helper, `split_frontmatter()` in `skills/utils.py`: the first line must be exactly `---` (a leading byte order mark and trailing whitespace are allowed), and the next such line closes the frontmatter. A `---` inside a YAML value (e.g. `description: a---b`) or in the body no longer splits the file, and CRLF files work. A file with anything before the opening fence, which used to load with that text dropped, is now rejected with `InvalidFrontmatterError`, so `discover_skills()` skips it with a `SkillSkippedWarning` (#1237)
- fix(tools): **behaviour change:** `MCPToolProvider.__init__()` raises the new `ConflictingMCPServerParamsError` when both `stdio_params` and `streamable_http_url` are provided. Before this, it emitted an `MCPWarning`, used stdio and ignored the URL. Pass only one of the two. `MCPWarning` is removed from `llm_agents_from_scratch.errors`, since nothing else used it (#1235)
- fix(agent): `LLMAgentBuilder.build()` no longer leaks MCP sessions when one provider fails during tool discovery. Discovery now lives in a private helper, `LLMAgentBuilder._discover_mcp_tools()`, which `build()` calls. If a provider's `get_tools()` raises, or `build()` is cancelled, it cancels the discoveries still running, calls `close()` on every registered provider (giving up on one that does not close within 5 seconds), and re-raises the original error. Before this, the other providers' sessions stayed open and their discovery calls kept running unawaited. A successful `build()` is unchanged. `MCPToolProvider.session()` also cancels its internal ready-waiter task when the caller is cancelled while a session is being created, so a cancelled discovery leaves no pending task behind (#1232)
- fix(tools): `MCPToolProvider.session()` no longer returns a dead session forever. A cached session is pinged (5 second timeout) before it is returned; if the ping fails or times out, for example because the server crashed or hung, the provider calls `close()` and creates a new session. Before this, every call after a server crash failed with `Connection closed`. Concurrent callers take turns at this check behind an `asyncio.Lock`, so they share one reconnect. Each `session()` call on a cached session now costs one ping round trip (#1230)
- fix(tools): `MCPTool.__call__()` drops `None`-valued fields from the content blocks an MCP server returns, by dumping each block with `exclude_none=True`. This applies to every result the server returns, including a tool error it reports with `isError=True`. A text block is now `{'type': 'text', 'text': '16'}` instead of also carrying `'annotations': None` and `'meta': None`. Fields the server set are kept; code that read an unset field by key should use `.get()`. The JSON error payload returned when the call itself raises is unchanged (#1229)
- fix(tools): `MCPTool.__call__()` no longer raises when `provider.session()` or `session.call_tool()` fails. It returns a `ToolCallResult` with `error=True` and a JSON `error_type` / `message` payload, as `SimpleFunctionTool` and `AsyncSimpleFunctionTool` do. Agent runs are unaffected, because `run_step()` already caught these; code that calls an `MCPTool` directly should check `result.error` instead of catching an exception (#1228)
- fix(tools): `MCPToolProvider.get_tools()` follows `tools/list` pagination, requesting pages with `PaginatedRequestParams(cursor=...)` until the server returns no `next_cursor` (an empty string also ends the listing). Before this, only the first page was read, so a server that paginates its tool list exposed only part of its tools (#1227)
- fix(data_structures): the `NextStepDecision.content` field description now matches `TaskHandler.get_next_step()`. For `next_step`, `content` is the instruction for the next step. For `final_result`, it is to be left empty, because the previous step's result is used as the final answer. The old description asked for the final answer, contradicting the default prompt. The schema the LLM sees changes; behaviour does not (#1226)
- fix(tools): `function_signature_to_json_schema()` maps `int` to the JSON Schema `"integer"` type instead of `"number"` (`float` stays `"number"`). `SimpleFunctionTool` and `AsyncSimpleFunctionTool` validate against this schema, so a non-whole number such as `2.5` for an `int` parameter now returns a `ValidationError` result instead of running the function (#1221)
- fix(notebook_utils): `make_llm(provider="openai")` defaults move from `gpt-5` / `gpt-5-mini`, which OpenAI shut down on Dec 11, 2026, to the replacements OpenAI lists: `gpt-6.2-sol` for the `default` and `judge` roles and `gpt-6.1-terra` for `small`. Every OpenAI call through `make_llm()` failed with a 404 before this (#1220)
- refactor(tools): `function_signature_to_json_schema()` in `tools/simple_function.py` checks for a missing default with the public `inspect.Parameter.empty` instead of the private `inspect._empty`, comparing by identity. Behaviour is unchanged (#1190)

## [0.0.28] - 2026-12-03

### Added

- feat(llms): `OpenAIChatCompletionsLLM` (in `llms/openai_chat_completions/`), a `BaseLLM` for any OpenAI-compatible Chat Completions endpoint (`/v1/chat/completions`), so the framework works with servers such as vLLM, llama.cpp server, LM Studio and Ollama's OpenAI-compatible endpoint: pass `base_url=`. It reuses the `openai` extra and the OpenAI integration's `DataConversionError` and `StructuredOutputError`. `default_request_kwargs` sets request params (e.g. `temperature`, `seed`, `max_tokens`) once for every request; a per-call kwarg wins. Tool call arguments that are not a valid JSON object raise `DataConversionError`. `structured_output()` uses the `json_schema` response format, and raises `StructuredOutputError` for every reply it cannot parse, including one that is not valid for the schema (e.g. from a server that ignores the response format) or is cut off by the token limit. Unit-tested with a mocked client; not yet checked against vLLM, llama.cpp server, LM Studio or a local Ollama (#1156)

### Changed

- fix(llms): `OllamaLLM` in `json_prompt_mode` (the Ollama Cloud path) asks again when a structured-output reply cannot be validated, for example an unescaped quote inside a string, a reply cut off before its closing brace, or stray text after it. It makes up to 3 attempts with the same request and logs a warning for each failed one (the attempt number and error type, never the reply's content), then raises the same `ValidationError` as before. A single malformed reply no longer ends a task (#1146)
- fix(llms): `OllamaLLM` in `json_prompt_mode` (the Ollama Cloud path) no longer fails a task when the model puts a raw line break or tab inside a JSON string of a structured-output reply. Strict validation is tried first; if it fails, the reply is parsed leniently and validated again. A reply that still cannot be validated raises the same `ValidationError` as before (#1144)

## [0.0.27] - 2026-11-17

### Added

### Changed

- chore!: drop Python 3.10 support; `requires-python` is now `>=3.11`. Python 3.10 reached end of life in October 2026, and the security fixes for `pillow` (a core dependency via `qdrant-client[fastembed]`), `filelock` and `tornado` need Python 3.11+. The unit-test matrix now covers 3.11–3.13 (#1141)
- fix(memory-stores): `QdrantMemoryStore` works with `qdrant-client` 1.19+, which removed the client's FastEmbed helpers (`set_model()`, `get_fastembed_vector_params()`, `get_vector_field_name()`, `embedding_model_name`). Fresh installs were crashing in `__init__`. The store now keeps the model and vector names itself and sizes the collection with `get_embedding_size()`. The vector name is unchanged, so collections created by earlier versions still work. The `fastembed` floor is now `qdrant-client[fastembed]>=1.20.0` (#1140)
- chore(deps): upgrade locked dependencies across the root and `extra/` apps to clear Dependabot security alerts, including `pillow` 13 (via `fastembed` 0.9), `aiohttp`, `mcp`, `crewai` 1.15.41, `filelock`, `tornado`, `soupsieve`, `virtualenv` and `opentelemetry-api` (#1140)
- fix(llms): `chat_message_to_anthropic_message_param()` type-checks against the `anthropic` 2.x SDK, whose `MessageParam` gained a `SystemMessageParam` member. Plain user and assistant turns now return their `role` as a literal per branch, so mypy can tell which message type each is. No behaviour change; checked live against API version `2026-10-21` (completion, tool call and result, structured output) (#1094)

## [0.0.26] - 2026-10-19

### Added

### Changed

- docs: the docs site's logo and favicon are now Scratch, the book videos' mascot, replacing the old traced robot. Also fixes the header logo being near-invisible in light mode, where its black ink sat on the black header (#1063)
- feat(notebook-utils): the Ollama Cloud default model for `make_llm()` and `ollama_settings()` (every role) is now `deepseek-v4.1-flash`, replacing `gemma4:31b` (#1024). A behaviour benchmark of all 18 Ollama Cloud models scored whether each chapter notebook's agents make the tool calls the chapter teaches, not just whether it runs. `deepseek-v4.1-flash` was 15/15 on ch04/06/07/08/09 over 3 runs and fastest, while Gemma failed ch09's subagent example. The CrewAI ch10 peer defaults to `ollama_chat/deepseek-v4.1-flash`. `OLLAMA_MODEL` still overrides it (#1037)
- feat(notebook-utils): the Ollama Cloud default model for `make_llm()` and `ollama_settings()` (every role) is now `gemma4:31b`, replacing `kimi-k2.7-code:cloud`. On the chapter notebooks that were flaky on Kimi (ch03, ch08), Gemma 4 passed 10/10 runs vs Kimi's 8/10, and a full Ollama Cloud sweep passed every LLM notebook. `OLLAMA_MODEL` still overrides it. The ch10 peer apps follow suit, including the CrewAI peer's `ollama_chat/gemma4:31b` default (#1024)
- fix(notebook-utils): the `notebook-utils` extra now includes `jinja2`, which pandas' `DataFrame.style` needs. Capstone 1 styles its results table, so installing the extra alone failed at that cell with `AttributeError: The '.style' accessor requires jinja2` (#1017)

## [0.0.25] - 2026-10-10

### Changed

- fix(ch07): `LLMAgent.run()` fails the run when `load_memories()` raises, instead of hanging. It is the only work `_process_loop` awaits before the loop's `try`, so a non-backend error there (e.g. a misconfigured `memories` template raising `KeyError`) escaped the loop and left `await agent.run(task)` pending forever. Backend recall failures are still logged and skipped inside `load_memories()` (#1011)
- fix(ch07): `TaskHandler.record_memory()` skips a memory whose `record()` raises and logs the failure as a warning, so the other memories still record and the task's own result or error reaches the caller. `_process_loop`'s `except` branch goes back to `record_memory(error=e)` + `set_exception(e)`; #857's `try`/`finally` is no longer needed. `load_memories()` now logs instead of emitting `MemoryRecallWarning`, and the unreleased `TaskHandlerWarning` / `MemoryRecallWarning` from #859 are removed: a warnings filter set to "error" could turn them back into exceptions that escaped the run loop and hung `await handler`. Memory failures are logged and never fail a task (#1009)
- fix(ch07): `TaskHandler.load_memories()` skips a memory whose `recall()` raises and keeps the other memories' recalls. Before, a recall failure (e.g. `JSONMemoryStore` in search mode raising `NotImplementedError`) escaped before the run loop's `try`, so `await agent.run(task)` hung forever (#859)
- fix(ch07): `LLMAgent.run()` always settles the task handler when recording a failed task's episode raises. `_process_loop`'s `except` branch awaited `record_memory(error=e)` before `set_exception(e)`, so a memory backend failure there left `await agent.run(task)` hanging forever (#857)
- fix(ch07): `Episode.error` is `Exception | str | None` with a field serializer that writes it as `"{type}: {message}"`, so failed episodes persist to `JSONMemoryStore` and `QdrantMemoryStore` instead of raising `PydanticSerializationError`; episodes read back carry the error as text, and `format()` renders the exception type (#858)
- fix(openai): `OpenAILLM.structured_output()` raises the new `StructuredOutputError` (in `llms/openai/errors.py`) when the response has nothing parseable, e.g. a refusal, instead of returning `None` despite its declared return type; mirrors `AnthropicLLM`. With no tools, `chat()`/`continue_chat_with_tool_results()` pass `openai.omit` instead of `None` (#1008)
- fix(ch07): `reflective_memory()` reflects on the error when an episode ended in one, instead of failing on `episode.result.content` with `result=None` (#1008)
- fix(ch05): `MCPToolProvider.get_tools()` gives a server tool with no description an empty string instead of passing `None` to `MCPTool(desc=...)` (#1008)
- ci: the pre-commit mypy hook runs in the project environment (`uv run mypy -p llm_agents_from_scratch`) so the optional extras' types are checked; in pre-commit's isolated env they were all `Any`. Fixes the 11 errors it surfaced, mostly annotations (#1008)
- refactor(openai): `llms/openai/utils.py` imports `openai`'s param TypedDicts only under `TYPE_CHECKING`, as `llms/anthropic/utils.py` does. `chat_message_to_openai_response_input_param()` and `tool_to_openai_tool()` imported them inside the function body although they are only local-variable annotations, so without the `openai` extra the helpers raised a raw `ModuleNotFoundError`; they now run without it. Two helper-only tests drop their skip guards (#1005)
- fix(ch05): `MCPToolProvider`'s streamable-HTTP path works with mcp 2.0 again. It called `streamable_http_client(url, headers)` and unpacked three values, the 1.x shape; in 2.0 the function takes `(url, *, http_client=None, terminate_on_close=True)` and yields two streams, so every streamable-HTTP provider failed at connect time with `TypeError: streamable_http_client() takes 1 positional argument but 2 were given`. The provider now builds an `httpx2.AsyncClient` carrying `streamable_http_headers` (30 s timeout, 300 s read, redirects followed, matching mcp's own default client), passes it as `http_client=`, and closes it on `close()`. Public API unchanged. The test fixture now mirrors mcp 2.0's signature, so a 1.x-shaped call fails in tests (#1004)
- fix(ch05): `MCPToolProvider.session()` no longer opens a second connection when called concurrently before the first call finishes initializing. It used to create a new `_create_session()` task whenever `_session_ready` was unset. A caller arriving while the first was still awaiting initialization therefore started a second connection (a second server subprocess on the stdio path), overwrote `_session_task` and orphaned the first session. Concurrent dispatches to a subagent whose builder alone owns the provider hit this, because each dispatch calls `build()` -> `get_tools()` -> `session()`. Now a new task starts only when none is in flight or the previous one has finished, so later callers wait on the existing task through the unchanged `asyncio.wait()`. Each caller also holds a local reference to the task it waits on, so a retry that replaces `_session_task` mid-wait can't make another waiter miss the failed attempt's error and return `None`. A failed attempt raises the same error to every waiter, and the next call retries (#1001)

## [0.0.24] - 2026-09-30

### Added

- feat(notebook_utils): `ollama_settings(role, *, model, host)` returns the `OllamaLLM` constructor kwargs that `make_llm()` resolves on its Ollama path: Ollama Cloud (`kimi-k2.7-code:cloud`, `https://ollama.com`, `json_prompt_mode=True`) when `OLLAMA_API_KEY` is set, otherwise local `qwen3:14b` with the service started if needed, `think=False` either way. `make_llm()` now builds its `OllamaLLM` from it, so there is one source of truth. For notebooks that construct `OllamaLLM` themselves because the constructor is the lesson (ch03: `OllamaLLM(**ollama_settings())`) (#984)
- feat(llms): `llms/anthropic/` — `AnthropicLLM` on the Messages API, implementing all four `BaseLLM` methods, with `ChatMessage` <-> `MessageParam` conversion and `tool_to_anthropic_tool()` in `utils.py`; consecutive `tool` messages fold into one `user` turn of `tool_result` blocks. `structured_output()` uses the SDK's native JSON-schema output (`messages.parse(..., output_format=mdl)`) rather than a forced single tool; a `None` parse (refusal, or `max_tokens` mid-object) raises `StructuredOutputError`. `max_tokens` is a stored per-instance default (4096). New `anthropic` extra; `make_llm(provider="anthropic")` now returns a working client and #974's "not yet supported" branch is gone (#981)
- feat(openai): `OpenAILLM(reasoning_effort=...)` — a stored per-instance default merged into every Responses API request as `reasoning={"effort": ...}` unless the call passes its own `reasoning` kwarg, mirroring `OllamaLLM.think`; `make_llm()` defaults it to `"low"` on the OpenAI path, since gpt-5's default effort made the tool-result follow-up in `run_step()` run past the SDK's 600s timeout (#979)

### Changed

- docs(ch07): `BaseMemoryStore`, `JSONMemoryStore` and `QdrantMemoryStore` docstrings named the public dispatcher `search()`, a method that doesn't exist; they now say `recall()`. `max_results` is described as the number of episodes `recall()` returns, not a default "when no explicit count is supplied" (`recall()` takes no count). Docstrings only (#995)
- fix(ch04): `TaskHandler.run_step()` now passes `all_tools` through on the `continue_chat_with_tool_results()` follow-up, the same tool set the opening `chat()` gets. Without them a reasoning model like gpt-5 cannot emit a real `function_call` after seeing a tool result, so it narrates pseudo-tool-calls in a loop instead (~150 repeats of "I need to call the X tool..." in one live run) — ~30s at low effort, a multi-minute apparent hang at default effort. The follow-up branch already handled `tool_calls` on that response; it just never had tools to produce them (#979)

- fix(a2a): `LLMAgentA2AExecutor.cancel()`'s ordering comment was stale again on `a2a-sdk` 1.1.4 -- the ordering it described from 1.1.2 actually flipped: `ActiveTask.cancel()` now awaits our `cancel()` to completion *before* cancelling its own producer task, instead of the other way around (confirmed live: `task_handler`/`background_task` are both still unsettled when our `cancel()` is entered), and separately force-writes a CANCELED fallback to the task store if the task is still non-terminal once the whole call returns. Rewrote both comments to state the current mechanism rather than the 1.1.2 one. `test_cancel_drops_status_if_anything_yields_before_publish` (the negative control proving the old race was real) now `xfail`s on `a2a-sdk >= 1.1.4`, `strict=True` so a future SDK version removing this backstop turns back into a hard failure rather than a silent pass (#961)
- fix(ch10): `LLMAgentA2AExecutor.cancel()`'s ordering comment was stale on `a2a-sdk` 1.1.2 — it attributed the risk to our own `task_handler.cancel()` waking `execute()`, but `ActiveTask.cancel()` actually cancels the producer task itself before calling us, making that step dead code on the default request handler's path; rewrote the comment (and `StreamingLLMAgentA2AExecutor`'s cross-reference) to state the real invariant — nothing that can `await` may precede `updater.cancel()`, or the already-cancelled producer's `finally` closes the event queue first and the terminal status is silently dropped, deterministically, not as a race. Added `tests/a2a/server/test_executor_cancel_regression.py`, driving the real SDK request-handler stack end-to-end (the existing tests call `cancel()` against a bare queue that never closes, so they pass under any ordering, including a broken one) (#885)
- refactor(ch10): `a2a_response_to_tool_call_result()` (`a2a/client/utils.py`) now wraps its own body in `try`/`except`, returning an error `ToolCallResult` for any exception while parsing a peer's response (a malformed/unexpected shape from a non-conformant peer), instead of relying on its one caller (`UseA2AAgentTool.__call__`) to catch it — mirrors the pattern its own nested `a2a_task_to_tool_call_result()` already uses for an unrecognized `TaskState`; `__call__` now just returns the helper's result directly (#875)
- refactor(ch10): `UseA2AAgentTool.__call__` — replaced the module-level `_validate_arguments()` helper (hand-rolled `isinstance` checks for `name`/`task`/`task_id`) with `validate_tool_call_arguments()` (`tools/utils.py`), mirroring #871's `UseSubAgentTool` change; safe for the same reason — `parameters_json_schema`'s `name` enum is always the exact, complete set of dispatchable peer names; an unknown peer name is now caught by that enum as a `ValidationError` listing valid names, more actionable than the removed `A2AAgentNotFoundError`'s plain "not found" message, and nothing caught it by type, so it's deleted (`A2AError`, its still-used base, stays) (#875)
- refactor(ch09): `UseSubAgentTool.__call__` — replaced two manual `isinstance` checks with `validate_tool_call_arguments()` (`tools/utils.py`, added in #851 after this tool was written); since `parameters_json_schema`'s `name` enum is always the exact, complete set of dispatchable subagent names (no `explicit_only`-style carve-out like `UseSkillTool`), an unknown subagent name is now caught by that enum as a `ValidationError` listing the valid names — more actionable for the LLM than the removed `SubAgentNotFoundError`/`SubAgentsError` classes' plain "not found" message ever was, and nothing caught them by type, so both are deleted (#871)
- fix(openai): `tool_to_openai_tool()` no longer declares `"strict": True` — OpenAI's strict mode requires `additionalProperties: false` on every object and every property listed in `required`, which neither of this library's schema generators produces (`function_signature_to_json_schema` deliberately omits defaulted parameters from `required`, which strict mode also forbids); any library-built tool on an OpenAI-backed agent turn was failing with `Invalid schema for function '...': 'additionalProperties' is required to be supplied and to be false`. Flips the flag to `False`, matching the schemas actually produced; a schema normalizer plus an opt-in `strict` flag is a fuller fix left for later (#861)
- chore: `mcp[cli]` lower bound `>=1.9.4` → `>=2.0.0` in `pyproject.toml` — the code has required mcp's 2.0.0+ API (`streamable_http_client`, renamed from `streamablehttp_client`) since #742, but the dependency pin was never bumped to match; today's resolution already lands on mcp 2.x, but nothing previously enforced it (#864)
- refactor(ch08): `_prompt_for_approval` moved out of `TaskHandler.request_approval()` (was a nested closure) to a module-level function in `agent/llm_agent.py`, mirroring `_prompt_human` in `tools/default/human_input.py`; no behavior change, no closure-captured state was needed (#855)
- refactor(ch02): `tools/utils.py` — new `validate_tool_call_arguments()`, matching the `utils.py`-per-subpackage convention already used elsewhere (`skills/`, `llms/ollama/`, `a2a/client/`); replaces the same jsonschema-validation try/except block duplicated across `SimpleFunctionTool`/`AsyncSimpleFunctionTool` (`tools/simple_function.py`) and `HumanInputTool`/`SharedConsoleHumanInputTool` (`tools/default/human_input.py`, ch08); returns `dict[str, str] | None` (an `{"error_type": ..., "message": ...}` dict on failure) rather than a full `ToolCallResult`, so each call site builds its own `ToolCallResult` from `json.dumps(validation_error_details)` (#851)
- fix(ch08): `HumanInputTool`/`SharedConsoleHumanInputTool` — `minLength: 1` on the `prompt` schema property, and the manual `if not prompt:` check in `__call__` replaced with explicit `jsonschema.validate()` enforcement (mirroring `SimpleFunctionTool`'s existing pattern); previously nothing enforced `parameters_json_schema` for these two hand-written tools at runtime, so `minLength` alone would have been purely descriptive (#849)
- refactor(ch10): `a2a/client/` cleanup following #835 — dropped the unused `from __future__ import annotations` (quoted the two self-referencing return annotations instead); renamed `CATALOG_A2A_SKILL_TEMPLATE` → `CATALOG_INDIVIDUAL_A2A_SKILL_TEMPLATE` to distinguish it from the plural `CATALOG_A2A_SKILLS_TEMPLATE`; `A2AAgentSpec.catalog()` now uses a guard clause, matching `LLMAgent`'s `_skills_catalog`/`_subagents_catalog`/`_a2a_agents_catalog` pattern instead of an inline ternary (#836)
- refactor(ch10): `A2AAgentSpec` — plain class instead of a pydantic `BaseModel`, same reasoning as `SubAgentSpec` (#833): `agent_card` is an SDK `AgentCard`, actually a protobuf message rather than a pydantic type, so `arbitrary_types_allowed=True` was the only thing pydantic bought here; same constructor signature, `from_agent_card()`/`from_url()`/`catalog()` unchanged, hand-written `__repr__` (#835)
- refactor(ch09): `SubAgentSpec` — plain class instead of a pydantic `BaseModel`, matching `Skill`/`Memory`/`LLMAgentBuilder`'s pattern for objects that wrap a live collaborator (`arbitrary_types_allowed=True` was the only thing pydantic bought here); same constructor signature, `catalog()` unchanged, hand-written `__repr__` (#833)
- refactor(ch09): `SubAgentSpec.agent: LLMAgent` → `SubAgentSpec.builder: LLMAgentBuilder` — the spec is now pure data holding a build recipe, not a live agent, mirroring `A2AAgentSpec`'s rule; `UseSubAgentTool` builds a fresh `LLMAgent` from the recipe on every dispatch, reusing whatever the builder was given directly (memory stores, MCP providers) across builds (#830)

## [0.0.23] - 2026-08-07

### Added

- feat(ch10): `a2a/server/streaming_executor.py` — `StreamingLLMAgentA2AExecutor` (streaming-capable sibling to `LLMAgentA2AExecutor`, self-contained, drives `LLMAgent.run_supervised()`'s caller-controlled `get_next_step()`/`run_step()` loop directly, publishing two `TASK_STATE_WORKING` updates per step instead of only a final terminal state) and `build_streaming_agent_card()` (mirrors `build_agent_card()`, differing only in `capabilities=AgentCapabilities(streaming=True)`); `a2a/server/__init__.py`/`a2a/__init__.py` re-export both (#817)
- feat(ch10): `a2a/server/` — `LLMAgentA2AExecutor` (bridges inbound A2A tasks to an `LLMAgent`; `cancel()` settles both `TaskHandler.background_task` and the `TaskHandler` future itself, since the latter never resolves on its own) and `build_agent_card()` (plain function returning an `a2a.types.AgentCard`, no composite wrapper class); `a2a/__init__.py` re-exports both alongside the existing client-side names (#787)
- feat(ch10): `A2AAgentSpec.timeout` (default 60.0) — configurable per-peer dispatch timeout for `UseA2AAgentTool`, passed through to `httpx.AsyncClient`; overridable via `from_agent_card()`/`from_url()` (#807)
- feat(ch10): `UseA2AAgentTool` — dispatch schema `name` + `task` + optional `task_id` to resume a peer task parked in `TASK_STATE_INPUT_REQUIRED`; creates an SDK client fresh per dispatch and always closes it; `TaskHandler._use_a2a_agent_tool`/`_a2a_agents_catalog` wired into `run_step` (#800)
- feat(ch10): `LLMAgent.a2a_agents_registry` (keyed by plain peer name, unlike `MCPToolProvider`'s prefixed tool names — A2A dispatch is one generic tool with `name` as an enum value); `LLMAgentBuilder.with_a2a_agent()`/`with_a2a_agents()` fluent methods and `build()` pass-through (#799)
- feat(ch10): `a2a/` package — `A2AAgentSpec`, the registry value type for a peer A2A agent; `from_agent_card()`/`from_url()` construction, `.catalog()` with nested `<a2a_skills>`; `errors/a2a.py` — `A2AAgentCardMissingInterfaceError` (#798)
- chore(ch10): add `a2a-sdk` core dependency; `errors/a2a.py` — `A2AError`/`A2AAgentNotFoundError`, mirroring `errors/subagents.py`'s `SubAgentsError`/`SubAgentNotFoundError` pattern (#797)

### Changed

- refactor(ch10): split `a2a/` into `a2a/client/` (`spec.py`, `tools.py`, `utils.py`, `constants.py`) ahead of #787's server-side additions; `a2a/__init__.py`'s public re-exports are unchanged (#811)

## [0.0.22] - 2026-08-04

### Added

- feat(ch09): `SubAgentSpec.skills_scopes` and `SubAgentSpec.explicit_only_skills` — per-sub-agent skill scope control, mirroring `max_steps`; `UseSubAgentTool` forwards both to `spec.agent.run()`; `None` (default) preserves prior behaviour (#781)
- feat(ch09): `current_subagent_name` — `contextvars.ContextVar` set by `UseSubAgentTool` around a dispatched sub-agent's `run()`; `ColoredFormatter` prepends `[name]` to every log line emitted while that sub-agent is in flight, so console output distinguishes coordinator logs from sub-agent logs (#775)
- feat(ch09): `subagents/recipes.py` — `general_subagent()` (`DEFAULT_TOOLS`-equipped) and `explore_subagent()` (`ReadFileTool`-only, lower `max_steps`) default subagent factories, mirroring `memory/recipes.py`; use directly with `with_subagents([general_subagent(llm), ...])`, no builder sugar (#765)
- feat(ch09): `SharedConsoleHumanInputTool` — async sibling to `HumanInputTool` safe under concurrent tool execution; class-level `asyncio.Lock` serializes all prompts to a single stdin; optional `agent_name` label rendered in the panel title; extracts `_prompt_human` module-level helper shared by both classes (#747)
- feat(ch09): `LLMAgent.subagents_registry` param, `TaskHandler._use_subagent_tool`, `TaskHandler._subagents_catalog`, and `DEFAULT_SUBAGENTS_CATALOG` template — wires sub-agent registry and `<available_subagents>` catalog into the coordinator; `LLMAgentBuilder.with_subagent()` / `with_subagents()` fluent methods (#756, #746)
- feat(ch09): `SubAgentSpec.catalog()` and `CATALOG_SPEC_TEMPLATE` — XML catalog entry for a sub-agent, mirroring `Skill.catalog()` / `CATALOG_SKILL_TEMPLATE` from Ch06 (#756)
- feat(ch09): `UseSubAgentTool` — async tool dispatching tasks to named sub-agents; catches all exceptions (incl. `MaxStepsReachedError`) as error results (#755)
- feat(ch09): `SubAgentSpec` — Pydantic model registering a named sub-agent (name, description, agent, max_steps) in the `subagents/` package (#754)

### Changed

- refactor: rename `TaskHandler.skills` → `skills_registry` and `UseSkillTool` param `skills` → `skills_registry` — consistent with the `_registry` suffix convention for dict-keyed stores; updates `examples/ch06.ipynb` and affected `more-examples/ch06/` notebooks (#758)
- refactor: rename `UseSubAgentTool` constructor param `subagents` → `subagents_registry`; rename stored attribute to `_subagents_registry` — consistent with the `_registry` suffix convention for dict-keyed stores
- refactor: rename `LLMAgent.subagents` attribute → `subagents_registry` — consistent with `tools_registry` naming convention (#756)
- fix: `TaskHandler` parameterized as `asyncio.Future[TaskResult]` — `await agent.run(task)` now resolves to `TaskResult` rather than `Any` (#755)
- feat(ch04-retro): concurrent tool execution in `run_step` via `asyncio.gather` — async tools run concurrently; sync tools wrapped in `asyncio.to_thread`; result ordering preserved (#751)

## [0.0.21] - 2026-07-23

### Added

- feat: add `json_prompt_mode` flag to `OllamaLLM` — prompt-level JSON coercion for structured output, working around cloud models that ignore the Ollama `format` parameter; not covered in the book (#735)

## [0.0.20] - 2026-07-13

### Added

- feat: add `LLMAgent.run_supervised_with_skill()` — combines skill-activation framing with caller-controlled stepwise execution; returns a `SupervisedTaskHandler` ready for `get_next_step()` / `run_step()` (#719)
- feat: `SupervisedTaskHandler.complete()` raises `TaskHandlerError` at runtime when passed a non-`TaskResult` argument (#694)
- feat: add `LLMAgent.run_supervised()` and `LLMAgent.SupervisedTaskHandler` — human-driven stepwise execution; caller controls cadence via `get_next_step()` / `run_step()` and finalises with `complete()`, `reject()`, or `abort()` (#693)
- feat: introduce `RejectedTaskResult` data structure; `get_next_step` accepts `TaskStepResult | RejectedTaskResult | None` and dispatches by type — rejection routes deterministically to a new `TaskStep` without consulting the LLM; `_process_loop` captures raw `failed_result_content` + `feedback`; rejection template now includes `<proposed-result>` alongside `<human-correction>`; `HumanInputTool` styled with yellow `Panel` (#691)
- refactor: adopt `rich.prompt.Prompt` in `HumanInputTool`; add optional `choices` parameter for constrained input (#689)
- feat: implement end-of-loop human approval gate in `_process_loop` — adds `with_approval` param to `LLMAgent.run()`, `TaskHandler.request_approval()`, `TaskHandler._prompt_for_approval()`, `ApprovalResult` data structure, three approval template keys, and `rich>=13.9.0` dependency (#688)
- feat: implement HumanInputTool (#685)

### Changed

- fix: `KeyboardInterrupt` in `request_approval()` now auto-approves (consistent with `EOFError`) instead of rejecting (#713)
- refactor: remove `approval_prompt` and `approval_rationale_prompt` from `LLMAgentTemplates` — human-facing strings rendered by `rich`, not LLM prompts; hardcoded directly in `_prompt_for_approval()`; `TaskResult` now passed directly instead of its content string (#711)
- refactor: move `_prompt_for_approval` inside `request_approval()` as a local function; it was only ever called from there via `asyncio.to_thread` (#709)
- fix: guard `HumanInputTool.__call__()` against empty or absent `prompt` — returns an error `ToolCallResult` early; `"required"` in the JSON schema guarantees the key is present but not non-empty (#706)
- fix: add `from_scratch__` prefix to `HumanInputTool.name` to match the naming convention of the other default tools (#704)

## [0.0.19] - 2026-06-23

### Added

- feat: add `qdrant_point_to_episode()` to `memory_stores/qdrant/utils.py` — inverse of `episode_to_qdrant_point_struct()`; accepts `models.Record | models.ScoredPoint`; raises `QdrantPointPayloadMissingError` when payload is `None` or `QdrantEpisodeJsonMissingError` when `episode_json` key is absent (#643)
- feat: add `memory_stores/qdrant/errors.py` with `QdrantMemoryStoreError`, `QdrantPointPayloadError`, `QdrantPointPayloadMissingError`, `QdrantEpisodeJsonMissingError` (#643)

### Changed

- feat: rename BaseMemoryStore.search() to recall() (#661)
- feat: strengthen `DEFAULT_MEMORIES_BLOCK` template in `agent/templates/defaults.py` — adds `<warning>` wrapper and explicit instruction "if a past episode covers the same task, use its result directly unless instructed otherwise" (#660)
- feat: `TaskHandler.run_step()` appends recalled memories to the system message before the skills catalog — memories are injected at `agent/llm_agent.py` after the rollout block is composed, ensuring they appear in every step's system prompt (#660)
- fix: Memory.record() works on a deep copy of Episode (#650)
- chore: use TypeAlias for MetadataFn in memory.py (#647)
- refactor: `_read_recent()` uses `scroll(order_by=OrderBy(completed_at, DESC), limit=n)` — eliminates the `count()` round-trip and Python-side sort; float payload index on `completed_at` created unconditionally in `_ensure_collection()` (new and pre-existing collections) for server-mode compatibility (#643)
- nit: rename JSONMemoryStore._rewrite() to_rewrite_jsonl() (#642)
- refactor: migrate `QdrantMemoryStore` to `AsyncQdrantClient`; collection creation moved to lazy `_ensure_collection()` with `_collection_ready` flag (#638)
- nit: rename `_collection` to `_collection_name` in `QdrantMemoryStore` (#637)
- feat: add `MaxResultsExceededWarning`; `BaseMemoryStore.search()` emits it when `_search` or `_read_recent` returns more results than `max_results` (#632)
- refactor: make _read_recent and _search internal; dispatch in BaseMemoryStore.search() (#630)
- refactor: remove key from BaseMemoryStore interface; move key_fn to QdrantMemoryStore (#629)
- refactor: replace `EpisodeAttr` Literal and `include` param with `exclude: set[str] | None` in `Episode.format()`; fields iterated from `Episode.model_fields` so new fields appear automatically; `QdrantMemoryStore` migrates to `DEFAULT_EPISODE_EXCLUDE`; `error` field is now included in embeddings (#623)
- feat: introduce FormatMode enum for Episode.format() mode param (#620)
- feat: `Episode._format_concat` now prefixes each value with its field label (e.g. `instruction: ...`, `result: ...`); metadata entries use their key as label (#616)
- feat: add delete() and update() to BaseMemoryStore (#609)

## [0.0.18] - 2026-06-03

### Added

- feat: add `RecordMemoryError` to error hierarchy (`TaskHandlerError` subclass) (#601)
- feat: add `TaskHandler.record_memory(result, error)` — builds and persists an `Episode` before resolving the Future, so `await agent.run(task)` returns only after memory is written (#601)
- feat: add `Episode.error: Exception | None` field; `Episode.result` is now optional (#601)
- feat: add `template` param to `reflective_memory()` for custom reflection prompts (#600)
- feat: add `Memory.summary()` delegating to `store.summary()` (#595)
- feat: add `memory/recipes.py` with `recency_memory()`, `similarity_memory()`, `reflective_memory()` factory functions (#593)
- feat: `Memory.key_fn` is now optional, defaulting to `lambda ep: ep.task.instruction` (#593)
- feat: add `recall_mode` (`RecallMode` enum) to `BaseMemoryStore` — `RecallMode.RECENT` delegates `search()` to `read_recent()`; `RecallMode.SEARCH` performs similarity lookup (#590)
- feat: add `RecallMode(str, Enum)` to `data_structures.memory` (#590)
- feat: add `id_` UUID field to `Episode` (#588)

### Changed

- refactor: remove `BaseMemory` ABC and legacy strategy classes (`RecencyMemory`, `SimilarityMemory`, `ReflectiveMemory`); `LLMAgent` and `LLMAgentBuilder` now accept `list[Memory]` directly (#602)
- refactor: move `BaseMemoryStore` to `base/memory_store.py`; `base/memory.py` now contains only `BaseMemory` (#587)
- refactor: move store implementations into new `memory_stores/` package — `json.py`, `qdrant/store.py`, `qdrant/utils.py` (#587)

- refactor: introduce `Memory` concrete class with `key_fn` + `metadata_fns`; replaces `BaseMemory` hierarchy (#586)
- refactor: `Episode.additional_data` renamed to `metadata` (`dict[str, str]`, non-optional, default `{}`) (#586)
- refactor: `BaseMemoryStore.write()` `embedded_text` param renamed to `key` (#586)
- refactor: `BaseMemoryStore.search()` `k` param removed; stores use `self.max_results` set at construction (#586)
- refactor: `BaseMemoryStore` gains `max_results: int = 5` init param (#586)

## [0.0.17] - 2026-05-23

### Changed

- refactor: `BaseMemoryStore.write()` accepts `embedded_text: str | None` so memory strategies own embedding text (#562)
- refactor: `episode_to_qdrant_point_struct()` takes pre-formatted `text: str`; qdrant params keyword-only (#562)
- refactor: add `DEFAULT_EPISODE_INCLUDE` to `QdrantMemoryStore`; remove init-level format params (#562)
- refactor: add `episode_to_qdrant_point_struct()` converter in `qdrant_utils.py` (#559)
- chore: migrate `QdrantMemoryStore` off deprecated `add` and `query` methods (#557)
- fix: update `recency_memory.ipynb` summary output cells to show delegated format (#556)
- refactor: `JSONMemoryStore` now takes `dir` + `filename` params instead of a single `path` (#547)

### Added

- feat: implement ReflectiveMemory in memory/reflective.py (#561)
- feat: implement `ReflectiveMemory` in `memory/reflective.py` (#527)
- feat: add `Episode.additional_data` field and `Episode.format(mode, include)` with `EpisodeAttr` Literal type (#562)
- feat: add `tqdm` to `notebooks` optional extra for async progress bars (#559)
- bonus-example: `more-examples/ch07/similarity_memory.ipynb` — SimilarityMemory + QdrantMemoryStore with REST Countries API (#554)
- feat: implement `SimilarityMemory` and add `summary()` to `BaseMemoryStore`, `JSONMemoryStore`, and `QdrantMemoryStore` (#550)
- feat: implement QdrantMemoryStore (#548)
- feat: add count() to store (#545)
- feat: implement `RecencyMemory` in `memory/recency.py` (#543)
- feat: implement `JSONMemoryStore` in `memory/json_store.py` (#542)
- feat: add `with_memory()` and `with_memories()` to `LLMAgentBuilder` (#541)
- feat: wire memory recall and record into `LLMAgent` and `TaskHandler`
- feat: add `BaseMemory` and `BaseMemoryStore` abstract base classes (#539)
- feat: add `Episode` data structure to `data_structures.memory` (#535)

## [0.0.16] - 2026-05-10

### Added

- feat: add `code` and `cwd` parameters to `PythonInterpreterTool` (#490)
- feat: add `stdin` parameter to `PythonInterpreterTool` (#487)

### Changed

- refactor: rename rollout contribution method, templates, and local vars (#502)
- refactor: rip out disable_model_invocation from LLMAgent (#456)
- refactor: outsource SKILL_SUBDIR to skills/constants (#453)
- Refactor _SKILL_SUBDIRS to use .agents/skills only (#452)
- refactor: rename info attr to frontmatter (#450)
- refactor move disable model invocation from skillinfo to skill (#448)
- refactor: rename info attr to frontmatter (#450)

## [0.0.15] - 2026-03-30

### Added

- feat: add run _with_skill() for user explicit skill activation (#441)
- refactor: replace include_default_tools with TOOLS_FOR_SKILL_RESOURCES (#440)
- feat: add ReadFileTool as default tool with opt-out (#436)
- feat: implement UseSkillTool and Skill.resources (#434)
- feat: handle `disable-model-invocation` flag and shadowing warnings (#429)
- feat: inject skills catalog into `TaskHandler` system prompt (#423)
- feat: add `skills_scopes` to `LLMAgent` and skill discovery to `TaskHandler` (#424)
- refactor: introduce `SkillScope` enum and `get_skills_path()` utility (#422)
- feat: implement `Skill.read_body()` (#419)
- feat: implement `Skill.catalog()` (#418)
- feat: implement validate_skill_dir() (#417)
- feat: skills data structures, errors and skill construct (#412)

### Removed

- chore: remove `SkillInfo.from_skill_md()` (#420)

### Changed

- fix: add clean up of session_ready_task (#378)

## [0.0.14] - 2026-02-22

### Changed

- fix: MCPToolProvider.session() fails silently (#376)
- refactor: use prev result content if final result LLMAgent.get_next_step() (#375)
- feat: add headers params for streamable http (#369)
- fix: outdated naming convetion for tools MCPTool.__call__() (#359)
- refactor: simplify MCPToolProvider session initialization (#353)
- refactor: Use persistent sessions for MCPProviders (#338)
- refactor: use same MCP tool namespacing as Claude Code (#337)

## [0.0.13] - 2026-01-24

### Added

- feat: Add LLMAgentBuilder (#329)
- feat: implement MCPTool and unit tests (#328)
- feat: MCPToolProvider and start of MCPTool (#326)

### Changed

- fix: use same error handling as simple function tool for PydanticFunctionTool (#310)
- fix: OpenAILLM.continue_chat_with_tool_results() (#304)
- fix: pass kwargs to client construction for OpenAILLM (#301)

## [0.0.12] - 2025-12-20

### Added

- feat: bonus material add OpenAILLM (#296)
- feat: add optional notebook-utils (#290)

### Changed

- feat: set_dataframe_display_options to notebook_utils api + docker adds notebook-utils extra (#291)
- feat!: no think in ollama llm structured output (#285)
- feat!: add think param to OllamaLLM (#284)
- refactor: rollouts as monologue (#280)
- fix: better default prompts and handle tool calls in final content (#279)

## [0.0.11] - 2025-11-26

### Added

- Add string representations of Task and TaskStep (#248)
- feat: Add tools param to continue_chat_with_tool_results for BaseLLM and OllamaLLM (#215)

### Changed

- refactor!: Remove SkipJsonSchema from id_ annotation for TaskStep (#259)
- refactor!: rip out TaskHandlerTemplates (#250)
- refactor!: move task_handler_templates up to __init__() (#249)
- refactor: make get_tool_json_schema() internal (#207)
- Remove __str__() impl for CompleteResult (#204)

## [0.0.10] - 2025-09-18

### Added

- Add LLM type alias for BaseLLM to match Tool alias (#132)
- Add Tool type alias for BaseTool | AsyncBaseTool (#131)
- Add host param to OllamaLLM construction to properly connect the internal AsyncClient to it. (#125)
- [Feature] Add id_to ToolCall and tool_call_id to ToolCallResult (#119)

### Changed

- [feat] More specific error handling with simple function tools (#184)
- refactor: Store custom desc in _desc for SimpleFunctionTool and AsyncSimpleFunctionTool. (#181)
- Remove return_history param in OllamaLLM.chat() (#126)
- Rename continue_conversation_with_tool_results to continue_chat_with_tool_results (#123)
- Removed `tool_call: ToolCall` attr from `ToolCallResult` (#119)

## [0.0.9] - 2025-08-09

### Changed

- Renamed a few required keys in `TaskHandlerTemplates` (#117)
- [docs] Book version of hailstone.ipynb (#111)
- [docs] Store previous runs in a separate section in `hailstone.ipynb` (#110)

### Added

- [Feature] Add LLMAgentTemplates and add as an attribute to LLMAgent (#117)
- [docs] Add Qwen2.5-72b run to hailstone.ipynb (#108)
- [docs] Add trajectory evaluation hailstone.ipynb (#106)
- [docs] Add eval report for evaluation of final result outcomes (#105)

## [0.0.8] - 2025-08-02

### Added

- Add `TaskHandler.step_counter` (#103)
- [docs] Add simple benchmark and llm as judge for `hailstone.ipynb` (#102)

### Changed

- Add task demarcation in `TaskHandler.rollout` and better tool call requests formats (#100)
- Add `max_msg_length` for log formatter (#99)
- Improved `TaskHandler.rollout` formatting (#96)
- Remove `with_task_id()` from `TaskStep` and `TaskResult` (#95)

## [0.0.7] - 2025-07-29

### Added

- Add `max_steps` to `LLMAgent.run` and set handler result to `MaxStepsReachedError` if reached (#91)

### Changed

- Remove TaskHandlerResult and use TaskResult directly (#93)
- Improve `NextStepDecision` to allow for only one next_step or task_result (#88)

## [0.0.6] - 2025-07-27

### Added

- Add templates for `_rollout_contribution_from_single_run_step` (#81)
- Add `with_task_id()` to `TaskResult` and `TaskStep` (#77)
- Add `SkipJsonSchema` annotation to `id_` for `TaskStep` (#77)

### Changed

- Update `BaseLLM.chat` and `BaseLLM.continue_conversation_with_tool_call_results` for better consistency (#84)
- Refactor: Change LLMAgent.run helper method _run name to_process_loop (#83)
- Remove TaskHandler._lock since we actually don't need it (#79)
- [Fix] Move check for previous_step_result at top of method (#76)
- Rename `llm_agents_from_scratch.agent.core` to `llm_agents_from_scratch.agent.llm_agent` (#74)

## [0.0.5] - 2025-07-24

### Changed

- Nest `TaskHandler` within `LLMAgent` (#72)
- Remove error from TaskResult and rename GetNextStep to NextStepDecision (#69)

### Added

- Add `__str__` to `TaskStepResult` (#70)
- Add ids to Task, TaskStep, and results (#67)

## [0.0.4] - 2025-07-23

### Added

- Add `tool_registry` to `LLMAgent` and raise `LLMAgentError` for duplicated tools (#65)
- Add classmethod `ChatMessage.from_tool_call_result` (#61)

### Changed

- [Fix] `LLMAgent.tools` should be list of `BaseTool | AsyncBaseTool` (#64)
- Fix: `AsyncPydanticFunctionTool` should inherit from `AsyncBaseTool` (#63)
- Use `param.kind` in instrospection for `function_signature_to_json_schema` (#62)
- Removed `llm_agents_from_scratch.llms.ollama.utils.tool_call_result_to_chat_message` (#61)

## [0.0.3] - 2025-07-10

### Changed

- Rename `llm_agents_from_scratch.core` to `llm_agents_from_scratch.agent` (#55)
- Revised `TaskHandler.get_next_step()` to return `TaskStep | TaskResult` (#54)
- Fixed bug in `OllamaLLM.chat()` where chat history was coming after user message (#51)
- Fixed bug in `TaskHandler.run_step()` where tool names were passed to `llm.chat()` (#46)

### Added

- Add `~agent.templates` module and add `TaskHandler.templates` attribute (#55)
- Add `enable_console_logging` and `disable_console_logging` to not stream logs as a library by default (#54)
- Add first working cookbook for a simple `LLMAgent` and task (#54)
- Add `data_structures.task_handler.GetNextStep` (#54)
- Add `logger.set_log_level()` and logger attribute to `TaskHandler` (#51)
- Added library logger `llm_agents_from_scratch.logger` (#50)
- Remove `OllamaLLM` from root import -- too slow! (#45)
- `OllamaLLM` and `.tools` to root import (#44)

## [0.0.2] - 2025-07-05

### Changed

- Update `TaskHandler.run_step()` to work with updated `continue_conversation_with_tool_results` (#39)
- Update return type of `continue_conversation_with_tool_results` to `list[ChatMessage]` (#38)

### Deleted

- Delete `llms.ollama.utils.tool_call_result_to_ollama_message` (#38)

### Added

- Add `llms.ollama.utils.tool_call_result_to_chat_message` (#38)
- First implementation of `TaskHandler.run_step()` (#35)
- Implement `TaskHandler.get_next_step()` (#33)
- Add `BaseLLM.structured_output()` and impl for `OllamaLLM` (#34)
- Add `AsyncPydanticFunctionTool` (#30)
- Add `PydanticFunctionTool` (#28)

## [0.0.1] - 2025-07-01

### Added

- Add `AsyncSimpleFunctionTool` (#20)
- Rename `FunctionTool` to `SimpleFunctionTool` (#19)
- Implement `__call__` for `FunctionTool` (#18)
- Add simple function tool that allows for passing as an LLM tool (#16)
- Add tools to `OllamaLLM.chat` request and required utils (#14)
- Add initial implementation of `OllamaLLM` (#11)
- Add implementation of `base.tool.BaseTool` and relevant data structures (#12)
- Add `tools` to `LLM.chat` and update relevant data structures (#8)
- Add scaffolding for `TaskHandler` (#6)
- Add `LLMAgent` and associated data structures (#6)
