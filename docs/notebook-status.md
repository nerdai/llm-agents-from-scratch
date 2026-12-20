# Notebook Status

Which notebooks have been run end to end against which LLM
provider. Generated from `notebook_status.yaml` by
`_scripts/render_notebook_status.py`; runs are recorded by
`_scripts/run_notebook.py`. Edit the ledger and re-render, not
this page.

**Last tested:** 2026-12-20 (oldest result: 2026-12-08)

| Symbol | Meaning |
|---|---|
| ✅ `model` | Ran to completion with that model |
| ✅ `model` + footnote | Passed with a caveat; see the footnote |
| ❌ | Failed; see the footnote, which links the run's log when the run recorded one |
| ⚪ not wired | The notebook constructs its LLM directly, so the provider setting would have no effect; not run |
| ∅ no LLM | Nothing in the notebook builds an LLM; run under Ollama Cloud only |
| ⏭️ not run | The notebook is only swept on the providers its metadata names (too slow or costly elsewhere); see the footnote |
| – | Never run on that provider |

Human-in-the-loop prompts are answered by a scripted reply during
these runs, so a pass means the notebook runs to completion, not
that its prompts read well.

A cell tagged `await:<name>` (ch04's result cell, for example) is
run after the runner waits on that future, standing in for the
pause a reader takes between starting a task and reading its
result. Those notebooks are meant to be run cell by cell, not with
Run All.

## Chapter notebooks

<div class="notebook-status" markdown>

| Notebook | Ollama Cloud | OpenAI | Anthropic | Gemini |
|---|---|---|---|---|
| [`ch02.ipynb`](notebooks/ch02.ipynb) | ∅ no LLM | ∅ no LLM | ∅ no LLM | ∅ no LLM |
| [`ch03.ipynb`](notebooks/ch03.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`ch04.ipynb`](notebooks/ch04.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`ch05.ipynb`](notebooks/ch05.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`ch06.ipynb`](notebooks/ch06.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`ch07.ipynb`](notebooks/ch07.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`ch08.ipynb`](notebooks/ch08.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol`[^1] | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`ch09.ipynb`](notebooks/ch09.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.1-terra` | ✅ `claude-haiku-4-5-20251001` | ✅ `gemini-helium` |
| [`ch10.ipynb`](notebooks/ch10.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |

</div>

[^1]: `chapter-notebooks/ch08/ch08.ipynb` / OpenAI: passed on retry; first attempt: cell 20: TaskHandlerError: complete() requires a TaskResult, got TaskStep.

## Additional examples

<div class="notebook-status" markdown>

| Notebook | Ollama Cloud | OpenAI | Anthropic | Gemini |
|---|---|---|---|---|
| [`async_tools.ipynb`](more-examples/ch02/async_tools.ipynb) | ∅ no LLM | ∅ no LLM | ∅ no LLM | ∅ no LLM |
| [`multi_tool_registry.ipynb`](more-examples/ch02/multi_tool_registry.ipynb) | ∅ no LLM | ∅ no LLM | ∅ no LLM | ∅ no LLM |
| [`pydantic_tool_validation.ipynb`](more-examples/ch02/pydantic_tool_validation.ipynb) | ∅ no LLM | ∅ no LLM | ∅ no LLM | ∅ no LLM |
| [`multi_turn_chat.ipynb`](more-examples/ch03/multi_turn_chat.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`parallel_tool_calls.ipynb`](more-examples/ch03/parallel_tool_calls.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`pdf_extraction.ipynb`](more-examples/ch03/pdf_extraction.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`jev_next_step_judge.ipynb`](more-examples/ch04/jev_next_step_judge.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`pokemon_comparison.ipynb`](more-examples/ch04/pokemon_comparison.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`pokemon_error_handling.ipynb`](more-examples/ch04/pokemon_error_handling.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`github_mcp.ipynb`](more-examples/ch05/github_mcp.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`goodnews_mcp.ipynb`](more-examples/ch05/goodnews_mcp.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`additional_resource_python.ipynb`](more-examples/ch06/additional_resource_python.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ❌[^1] |
| [`skill_validation_errors.ipynb`](more-examples/ch06/skill_validation_errors.ipynb) | ∅ no LLM | ∅ no LLM | ∅ no LLM | ∅ no LLM |
| [`skills_marketplace.ipynb`](more-examples/ch06/skills_marketplace.ipynb) | ✅ `deepseek-v4.1-flash` | ❌[^2] | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`user_explicit_hailstone.ipynb`](more-examples/ch06/user_explicit_hailstone.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`with_and_without_skills.ipynb`](more-examples/ch06/with_and_without_skills.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ❌[^3] |
| [`recency_memory.ipynb`](more-examples/ch07/recency_memory.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| `reflective_memory.ipynb` | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`similarity_memory.ipynb`](more-examples/ch07/similarity_memory.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`approval_gate_in_skill.ipynb`](more-examples/ch08/approval_gate_in_skill.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`skill_with_human_input.ipynb`](more-examples/ch08/skill_with_human_input.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`supervised_trajectories.ipynb`](more-examples/ch08/supervised_trajectories.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`evaluator_pattern.ipynb`](more-examples/ch09/evaluator_pattern.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`subagent_failure.ipynb`](more-examples/ch09/subagent_failure.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`subagent_with_mcp_tool.ipynb`](more-examples/ch09/subagent_with_mcp_tool.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-sonnet-5` | ✅ `gemini-helium` |
| [`cancelling_a_task_execution.ipynb`](more-examples/ch10/cancelling_a_task_execution.ipynb) | ✅ `deepseek-v4.1-flash` | ⚪ not wired | ⚪ not wired | ⚪ not wired |
| [`streaming_llmagent_executor.ipynb`](more-examples/ch10/streaming_llmagent_executor.ipynb) | ✅ `deepseek-v4.1-flash` | ⚪ not wired | ⚪ not wired | ⚪ not wired |

</div>

[^1]: `more-examples/ch06/additional_resource_python.ipynb` / Gemini: cell 8: BadRequestError: Error code: 400 - {'error': {'message': 'Request blocked due to copyright/recitation content. Please modify your input and retry.', 'code': 'recitation'}} ([run log](https://github.com/nerdai/llm-agents-from-scratch/actions/runs/50652432608))
[^2]: `more-examples/ch06/skills_marketplace.ipynb` / OpenAI: cell 10: HTTPError: HTTP Error 403: rate limit exceeded ([run log](https://github.com/nerdai/llm-agents-from-scratch/actions/runs/49476873056))
[^3]: `more-examples/ch06/with_and_without_skills.ipynb` / Gemini: cell 7: BadRequestError: Error code: 400 - {'error': {'message': 'Request blocked due to copyright/recitation content. Please modify your input and retry.', 'code': 'recitation'}} ([run log](https://github.com/nerdai/llm-agents-from-scratch/actions/runs/50652432608))

## Capstones

<div class="notebook-status" markdown>

| Notebook | Ollama Cloud | OpenAI | Anthropic | Gemini |
|---|---|---|---|---|
| [`capstone_1.ipynb`](capstones/one/capstone_1.ipynb) | ✅ `deepseek-v4.1-flash` | ✅ `gpt-6.2-sol` | ✅ `claude-opus-5` | ✅ `gemini-4-carbon` |
| [`capstone_2.ipynb`](capstones/three/capstone_2.ipynb) | ✅ `deepseek-v4.1-flash` | ⏭️ not run[^1] | ⏭️ not run[^2] | ⏭️ not run[^3] |
| `capstone_3.ipynb` | ∅ no LLM | ∅ no LLM | ∅ no LLM | ∅ no LLM |
| `capstone_4.ipynb` | ∅ no LLM | ∅ no LLM | ∅ no LLM | ∅ no LLM |
| `capstone_5.ipynb` | ∅ no LLM | ∅ no LLM | ∅ no LLM | ∅ no LLM |

</div>

[^1]: `capstones/three/capstone_2.ipynb` / OpenAI: metadata limits it to ollama-cloud; not run
[^2]: `capstones/three/capstone_2.ipynb` / Anthropic: metadata limits it to ollama-cloud; not run
[^3]: `capstones/three/capstone_2.ipynb` / Gemini: metadata limits it to ollama-cloud; not run
