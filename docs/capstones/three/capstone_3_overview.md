# Capstone III: Evaluating MAS vs. Single-Agent Performance

<!-- markdownlint-disable-file MD001 MD033 MD046 -->

!!! info "About this capstone"
    This capstone is a companion resource for
    *Build a Multi-Agent System — With MCP and A2A* (Manning), for readers who
    have finished Chapters 2–10. It follows on from
    [Capstone II](index.md), which made the same comparison on a smaller
    task.

!!! abstract "What this capstone covers"
    - Building a knowledge base from 18 annual reports with a single agent
      and with a research harness: a coordinator and one subagent per report
    - An evaluation that can be reused for other extraction tasks: an answer
      key, a grounding check in code, an LLM judge, cost and a
      question-answering check
    - Replications and the standard error, to tell a real difference from
      run-to-run noise

Capstone II compared a single agent with a coordinator and subagents on a
task where both were equally accurate, and found that they differed in cost.
This capstone repeats the comparison on a task that is large enough to strain
one agent's attention.

The task is to read the annual filings (Form 10-K) of nine US airlines for
fiscal years 2024 and 2025, about 8 million characters of text, and extract
the same 14 facts from each. Every value has to come with the quote from the
filing that states it, and a value the filing doesn't state must be reported
as `null`.

| | System 1: single agent | System 2: research harness |
|---|---|---|
| Who reads the filings | the agent itself, all 18 in one rollout | one `analyst` subagent per filing, each in a fresh context |
| Tools | list filings, list sections, search a filing, read a page | analysts: the three reading tools; coordinator: list filings |
| What the agent's context holds | everything it read, for every filing | 18 dispatches and the records they returned |

All code listings are in the capstone's [notebook](capstone_3.ipynb). Launch
Jupyter from the root of the book's code:

```sh
uv sync --extra notebook-utils --extra openai
uv run --with jupyter jupyter lab
```

Then open `capstones/three/capstone_3.ipynb`.

## The corpus and the answer key

The notebook downloads one prepared archive instead of calling the SEC's
EDGAR system: the text of each filing, split into its numbered sections, and
the answer key. The archive is fetched once, checked against its SHA-256 and
cached under `~/.cache/llm-agents-from-scratch`.

The 14 fields fall into three tiers, by how hard they are to find:

- **Labelled figures,** such as revenue and net income, sit in a financial
  statement under a standard label.
- **Cover-page facts,** such as the state of incorporation, come from the
  filing's cover page.
- **Narrative facts,** such as the number of employees or aircraft, are
  stated somewhere in the running text, in each company's own words. Their
  expected values were read by hand.

Of the 252 fields, 250 are graded.

## How the two systems are evaluated

1. **Accuracy,** checked in code against the answer key.
2. **A grounding check,** also in code and with no answer key: does each
   quote appear in the filing, and does it contain the value?
3. **An LLM judge,** which reads each record with its quotes and never sees
   the filing or the answer key.
4. **Cost:** wall time, steps, rollout size and the prompt characters sent
   to the LLM.
5. **A question-answering check:** a third agent answers eight questions
   from the knowledge base each system built.

None of these depends on airlines or on annual reports. The judge's rubric
describes the result and not how a system went about the task, so it applies
unchanged to both systems.

## Running it on a cloud model

A full run takes about an hour and a half of LLM time and a large share of a
flat plan's usage limits. In the recording, one pass used about a quarter of
an Ollama Cloud plan's weekly allowance, and had to wait for the plan's
five-hour window to reset part of the way through. To try the notebook
cheaply, lower `NUM_REPLICATIONS`.

For that reason the notebook's metadata keeps it out of the weekly
notebook-status sweep.

## Results

The recorded run uses `deepseek-v4.1-flash` on Ollama Cloud, with five
replications per system on all 18 filings. These are averages over the
replications:

| | Single agent | Research harness | Ratio |
|---|---|---|---|
| Correct fields (of 250) | 244.8 | 247.4 | 1.01 |
| Narrative fields correct (of 88) | 82.8 | 85.4 | 1.03 |
| Wrongly reported as not stated | 3.8 | 0.6 | 0.16 |
| Wall time (s) | 402 | 301 | 0.75 |
| Steps | 73 | 6 | 0.08 |
| Rollout (chars) | 1.16M | 116K | 0.10 |
| Prompt (chars) | 120.7M | 34.1M | 0.28 |

- **The harness is slightly more accurate, and the difference is not
  noise.** The gap of 2.6 fields is 3.4 standard errors wide. It is also
  small, about one percentage point, and all of it is in the narrative
  fields. Both systems were perfect on the other two tiers.
- **The harness helps with attention, not with reading.** Most of the
  single agent's errors were fields it reported as not stated. It missed
  one airline's union share in every run, and the harness missed it once in
  ten tries. But one fleet count was wrong in nearly every run of both
  systems: the filing gives a mainline total and a regional total and no
  combined one. The harness also made a few mistakes the single agent never
  did.
- **Neither check can be trusted alone.** The judge flagged 16 of the 17
  wrong values and 168 correct ones. The grounding check flagged 15 of the
  17 and 55 correct ones. Neither sees a field wrongly reported as not
  stated.
- **Fewer prompt characters did not mean a smaller bill.** The harness sent
  under a third of the prompt characters and finished sooner, yet its five
  runs used nearly twice as much of the plan's usage allowance as the single
  agent's. The meter counts characters sent. It does not count the number of
  calls or the text the LLM writes, and the harness makes many more, smaller
  calls.
- **The knowledge bases are usable.** Both systems' knowledge bases answered
  7 or 8 of the 8 questions correctly in every run.

This is one model on one task, and the task splits cleanly by filing, which
suits analysts that work alone. A task whose parts depend on each other could
come out the other way. Your numbers will vary with the model and from run to
run.
