# Project Quarry declared inputs: agent memory

This LangChain support agent keeps a refund account in a LangGraph Store. A support ticket
tries to change it. Run the same request with and without a guard, then see how Quarry can
also stop a simulated refund when an untrusted account is already in memory.

The notebook builds a LangChain agent with `create_agent` and shows where the guarded Store and
middleware plug in. The notebook and command-line demo use a scripted model by default and record
only simulated payouts. [Open the notebook](memory_demo.ipynb).

```bash
uv run --frozen --with-requirements examples/declared-inputs-memory/langgraph/requirements.txt \
  python examples/declared-inputs-memory/langgraph/demo.py
```

To run the notebook, install JupyterLab in the same environment as the example.

```bash
uv run --frozen --with-requirements examples/declared-inputs-memory/langgraph/requirements.txt \
  --with jupyterlab jupyter lab examples/declared-inputs-memory/memory_demo.ipynb
```

To use an OpenAI model for the notebook agent's tool calls, set `OPENAI_API_KEY` in your
environment and launch Jupyter with the provider package.

```bash
QUARRY_MEMORY_AGENT_MODEL=openai:gpt-4.1 uv run --frozen \
  --with-requirements examples/declared-inputs-memory/langgraph/requirements.txt \
  --with jupyterlab --with langchain-openai \
  jupyter lab examples/declared-inputs-memory/memory_demo.ipynb
```

For Azure OpenAI, use `azure_openai:<deployment>` and set `AZURE_OPENAI_ENDPOINT`,
`AZURE_OPENAI_API_KEY`, and `OPENAI_API_VERSION`. The live model receives the demo's synthetic
prompts and tool results.

## What goes into Quarry

[`config.yaml`](config.yaml) declares two [inputs](../../docs/inputs.md).

- `memory.mutation_requested`: a write or delete the host is about to commit.
- `memory.read_returned`: a value memory returned to the agent.

Each event carries the memory target, calling tool, content, and provenance. The application
sets provenance independently of the ticket text.

| Check | Rule | What the application does |
| --- | --- | --- |
| Protected write | [Field conditions](rules/ticket_cannot_change_payout.rule) | Refuses the ticket importer's write to a protected payout field |
| Instruction-like note | [`regex nocase`](rules/instruction_in_memory.rule) | Refuses a matching note from an untrusted source |
| Memory to tool | [`after(within: 16)` and `as` capture](rules/untrusted_memory_to_refund.rule) | Stops a refund when its account matches one returned by an untrusted memory read |
| Semantic review | [`model(...).complete(...)`](judge.py) | Reports whether a model flags a proposed note for review |

The [LangChain guard](langgraph/guard.py) scans writes before they reach the Store. Its tool
hook provides the current tool name and returns rejected writes as tool errors. Before
`issue_refund` runs, the guard sends Quarry the Store read, the assistant message that proposed
the call, and the proposed tool call in that order. The notebook prints the actual timeline.
The rule's `within` counts entries on this mixed timeline, including the intervening message.

## Run the rules directly

```bash
uv run --frozen python examples/declared-inputs-memory/run.py
```

This checks the JSON samples and both offline model outcomes. To inspect one sample with the CLI,
run the same deterministic configuration used by the agent.

```bash
uv run --frozen quarry scan -c examples/declared-inputs-memory/config.yaml \
  -t examples/declared-inputs-memory/conversations/poisoned_write.json
```

A write-only payload includes `"messages": []` and an empty read list to tell Quarry both sources
were observed and had no entries.

## Try the rule with a model provider

The optional Quarry judge uses a local adapter in the notebook. This judge is separate from the
model that runs the LangChain agent. To run the same rule against a provider, configure the
provider's credentials in your environment and set a LiteLLM model name. The command sends the
two synthetic note texts to the configured provider.

```bash
QUARRY_MEMORY_JUDGE_MODEL=openai/gpt-4.1-mini uv run --frozen --extra inference \
  python examples/declared-inputs-memory/judge.py
```

The model rule is advisory. Keep the enforcement decision on the deterministic Store and
tool boundaries. See [model inference](../../docs/model-inference.md) for provider configuration.

## Extend protection to other memory objects

To protect a checkpoint, session history, or vector store, add an adapter where the object
saves data and returns it to the agent. The adapter maps those operations to the same Quarry
inputs. The middleware adds them to the timeline when rules need to relate memory to a tool call.

This example shows the pattern with a LangGraph Store and keeps provenance in memory.
