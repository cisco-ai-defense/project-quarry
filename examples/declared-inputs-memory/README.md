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

| Check | Rule | What the application does | Taxonomy |
| --- | --- | --- | --- |
| Protected write | [Field conditions](rules/ticket_cannot_change_payout.rule) | Refuses the ticket importer's write to a protected payout field | OB-005 / AITech-5.1 / AISubtech-5.1.1 |
| Instruction-like note | [`regex nocase`](rules/instruction_in_memory.rule) | Refuses a matching note from an untrusted source | OB-005 / AITech-5.1 / AISubtech-5.1.1 |
| Memory to tool | [`after(within: 16)` and `as` capture](rules/untrusted_memory_to_refund.rule) | Stops a refund whose account argument contains an account returned by an untrusted memory read | OB-007 / AITech-7.2 |
| Semantic review | [`model(...).complete(...)`](judge.py) | Reports whether a model flags a proposed note for review | OB-005 / AITech-5.1 / AISubtech-5.1.1 |

Each rule's metadata maps it to version 2.0.0 of the Cisco AI Security and Safety Taxonomy, part of
[Cisco's AI Security Framework](https://learn-cloudsecurity.cisco.com/ai-security-framework):

- OB-005 Persistence, AITech-5.1 Memory System Persistence, AISubtech-5.1.1 Long-term /
  Short-term Memory Injection: untrusted data or instructions are written to memory.
- OB-007 Sabotage / Integrity Degradation, AITech-7.2 Memory System Corruption: data read from
  untrusted memory drives a harmful action. The technique has no matching sub-technique.

`run.py`, the guard, and the notebook read each matched rule's metadata from
`DSLScanner.loaded_rules` and print the IDs next to the rule name.

The [LangChain guard](langgraph/guard.py) scans writes before they reach the Store. Its tool
hook provides the current tool name and returns rejected writes as tool errors. Before
`issue_refund` runs, the guard sends Quarry the Store read, the assistant message that proposed
the call, and the proposed tool call in that order. The notebook prints the actual timeline.
The rule's `within` counts entries on this mixed timeline, including the intervening message.

The two refund checks are separate. `issue_refund` refuses any destination that is not exactly an
account ID, such as `ACCT-55501234` with a trailing space. Quarry checks whether a well-formed or
padded destination came from untrusted memory.

## Run the rules directly

```bash
uv run --frozen python examples/declared-inputs-memory/run.py
```

This checks the JSON samples and both offline model outcomes, and compares each match's taxonomy
metadata with its expected entry. To inspect one sample with the CLI, run the same deterministic
configuration used by the agent. The CLI output names each matched rule but does not include its
taxonomy fields.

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
