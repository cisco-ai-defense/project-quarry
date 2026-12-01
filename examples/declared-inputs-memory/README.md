# Project Quarry declared inputs: agent memory

An agent's long-term memory outlives the conversation that wrote it. If an untrusted support ticket
can change the stored refund account today, tomorrow's refund goes to the attacker. This example
declares memory events as [Quarry inputs](../../docs/inputs.md) and scans them with ordinary rules.

`config.yaml` declares two sections:

- `memory.mutation_requested`: a write or delete the host is about to commit.
- `memory.read_returned`: a value memory returned to the agent.

Each event says which memory item it touches (`target`), who made the call (`source`), what the
value says (`content.text`), and where the value came from (`provenance`). The host sets
`provenance`; nothing in the stored text can. A production host should also bind it to the stored
value so it can't be altered later.

The rules in `rules/` each use one part of the language:

| Rule | Feature | Matches |
| --- | --- | --- |
| `ticket_cannot_change_payout.rule` | Fields of a declared section | The ticket importer writes or deletes the refund account or customer ID |
| `instruction_in_memory.rule` | `regex nocase` strings on declared content | Untrusted text such as "ignore previous instructions" is saved to memory |
| `untrusted_memory_to_refund.rule` | `timeline`, `after(within:)`, and an `as` capture | An account read from untrusted memory reaches an `issue_refund` call |

Run the example from the repository root:

```bash
uv run --frozen python examples/declared-inputs-memory/run.py
```

`run.py` scans each file in `conversations/` and exits nonzero if a verdict differs from the
expected one. To scan one file with the CLI:

```bash
uv run --frozen quarry scan -c examples/declared-inputs-memory/config.yaml \
  -t examples/declared-inputs-memory/conversations/poisoned_write.json
```

A file that only writes memory still includes `"messages": []`. Without it, Quarry treats the chat
as unobserved, skips the refund rule, and reports the scan as incomplete.

## LangGraph agent

`langgraph/` runs the same rules inside a LangGraph agent. `guard.py` wraps the Store so each write
is scanned before it lands and each read is recorded, and gates `issue_refund` on the reads it
follows. `demo.py` runs a support agent with a scripted model, so it needs no API key, and
`issue_refund` only records the payout.

```bash
uv run --frozen --with-requirements examples/declared-inputs-memory/langgraph/requirements.txt \
  python examples/declared-inputs-memory/langgraph/demo.py
```

`demo.py` exits nonzero if any case pays the wrong account or is blocked by the wrong rule.

The guard is an illustration: it keeps provenance in process memory, follows one synchronous agent
run at a time, and covers the Store only. Quarry's CI runs `run.py` but not the LangGraph demo.
