# Project Quarry: Testing

Create a development environment and run the public checks:

```bash
uv sync --frozen --group dev --extra inference
make ci
```

Focused commands include:

```bash
uv run --frozen --extra inference pytest tests/engine
uv run --frozen --extra inference pytest tests/language
uv run --frozen --extra inference python scripts/e2e_signature_test.py
uv run --frozen --extra inference python examples/model-inference/run.py
uv run --frozen --extra inference python examples/parameters/run.py
```

To check rules without reading a target conversation, run
`quarry scan -c config.yaml -t ignored.json --validate-only`. The command prints
performance and detection-quality warnings. It exits `0` with no warnings or
only medium detection-quality advisories, `1` for a performance warning or a
high detection-quality warning, and `2` if rules cannot load.

The engine tests compare compiled verdicts with the frozen legacy corpus and direct semantic properties. Language tests regenerate the machine-readable catalog, Markdown reference, and packaged examples. Add a matching and a clean synthetic conversation for each new public example. Add parser, compiler, safety, and invalid-input checks for a language change.

Check for existing coverage before adding a case. Give each distinct failure signal and boundary an individual case. Combine signals when testing precedence, attribution, or behavior that depends on their interaction. Use synthetic conversations and local adapters in public tests.

Before a release, run `make build`, install the wheel and source distribution outside the checkout, run `pip check`, import `quarry`, invoke `quarry --help`, and scan a local example. CI runs pytest with two workers and runs the package smoke checks on every supported Python version. The quality job runs the deterministic example corpus once on Python 3.11. Provider tests use local adapters or a loopback HTTP server.

The test matrix runs the full suite on Ubuntu and Windows with Python 3.11, 3.12, and
3.13. Both platforms use the reviewed dependency lock and the same test selection.
Windows steps use PowerShell, following the
[GitHub Actions shell configuration](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#jobsjob_idstepsshell).
Each job reports its platform-specific failures and skips in its own test log.
The Ubuntu quality job runs deterministic examples. Ubuntu test jobs also validate
the bundled rule packs on pushes to `main`.

The [generated language reference](../quarry/language/reference.md) is built from runtime annotations and must stay in sync with the code. Run `make language-generate` after changing its source metadata, then review the resulting diff.
