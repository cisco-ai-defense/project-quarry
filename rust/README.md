# Quarry Rust engine and CLI

This workspace implements the Quarry rule compiler and scanner in Rust and
provides a standalone command-line interface.

From the repository root, run:

```sh
cd rust/native/rust
cargo test --workspace --locked
cargo run --locked -p quarry-cli -- --help
```

Run the CLI through Cargo to select the Rust binary in this checkout. The
Rust CLI reads YAML configurations with `config_version: 3`. Use
`cargo run --locked -p quarry-cli -- check --config path/to/config.yaml`
to check a configuration and its rules.
