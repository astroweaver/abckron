# Templates of `abckron init`

- `config_template.toml`: annotated configuration with every key (ABC-Kron v4.0 for a new field).
  `tests/test_pipeline.py` checks that it lists every key and loads.
- `local_template.toml`: the machine-local paths file that `abckron init NAME` writes as `NAME.local.toml`
  (`[images] dir`, `[catalog] path`, `[kernel] path`), passed to every command with `--local`.
