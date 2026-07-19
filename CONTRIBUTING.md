# Contributing

This is an experimental Python project. Small, explicit changes are easiest to
review.

Before opening a pull request:

```bash
python3 -m pip install -e ".[dev]"
make check
```

Keep tests offline and deterministic. New routing behavior should include a
focused test and, when it changes a boundary or precedence rule, an ADR in
`docs/adr/`. Do not add raw prompts, secrets, credentials, private model traces,
or unredacted provider responses to fixtures or logs.

The project deliberately does not execute tools or repair tool-call protocol
shapes. Changes in those areas belong in the related projects linked from the
README.
