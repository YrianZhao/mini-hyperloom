# Contributing to Mini-Hyperloom

A useful change starts with a measurable question. Examples include detecting a lost response, separating client waiting time from server time, or explaining when a faster configuration should be rejected.

## Local development

Use macOS or Linux with Python 3.9–3.12. The CPU path has no third-party dependencies. Run commands at the repository root.

```bash
make quick
python3 -B -S -m unittest discover -s tests
python3 -B -S -m mini_hyperloom.verify
```

The first command covers the queue experiment. The other commands test the implementation and replay the recorded decisions. Add a failure case and a passing control for a new acceptance rule. Keep simulated observations separate from real measurements.

## Experiment integrity

- Keep the original study contracts, measurements and decisions intact. Some manifests pin the exact bytes of the measurement code. For a changed protocol, add a separate version and a new output directory under `runs/`. Do not edit historic digests to make an old trace appear compatible.
- Describe the hardware, framework versions, workload, control and candidate, warm-up, timing boundaries, repetitions, quality checks and rejection criteria. Preserve failed comparisons and report costs alongside gains.
- Use only authorized idle GPUs. Follow the [live run instructions](docs/reproduce.md) and model terms. Keep weights, credentials, host addresses, device UUIDs, real customer data and private logs out of commits and issue reports.
- The [audit catalogue](audit/catalogue.md) links study IDs to raw traces. The [data dictionary](audit/fields.md) documents clock semantics, reused prompts and row identifiers.

## Generated reports and packaging

Edit templates or report generators first. Rebuild derived reports in a working copy with `make reports`. Compare the diff before refreshing manifests. A documentation-only change can skip report generation.

```bash
python3 -B -S tools/build_release.py --refresh
make check
python3.12 -BS tools/build_release.py ../mini-hyperloom-release.zip
python3.12 -BS tools/check_release.py ../mini-hyperloom-release.zip
```

Use CPython 3.12 for the two-phase checks. The packager follows the root, audit and v2 manifests. The root pins v2/SHA256SUMS and both workflows. The archive checker compares the path set with the Git index in a checkout, so stage intentional additions before running it. It also works in extracted source directories without Git metadata.

The refresh step updates reviewed source entries, rebuilds the audit exports and verifies the nested inventories. The 9,366 existing Phase II evidence files have a separate, fixed aggregate digest. Keep new measurements in an external [collection workspace](v2/COLLECTION.en.md). For reviewed Phase II code or documentation, pass a repository-relative path such as `--refresh --add v2/tests/test_example.py`. Add an intentional new project file with `--refresh --add docs/example.md`. For a removed file, remove its line from the main manifest before refreshing. Audit files use the explicit list in [audit/package.py](audit/package.py). The packager refuses to overwrite an existing archive. It does not enumerate the whole working directory. The 155 measured JSON, JSONL and CSV files in `artifacts/` have a separate fixed digest.

Before submitting a change, include the command you ran, the expected and observed results, and any limitations. State clearly if a result is an offline replay. For public reports, include only the minimum sanitized example needed to reproduce a problem.

## License

Keep existing third-party notices. Submit only material you are authorized to share under the [repository license](LICENSE). See [NOTICE](NOTICE.md) for upstream code, model terms and scope.
