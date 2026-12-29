# Working on Mini-Hyperloom

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before changing the experiment protocols or reports.
- Keep the historical measurements in `artifacts/` intact. Use a separate directory in `runs/` for new measurements and retain the matching baseline and rejected candidates.
- Use the standard-library replay for local checks. Run `make quick` for the prefix comparison and `make check` before distributing the project.
- Change report templates or generators at the source. Rebuild and review the outputs before refreshing the file manifests.
- Keep simulated failures separate from observations. State whether results came from recorded data or a new measurement.
- Exclude private logs, machine identifiers, credentials and model weights from patches.
