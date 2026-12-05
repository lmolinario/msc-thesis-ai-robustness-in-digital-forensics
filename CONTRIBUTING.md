# Contributing to the research artifact

This repository preserves the experimental record of a completed MSc thesis.
Contributions are welcome when they improve scientific clarity, artifact
integrity, reproducibility or responsible forensic validation.

## Scope

Suitable contributions include documentation corrections, broken links, portable
environment guidance, non-destructive validation improvements and independently
documented replication findings.

The original thesis, frozen manifests, checkpoints, predictions, metrics and
reporting artifacts are a historical scientific record. Do not silently replace
them with new experimental results. Document any proposed extension separately
with its own protocol, version, assumptions and evaluation evidence.

## Proposing a change

1. Check the [artifact scope](docs/artifact/THESIS_ARTIFACT.md), [repository
   map](docs/artifact/REPOSITORY_MAP.md) and existing issues.
2. Open an issue describing the problem, expected behavior, exact commit and
   relevant environment. Use synthetic or public non-sensitive examples.
3. Create a focused branch and pull request. Explain why the change is needed,
   what was tested and whether any frozen artifact would be affected.
4. Run the relevant checks from the [reproducibility
   guide](docs/artifact/REPRODUCIBILITY.md) and [repository
   audit](docs/maintenance/ACADEMIC_REPOSITORY_AUDIT.md). Report unrun checks
   explicitly; passing CI is not evidence of full experimental replication.

Use relative paths, preserve canonical identifiers and distinguish observations
from claims about proprietary internals.

## Data and responsible disclosure

Do not attach case material, personal data, raw third-party corpora, controlled
archives, proprietary software exports, credentials or sensitive links to
issues or pull requests. Follow the [controlled access
policy](docs/artifact/DATA_ACCESS.md) and [security
policy](.github/SECURITY.md). Report suspected exposure privately without
posting the sensitive material.

The project is intended for authorized research and defensive validation.
Contributions should not provide operational guidance for evading real forensic
investigations.

By submitting original code or documentation for inclusion, you confirm that
you have the necessary rights to contribute it under the repository's existing
[license](LICENSE). Third-party materials retain their own terms.
