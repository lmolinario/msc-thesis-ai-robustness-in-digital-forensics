# Changelog

This file records repository-level states relevant to thesis auditability,
reproducibility, minimization, and release management. It does not enumerate
every intermediate editing commit.

## 2026-12-05 — Post-defense documentation maintenance

- Reorganized the public README around research questions, findings, artifact
  navigation, controlled reproducibility and academic citation.
- Recorded the November 2026 thesis defense and distinguished ongoing
  documentation maintenance from historical experimental snapshots.
- Added a preferred thesis citation and contribution guidance for preserving
  research integrity and controlled-data boundaries.
- No changes to the thesis source, experimental data, code, predictions,
  metrics, checkpoints, or existing release tags.

## Historical — Thesis/Repository Consistency Audit

### Thesis pre-commit revision (2026-11-07)

- reconstructed the earlier unpushed white-box proxy and FAIRLab validation-profile
  wording on the current thesis source; this does not recover the missing local
  Git objects or their original commit identifiers;
- distinguished the controlled proxy role, experimenter white-box access, the
  designated EfficientNet-B0 source, score-based One Pixel, and empirical transfer
  to ResNet18, CLIP, and proprietary systems;
- clarified that FAIRLab yields task- and protocol-specific validation profiles,
  not certification, a universal robustness score, or a product ranking, and
  reconstructed the compact methodological-positioning table in the introduction;
- aligned RQ1 between introduction and conclusions so that OOD assignments are
  not framed as supervised clean-baseline performance;
- separated pre-serialization generation diagnostics from final predictions on
  reloaded serialized files and from the clean-correct ASR denominator;
- qualified SuperDeepFool result-table interpretation as the internal bounded,
  single-cycle adapter already documented in the implementation;
- corrected aggregate-weighting prose and table notes: 11 equally sized
  conditions, but clean/adversarial/anti-forensic branch weights of `1:5:5`;
- documented an explicit bibliography-and-glossary build and corrected the
  acknowledgments filename in the thesis source map;
- aligned current repository maps and release instructions with the separate
  defense repository, and removed a stale local-slide requirement from the
  Linux and PowerShell documentation guards;
- shortened the Contrast Stretching implementation sentence to remove a small
  pre-existing overfull text line without changing the operation or cutoff;
- preserved the frozen datasets, checkpoints, attack implementations, manifests,
  predictions, numerical metrics, reporting figures, and bibliography.

### Final repository cleanup

- established `docs/LatexSlides/main.tex` as the only documented presentation
  entry point; temporary drafting alternatives remain personal working backups
  and must be consolidated or removed when the deck is finalized;
- removed superseded PowerPoint defense drafts while retaining the discussion
  vademecum and full Git provenance;
- separated post-freeze defense material from the frozen experimental artifact
  and excluded it from the official research-artifact release perimeter;
- replaced complete third-party literature PDFs in the current release tree with
  a bibliographic-access note pointing to `docs/LatexThesis/tesi.bib`;
- clarified that the manual-review `pending` count concerns unneeded candidate
  pool items, not unresolved labels in the frozen 1,500-image dataset.

### Corrected

- aligned all central documentation with the final seven-chapter thesis
  structure: Chapter 5 implementation, Chapter 6 results, and Chapter 7
  conclusions;
- documented `chapter5` and `chapter_5` paths as historical frozen artifact
  identifiers rather than current chapter assignments;
- replaced calibrated-sounding `confidence` prose with maximum
  predicted-class probability (`Max-P`) terminology while preserving historical
  CSV field names;
- clarified that the canonical sanitized commercial prediction table containing
  69,000 decisions is public, while complete raw commercial exports remain
  excluded;
- removed a personal Windows absolute path from the committed prepared-dataset
  summary;
- hardened the prepared-dataset generator so future summaries emit portable,
  repository-relative paths;
- expanded CI to validate the prepared summary, detect local-path leakage, and
  reject obsolete thesis file and chapter references;
- scoped the Chapter 6 finalization report to its exact historical validation
  commit rather than implying that later commits had been compiled and tested;
- clarified the OOD denominator, derived-variant dependence, attack-target
  boundary, and non-universality of commercial-tool comparisons;
- recorded the successful local execution of the principal final artifact
  validators at commit `1018f307038f1a27d380df18c2725825cd8ab6b9`, including
  exact commercial equivalence, XAI, result, reporting-asset, and LaTeX-image
  checks;
- separated the reusable release procedure from the live audit-status record and
  retained final LaTeX compilation/log inspection as a release-commit check;
- aligned validation entry points across the root documentation and the
  `docs/` artifact documentation, including explicit Windows PowerShell guidance.

## v1.0.0-thesis-freeze — Planned Release

Final frozen MSc thesis research artifact supporting:

> **Evaluating the Robustness of AI-Based Forensic Tools under Adversarial and Anti-Forensic Attacks**

Working defense material under `docs/LatexSlides/` and `docs/presentation/` is not a
release asset and does not form part of the scientific artifact.

### Added

- authoritative thesis source under `docs/LatexThesis/`;
- frozen dataset and split manifests;
- 11,500-item forensic evaluation bundle metadata;
- controlled restoration of the exact 11,500-file commercial black-box input;
- authoritative SHA-256 digests for the raw and frozen controlled ZIP archives;
- automatic complete-ZIP verification and frozen per-file verification in the
  step-00 restoration script;
- fold-aware proxy checkpoints and registry;
- adversarial and anti-forensic generation workflows;
- transparent proxy predictions and robustness metrics;
- canonical sanitized commercial-tool prediction table with 69,000 rows;
- four tool-specific sanitized prediction extracts;
- exact public validation of 69,000 decisions and 186 commercial metric rows;
- five-case Integrated Gradients manifest and twenty thesis-ready XAI assets,
  discussed in Chapter 6;
- result, XAI, reporting-asset, and LaTeX-image audit utilities;
- protected pre-cleanup branch and annotated snapshot tag;
- organized artifact documentation under `docs/artifact/`;
- maintenance and release records under `docs/maintenance/`;
- security/data-exposure policy under `.github/SECURITY.md`;
- Linux/Kali and PowerShell audit helpers under `tools/`.

### Final Commercial Perimeter

- Magnet AXIOM / Magnet.AI 10.1.0.48673;
- Excire Foto 2025 4.1.5 with D20, D50, and D80 configurations;
- Cellebrite Inseyets 10.9 / Physical Analyzer 10.9.0.3029;
- Magnet Griffeye 26.2.108 with T3K CORE 1.18.0.

### Changed

- aligned the root README with the final curated repository structure;
- established `evaluation/forensic_tools/normalized_predictions.csv` as the
  canonical public commercial prediction table;
- documented `500 unique OOD images × 5 folds = 2,500 predictions per
  architecture`;
- distinguished full pipeline regeneration from exact frozen black-box input
  restoration;
- centralized controlled archive digests in
  `docs/artifact/CONTROLLED_ARTIFACT_CHECKSUMS.sha256`;
- retained a single authoritative LaTeX thesis source;
- updated CI to validate final paths, JSON, Python syntax, the controlled
  checksum registry, canonical prediction SHA-256, decision profile, metric
  count, and documentation guards;
- moved governance documents out of the repository root;
- moved local repository utilities under `tools/`;
- ignored LaTeX auxiliary files and local thesis PDFs.

### Removed or Excluded from Current `main`

- raw and derived image corpora;
- complete commercial-tool raw exports;
- historical progress and milestone working documents;
- bulk historical XAI output directories;
- the redundant Italian LaTeX thesis tree;
- redundant root-level governance documents and audit utilities;
- stale references to excluded tools, private paths, and obsolete source
  directories.

### Preservation and Access Notes

The pre-cleanup state remains preserved at:

```text
branch: archive/pre-commission-cleanup-2026-07-16
tag:    snapshot/pre-commission-cleanup-2026-07-16
commit: 309a4580537ebc3bb7950f29c090bb2729fc603b
```

Current `main` is authoritative. The public artifact supports structural audit,
prediction and metric inspection, canonical-table reconstruction, reporting
validation, and thesis-source review. Full pipeline regeneration requires the
controlled raw archive. Exact restoration of the original black-box input uses
the separately controlled frozen 11,500-file archive. Commercial-tool
reprocessing additionally requires licensed software.

## Current Source-of-Truth Areas

```text
README.md
docs/artifact/
.github/SECURITY.md
docs/LatexThesis/
datasets/final/manifests/
datasets/splits/manifests/
datasets/forensic_evaluation_bundle/metadata/
models/model_registry.json
evaluation/proxy_models/
evaluation/forensic_tools/normalized_predictions.csv
forensic_tools/public_extracts_validation.json
results/metrics/
explainability/manifests/chapter5/thesis_selection.csv
```

The `chapter5` path above is a historical frozen identifier. The corresponding
results are reported in Chapter 6.

## Pre-Freeze Development

Earlier states contained working notes, partial milestones, raw commercial
exports, image artifacts or LFS pointers, intermediate reports, and evolving
documentation. Those states are retained only for historical provenance and are
not the current source of truth.
