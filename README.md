<p align="center">
  <img src="docs/assets/repository_header.png" alt="Research workflow for forensic AI robustness evaluation" width="100%">
</p>

# AI Robustness in Digital Forensics

**Research artifact for evaluating the reliability of AI-assisted forensic image classification and media triage.**

[![Thesis defended](https://img.shields.io/badge/MSc%20thesis-defended%202026-blue)](docs/artifact/THESIS_ARTIFACT.md)
[![Repository audit](https://github.com/lmolinario/msc-thesis-ai-robustness-in-digital-forensics/actions/workflows/repository-audit.yml/badge.svg)](https://github.com/lmolinario/msc-thesis-ai-robustness-in-digital-forensics/actions/workflows/repository-audit.yml)
[![Data access](https://img.shields.io/badge/data-controlled%20access-orange)](docs/artifact/DATA_ACCESS.md)
[![License](https://img.shields.io/badge/code-MIT-green)](LICENSE)

[Research overview](#research-overview) · [Findings](#research-findings) · [Artifacts](#research-artifacts) · [Reproducibility](#reproducibility) · [Citation](#citation)

## Research overview

High accuracy on clean images does not necessarily imply reliable performance in forensic triage. This research examines how AI-based systems behave under distribution shift and controlled image manipulations, with particular attention to missed relevant material, false positives and the need for human review.

The repository accompanies the MSc thesis *Evaluating the Robustness of AI-Based Forensic Tools under Adversarial and Anti-Forensic Attacks*, defended in November 2026 at the University of Cagliari (Computer Engineering, Cybersecurity and Artificial Intelligence).

The study evaluates three white-box classifiers and six configurations of four commercial black-box systems using a common frozen experimental protocol. The experimental methodology connects human-validated corpus construction, controlled evaluation, observable outputs, error analysis and artifact traceability. It is a methodological contribution, not a classifier, product certification or universal ranking.

| Research artifact | Scope |
|---|---:|
| Original selected images | 1,500 |
| Binary evaluation subset | 1,000 |
| Separate out-of-distribution (OOD) images | 500 |
| Total evaluation files | 11,500 |
| White-box architectures | 3 |
| Commercial configurations | 6 |
| White-box prediction records | 40,500 |
| Sanitized commercial decision records | 69,000 |
| Selected explainability cases | 5 |

The 10,000 derived files are variants of the same 1,000 binary source images, not independent observations. OOD is a separate evaluation branch, not a supervised third class.

## Research findings

- Clean accuracy is insufficient to characterize operational robustness.
- Direct-target and transferred perturbation effects differ across models; transfer observations are not evidence of direct robustness.
- Commercial outcomes depend on the tested condition, configuration and observed output semantics.
- False negatives can lead to relevant material being deprioritized; false positives can increase review workload. Automated triage should remain subject to expert assessment.

See [Chapter 6](docs/LatexThesis/sections/06_results.tex) for the frozen results and [Chapter 7](docs/LatexThesis/sections/07_conclusions.tex) for conclusions and limitations. These findings are specific to the study population and experimental perimeter.

## Evaluation workflow

```mermaid
flowchart TD
    A["Source image pool"] --> B["Human validation and frozen population"]
    B --> C["Binary evaluation subset"]
    B --> D["Separate OOD population"]
    C --> E["Controlled evaluation conditions"]
    E --> F["Frozen evaluation bundle"]
    D --> F
    F --> G["White-box model evaluation"]
    F --> H["Black-box output evaluation"]
    G --> I["Error analysis, XAI and traceability"]
    H --> I
```

## Research artifacts

| Resource | Description |
|---|---|
| [Thesis source](docs/LatexThesis/README.md) | Authoritative LaTeX source and compilation instructions |
| [Artifact scope](docs/artifact/THESIS_ARTIFACT.md) | Academic context and scientific sources of truth |
| [Dataset and bundle](datasets/forensic_evaluation_bundle/README.md) | Frozen corpus structure and integrity records |
| [Model registry](models/model_registry.json) | Fold-aware white-box checkpoints |
| [White-box metrics](results/metrics/final_core_metrics.csv) | Frozen quantitative results |
| [Commercial metrics](results/metrics/forensic_tools_metrics.csv) | Frozen black-box evaluation results |
| [Public extract validation](forensic_tools/public_extracts_validation.json) | Equivalence of sanitized records and metric rows |
| [Explainability selection](explainability/manifests/chapter5/thesis_selection.csv) | Five thesis-selected Integrated Gradients cases |
| [Reporting figures](results/figures/chapter_5/) | Frozen reporting assets |
| [Data dictionary](docs/artifact/DATA_DICTIONARY.md) | Schema, field semantics and interpretation |
| [Documentation index](docs/README.md) | Full artifact and maintenance documentation |

Historical paths containing `chapter5` or `chapter_5` are retained for reproducibility. The final results chapter is Chapter 6.

## Reproducibility

This repository supports public inspection of the scientific record, code, frozen manifests, sanitized predictions, metric tables and reporting assets. Full regeneration is subject to controlled data access and, where applicable, compatible licensed commercial software.

| Task | Start here |
|---|---|
| Understand the reproducibility boundary | [Artifact evaluation](docs/artifact/ARTIFACT_EVALUATION.md) |
| Inspect the repository layout | [Repository map](docs/artifact/REPOSITORY_MAP.md) |
| Configure the research environment | [Environment](docs/artifact/ENVIRONMENT.md) |
| Review validation and reproduction instructions | [Reproducibility guide](docs/artifact/REPRODUCIBILITY.md) |
| Request authorized data access | [Data access policy](docs/artifact/DATA_ACCESS.md) |
| Inspect integrity records | [Archive checksums](docs/artifact/CONTROLLED_ARTIFACT_CHECKSUMS.sha256) |

### Quick start: public artifact audit

Clone the public repository and run the lightweight structural and reporting
checks from its root (Python 3.11 is used in CI):

```bash
git clone https://github.com/lmolinario/msc-thesis-ai-robustness-in-digital-forensics.git
cd msc-thesis-ai-robustness-in-digital-forensics
python results/scripts/23_validate_results_artifacts.py
python results/scripts/24_audit_reporting_asset_usage.py --strict
python tools/latex/audit_latex_images_used.py --main docs/LatexThesis/main.tex
```

These checks do not require access to the controlled image archives or licensed
commercial tools. For additional prerequisites and platform-specific commands,
see the environment and reproducibility guides above.

For a local documentation and artifact audit, consult the existing cross-platform helpers in [tools](tools/README.md) and the [audit record](docs/maintenance/ACADEMIC_REPOSITORY_AUDIT.md). The CI badge reflects the repository audit workflow only; it is not an independent replication or forensic certification.

## Repository layout

```text
datasets/          Dataset preparation, manifests and integrity metadata
models/            White-box models, checkpoints and model registry
attacks/           Controlled research-condition artifacts
evaluation/        Prediction and normalization records
forensic_tools/    Sanitized black-box extracts and validation
explainability/    Explainability research artifacts
results/           Frozen metrics, figures and validators
docs/              Thesis source, research documentation and maintenance
tools/             Repository and LaTeX audit utilities
.github/           Continuous integration and security policy
```

## Citation

If you use this research artifact, please cite the original thesis:

> Molinario, L. (2026). *Evaluating the Robustness of AI-Based Forensic Tools under Adversarial and Anti-Forensic Attacks*. Master's thesis, University of Cagliari.

The [public thesis defense presentation repository](https://github.com/lmolinario/Molinario_Thesis_Defense_2026) is supplementary material, not the authoritative experimental record.

GitHub citation metadata is provided in [CITATION.cff](CITATION.cff). For reproducible software references, specify the exact tag or commit used.

**Author:** Lello Molinario  
**Advisor:** Prof. Davide Maiorca  
**Co-advisor:** Silvia Lucia Sanna, Ph.D.

## Project status and governance

The thesis has been defended; the experimental record is preserved. The post-defense documentation on `main` is maintained separately from historical snapshots. See the [release page](https://github.com/lmolinario/msc-thesis-ai-robustness-in-digital-forensics/releases), [changelog](CHANGELOG.md) and [release checklist](docs/maintenance/RELEASE_CHECKLIST.md) for archival provenance. No DOI or publication acceptance is claimed here.

Contributions should focus on reproducibility, documentation and validation, without silently changing the original results. See [Contributing](CONTRIBUTING.md) and the [security and data-exposure policy](.github/SECURITY.md).

The [MIT license](LICENSE) applies to original software and associated documentation where the author holds the relevant rights. Third-party images, proprietary software and exports, and controlled datasets are subject to their own terms; public metadata does not grant redistribution rights.

This is an academic research artifact for responsible forensic validation. It is not a production investigative system, an unrestricted dataset release, or a substitute for expert forensic judgment.
