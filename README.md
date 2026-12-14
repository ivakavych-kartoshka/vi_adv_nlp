# Beyond Text Normalization (ViAdv-NLP)

**Beyond Text Normalization: Robust and Evidence-Grounded Vietnamese Language Models under Adversarial Linguistic Transformations**

A research framework for building Vietnamese language models that are simultaneously **adversarially robust** and **evidence-grounded** under real-world intentional linguistic perturbations (diacritic drop/swap, teencode, phonetic spelling, character obfuscation, leetspeak, and compound attacks).

## Quick Start

### 1. Run End-to-End Smoke Test (Zero-Download)
```bash
python scripts/smoke_test.py
```

### 2. Generate Adversarial Benchmark Splits from ViHSD / ViCTSD
```bash
python scripts/generate_adv_dataset.py --input data/raw/vihsd_test.jsonl --output data/adv/vihsd_compound_s3.jsonl --method compound_attack --severity 3
```

### 3. Compile LaTeX Research Proposal to PDF
```bash
cd docs
xelatex proposal.tex
xelatex proposal.tex
```

## Project Structure
- `docs/idea_overview.md` — Research idea & core contributions
- `docs/proposal.tex` & `docs/proposal.pdf` — Academic LaTeX proposal ready for advisor review
- `src/transforms/vi_adversarial.py` — 5-family Vietnamese adversarial transformation suite with evidence-span alignment
- `src/models/evidence_robust_model.py` — PyTorch `EvidenceGroundedClassifier` (joint classification + KL consistency + evidence-grounding loss) & lightweight smoke-test models
- `src/eval/metrics.py` — Macro-F1, Robustness Drop, and Evidence Span IoU
- `scripts/` — Smoke test and dataset generation CLI
