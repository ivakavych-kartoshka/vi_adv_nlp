# ViAdv-NLP: Springer LNCS / LNNS Modular LaTeX Manuscript

Complete, publication-ready LaTeX source generated strictly from the verified artifacts in `results_paper_ready_v3.zip` (all 9/9 automated verification gates passed; zero fabricated numbers).

## Directory Structure

```text
vi_adv_nlp_springer_lnns/
├── main.tex                          # Root entry file (Springer LNCS/LNNS v2.25 template)
├── Makefile                          # Local compilation script (`make pdf` / `make clean`)
├── README.md                         # Project & compilation guide
├── config/
│   ├── packages.tex                  # Supplementary LaTeX packages (booktabs, hyperref, etc.)
│   └── macros.tex                    # Reusable notation and method macros
├── sections/
│   ├── 00_abstract.tex               # Abstract (150-250 words) and Keywords
│   ├── 01_introduction.tex           # Motivation, RQs, and contributions
│   ├── 02_related_work.tex           # Related work (Vietnamese toxicity, orthographic attacks, faithfulness)
│   ├── 03_methodology.tex            # Attack taxonomy, EvidRobust objective, and RuleNorm
│   ├── 04_experimental_setup.tex     # Datasets, backbones, baselines, metrics, significance protocol
│   ├── 05_results.tex                # RQ1-RQ4 quantitative results
│   ├── 06_analysis_discussion.tex    # Natural Noisy 3-subgroup analysis, Seed-2026 dynamics, limitations
│   ├── 07_conclusion.tex             # Summary and future directions
│   └── 09_appendix.tex               # Appendix: ViDeBERTa convergence diagnostics & Seed-2026 audit
├── tables/
│   ├── tab_rq1_rq2_multiseed.tex     # Table 1: Multi-seed ViHSD robustness & latency
│   ├── tab_rq2_cross_dataset.tex     # Table 2: Cross-dataset & cross-backbone generalization
│   ├── tab_rq2_unseen_holdout.tex    # Table 3: Unseen transformation strict holdout audit
│   ├── tab_rq3_ablation.tex
│   ├── tab_hparam_sensitivity.tex      # Table 6: OAT hyperparameter sensitivity (alpha, beta, gamma)          # Table 4: RQ3 ablation & ERASER faithfulness
│   ├── tab_rq4_matched500.tex        # Table 5: Matched-500 RQ4 robustness & E2E S3 latency
│   ├── tab_natural_noisy.tex         # Table 6: Multi-seed & 3-subgroup Natural Noisy breakdown
│   └── tab_appendix_diagnostics.tex  # Table 7-8 (Appendix): ViDeBERTa diagnostics & Seed-2026 audit
├── figures/
│   ├── fig1_framework.pdf            # EvidRobust + RuleNorm architecture diagram
│   ├── fig2_severity_degradation.pdf # 3-seed PhoBERT Macro-F1 across Clean -> S1 -> S2 -> S3
│   ├── fig3_cross_backbone.pdf       # Cross-dataset & cross-backbone Avg S3 / Compound S3 bars
│   ├── fig4_pareto_latency.pdf       # Matched-500 Robustness vs. E2E Latency Pareto frontier
│   ├── fig5_natural_noisy.pdf
│   └── fig_hparam_sensitivity.pdf      # 3-panel OAT hyperparameter sensitivity plot        # Natural Noisy 3-subgroup breakdown across 3 backbones
└── bib/
    └── references.bib                # BibTeX references formatted for `splncs04`
```

## How to Compile

### Option 1: Overleaf (Recommended)
1. Upload this entire `.zip` archive to Overleaf (**New Project -> Upload Project**).
2. Add Springer's official `llncs.cls` (v2.25) and `splncs04.bst` into the project root (or open Springer's official LNCS template on Overleaf and copy our folders into it).
3. Set Compiler to **pdfLaTeX** and Main document to `main.tex`, then click **Recompile**.

### Option 2: Local TeX Live
1. Place Springer's official `llncs.cls` and `splncs04.bst` in the root folder next to `main.tex`.
2. Run `make pdf`.

## Pre-Submission Checklist
- Replace placeholder author names, ORCIDs, and affiliations in \main.tex\ for camera-ready submission.
- Co-author lists and page numbers in \ib/references.bib\ have been verified against ACL Anthology entries.
