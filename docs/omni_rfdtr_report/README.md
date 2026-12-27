# Omni-RF-DETR report — CVPR template

This directory contains the official CVPR LaTeX author kit used as the template
for the Omni-RF-DETR technical report / arXiv preprint, adapted with section
placeholders for our paper.

## Template source

- Upstream: <https://github.com/cvpr-org/author-kit>
- Release/tag: `CVPR2027-v1` (published 2026-10-28)
- Retained files: the LaTeX files needed to build the report (`main.tex`,
  `preamble.tex`, `cvpr.sty`, `ieeenat_fullname.bst`, `main.bib`, `sec/`,
  `fig/`). Upstream repository extras, sample sections, `rebuttal.tex`, and
  build artifacts were removed.

The upstream README has been replaced by this build guide; see the upstream
repository for the original author-kit history and release notes.

## Arch Linux dependencies

Install the TeX Live collections needed to build the template locally:

```bash
sudo pacman -S --needed \
  texlive-basic \
  texlive-latex \
  texlive-latexrecommended \
  texlive-latexextra \
  texlive-fontsrecommended \
  texlive-bibtexextra \
  texlive-pictures \
  texlive-binextra
```

`texlive-pictures` is needed for TikZ/PGF diagrams; `texlive-bibtexextra` for
the bibliography style; `texlive-binextra` provides `latexmk` (optional).

## Build

From this directory (`docs/omni_rfdtr_report/`):

```bash
latexmk -pdf main.tex
```

Or, without `latexmk`:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The resulting PDF is `main.pdf`.

## Paper section map

`main.tex` is already set to the non-anonymous arXiv version
(`\usepackage[pagenumbers]{cvpr}`). The placeholder sections follow
`../paper-outline.md`:

| File | Section |
|---|---|
| `sec/0_abstract.tex` | Abstract |
| `sec/1_intro.tex` | Introduction and contributions |
| `sec/2_related_work.tex` | Related work |
| `sec/3_method.tex` | Method (frozen-base invariant, routing, depth adapter, ZSD prompt head, selection) |
| `sec/4_experiments.tex` | Experiments and results (parity, depth, ZSD, external comparison, system resources) |
| `sec/5_ablations.tex` | Ablations and negative results |
| `sec/6_limitations.tex` | Limitations |
| `sec/7_release.tex` | Release and reproducibility |
| `sec/8_conclusion.tex` | Conclusion and future work |
| `sec/X_suppl.tex` | Appendices / supplementary material |
| `fig/teaser.tex`, `fig/overview.tex` | Placeholder figures |

All unfinished prose and tables use the `\TODO{...}` macro from
`preamble.tex`, which prints red bold text. Before the final build, either fill
them in or disable them as shown in `preamble.tex`.

Replace the placeholder author block and title in `main.tex` with the real
metadata, and replace the example entries in `main.bib` with the paper's
references.

## arXiv / technical-report mode

The upstream `main.tex` starts in review mode. Switch the `cvpr` package line
near the top of `main.tex` before building for arXiv:

```latex
% Review version (anonymous, line numbers / rulers)
% \usepackage[review]{cvpr}

% Camera-ready version (non-anonymous, no page numbers)
% \usepackage{cvpr}

% arXiv version with page numbers (recommended for the public preprint)
\usepackage[pagenumbers]{cvpr}
```

For the public technical report, use the non-anonymous `pagenumbers` mode,
fill in the real author names/affiliations and title, and update `\confName` /
`\confYear` or the text that references the conference name so it does not
claim submission to a venue you are not submitting to.

When preparing the arXiv source archive, include the `.tex`, `.sty`, `.bst`,
`.bib`, and figure files required to compile; the local `.aux`, `.log`,
`.bbl`, and `.pdf` build artifacts do not need to be uploaded.
