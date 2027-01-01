# Omni-RF-DETR technical report (arXiv preprint)

This directory contains the LaTeX source for the Omni-RF-DETR technical report.
It uses the CVPR author-kit style files (CVPR 2027 release) in non-anonymous
`pagenumbers` mode for a plain arXiv preprint, not a conference submission.

## Build

From this directory (`docs/omni_rfdtr_report/`):

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The resulting PDF is `main.pdf`. `latexmk -pdf main.tex` also works, but in
some environments it can leave a truncated `main.aux`; if a build fails with an
"invalid character" error in `main.aux`, delete the generated files and use the
manual sequence above.

## Source layout

| File | Purpose |
|---|---|
| `main.tex` | Title block, abstract, body, bibliography call, appendices |
| `preamble.tex` | Packages and caption/layout settings |
| `cvpr.sty`, `ieeenat_fullname.bst` | CVPR style and bibliography style (CVPR 2027 author kit) |
| `main.bib` | References |
| `fig/teaser.tex` | Teaser strip included by `\input` |
| `fig/*.pdf`, `fig/*.jpg` | Figures used in the report |

## arXiv submission

**Categories:** primary `cs.CV`; cross-list `cs.LG` and `cs.AI`.

**Metadata**

- Title: Omni-RF-DETR: Parameter-Efficient Multi-Task Adaptation of Frozen RF-DETR for Zero/Few-Shot Detection and Relative Inverse Depth Estimation
- Authors: Andrew Hinson (Independent Researcher; Adjunct Instructor, Freed-Hardeman University)
- Primary: `cs.CV`
- Cross-lists: `cs.LG`, `cs.AI`
- Comments: `12 pages, 9 figures, 10 tables. Technical report. Code: https://github.com/hinsonan/omni-rfdetr`
- License: CC BY 4.0 (separate from the Apache-2.0 code license)
- Journal-ref / DOI: leave blank

Plain-text abstract for the submission form:

> Multi-task perception (detection, segmentation, open-vocabulary prompting, and relative inverse depth estimation) requires large models. Edge-device models such as RF-DETR and YOLO typically handle only closed-set tasks, and efficient, openly licensed multi-task models are scarce. Omni-RF-DETR is a parameter-efficient, non-destructive adaptation of one frozen RF-DETR segmentation model. Its adapters add relative inverse depth and zero-shot and few-shot detection, plus prompted segmentation, without altering closed-set behavior; tasks can be toggled per forward pass. Zero-shot detection is measured on OV-LVIS v1; few-shot detection and prompted segmentation are evaluated qualitatively. On the frozen seg-nano base, a 6.82M-parameter depth adapter comes within 1.8-2.3 points of 334M-parameter DA3MONO-LARGE in delta_1 threshold accuracy on NYUv2, KITTI, and DIODE at 8.15x smaller FP32 weights, and the 1.29M-parameter prompt head on nano reaches 19.20 generalized box AP and 16.77 novel-class AP on OV-LVIS v1 (large: 20.70 / 19.30). Joint detection, segmentation, and depth runs at 141.4 FPS forward-only on an RTX 5090, with PyTorch and FP32 ONNX exports provided. Code and released model bundles are at https://github.com/hinsonan/omni-rfdetr.

If the submission form asks for an endorsement in a cross-listed category, drop
that cross-list and submit `cs.CV` only.

The prepared upload archive and metadata sheet are in `arxiv/`:
`arxiv/omni-rfdetr-arxiv-source.tar.gz` and `arxiv/arxiv-metadata.md`.

**Upload contents** (arXiv compiles the PDF from source):

- `main.tex`, `preamble.tex`, `cvpr.sty`, `main.bib`, `main.bbl`, `ieeenat_fullname.bst`
- `fig/teaser.tex` and the nine figures it or `main.tex` includes:
  `fig/hero_tasks.jpg`, `fig/arch_overview.pdf`, `fig/depth_components.pdf`,
  `fig/depth_adapter.pdf`, `fig/prompt_head.pdf`, `fig/depth_display_scales.jpg`,
  `fig/zsd_examples.jpg`, `fig/fewshot_examples.jpg`, `fig/video_filmstrip.jpg`

Do not upload build artifacts (`main.aux`, `main.log`, `main.out`, `main.blg`,
`main.fls`, `main.fdb_latexmk`, `main.synctex.gz`, `main.pdf`), unused files in
`fig/` (`*.png`, `depth_pareto.*`, `lvis_zsd.*`, `overview.tex`), or this README.

## Before submitting

- Make `https://github.com/hinsonan/omni-rfdetr` and the two Hugging Face model
  repositories public, or change the present-tense release links in the paper.
- Build the archive with `main.bbl` included so references resolve without
  BibTeX.

## Template source

- Upstream: <https://github.com/cvpr-org/author-kit>
- Release/tag: `CVPR2027-v1` (published 2026-10-28)
