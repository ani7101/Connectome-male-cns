# Project report (LaTeX)

`main.tex` is a detailed project report meant as a reference for writing the manuscript.

Rebuild everything from the repository root:

```bash
python3 report/scripts/make_figures.py   # figures/*.pdf (+ copies RL figures into figures/rl/)
python3 report/scripts/make_tables.py    # tables/*.tex (appendix tables, generated from the CSVs)
cd report && tectonic -X compile main.tex
```

Inputs: `outputs/power-study` (result tables) and `docs/rl-base` (RL figures and tables). Tectonic (`brew install tectonic`) compiles the report.
`references.bib` was compiled from project notes; check every entry against the publisher before submission.
