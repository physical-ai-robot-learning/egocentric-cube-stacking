# Cross-Embodiment Action Representation for Bimanual Cube Stacking from Wearable Demonstrations

Jeong Hwan Lee · 6 December 2026

[Download the English paper (PDF)](report_en.pdf) · [Read online](report_en.md) · [LaTeX source](report_en.tex)

Seven pages including references, with 7 figures and 5 tables. The paper uses the two-column IEEEtran conference format. To build the PDF, run `tectonic report_en.tex` from this directory.

[Reproduce the quantitative comparisons](reproduce_tables.py) with Python 3 from a full checkout. Run `python3 report/reproduce_tables.py` from the repository root. The script first recomputes both step-30 medians from the [798 per-arm errors](evidence/cube_k30.csv). It also checks whether conditioning on motion changes the ranking at each of the 30 saved training checkpoints.

[Project overview](../README.md) · [Earlier English editions](archive/)
