# Beyond Kink Detection: Structural Inference over Regression Function Families

**Feng Gu, Shutong Yang, Yihao Wang · STAT 664**

A departure from affinity need not be a kink, and affinity need not be the null structure. This project studies regression kink detection as a special case of testing whether an underlying function belongs to a prescribed family. The choice of ambient family determines what a rejection can establish.

## Study overview

- **Affine null (Section 2):** compare adapted ART and multi-kink rank-score statistics under affine, genuine-kink and smooth nonlinear quantile structures. Assess empirical validity, detectability and kink-specificity using matched structural separation.
- **Expanded null (Section 3):** test piecewise-linearity using an adapted ART statistic. Compare a genuine kink with quadratic and oscillatory alternatives at equal signal variance. The experiments illustrate the role of separation from the null family.
- **Supplementary comparison:** centered-indicator ART and the authors’ original R wild-bootstrap MK implementation.

The hypothesis formulation is not restricted to conditional quantile regression. The experiments do not establish uniform validity over general composite null families.

## Project layout

```text
structural inference/
├── manuscript/           # approved six-page PDF, LaTeX, bibliography, images
├── experiments/
│   ├── 01_affine_null/   # Python analysis, original R procedure, data and results
│   └── 02_expanded_null/ # Python analysis and saved results
├── requirements.txt
├── verify.py
└── README.md
```

## Reproduce

From the project root, use Python 3.11–3.13 (3.13 used for assembly checks):

```sh
python -m pip install -r requirements.txt
python verify.py
```

Open either `analysis.ipynb` with its experiment directory as working directory. The default notebook cells display archived results and the manuscript figures. For full Python reruns, set `REGENERATE=True` or call `python simulation.py` inside the corresponding experiment directory. Reruns write separate outputs.

For direct MK-WB reproduction, install R and `MultiKink` 0.2.0, then run `Rscript official_mk.R --smoke` or `Rscript official_mk.R` in experiment 01. The script exports the NumPy data losslessly using Python, checkpoints the run, and writes new results separately. The optional R notebook is an alternative entry point. Set the `PYTHON` environment variable if needed.

Compile the report with a TeX distribution providing pdfLaTeX, Biber and latexmk:

```sh
cd manuscript
latexmk -pdf main_revised.tex
```

## Provenance

The three reported tables have matching CSV files. The approved manuscript and figures are preserved. Original Python records include an earlier `MK-wild` port, not the official R benchmark. Official R aggregate rates were transcribed from the supplied screenshot (included); individual R p-values and local session metadata were not supplied. Exact R reruns require the local package environment. No missing individual outcomes are fabricated.
