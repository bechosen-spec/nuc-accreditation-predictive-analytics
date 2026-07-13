# NUC Accreditation Paper Analysis

This folder contains a reproducible audit and artifact generator for the NUC accreditation prediction notebook.

## Install

```bash
cd /Users/macbook/Documents/paper_analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r paper_analysis/requirements.txt
```

## Reproduce all outputs

```bash
python paper_analysis/scripts/run_full_analysis.py
```

Outputs are written to:

- `paper_analysis/figures/`
- `paper_analysis/tables/`
- `paper_analysis/equations/`
- `paper_analysis/results/`
- `paper_analysis/report/`

The original notebook copy is preserved at `paper_analysis/notebooks/NUC_Accreditation_Model.ipynb`.
