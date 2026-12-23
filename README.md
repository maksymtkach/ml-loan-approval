# Loan Approval - ML Lifecycle Project

Data & A.I. 5 - Artificial Intelligence: Machine Learning Lifecycle Project

**Team:** Maksym Tkach, David Uwa, Massa Kamara
**Dataset:** `loan_data_group_38.csv` (45,213 loan applications, 14 columns)
**Task:** Binary classification. Predict `loan_status` (1 = approved, 0 = rejected)

## Goal
Build and evaluate a supervised ML model that supports loan approval decisions,
with the focus on sound methodology, evidence-based choices and explainability
rather than the highest possible score.

## Project structure
```
├── data/
│   ├── raw/                          # original dataset (never modified)
│   └── processed/                    # cleaned train/test split (git-ignored, created by 02)
├── docs/
│   └── Project Description.pdf       # assignment brief
├── models/                           # saved final pipeline(s)
├── notebooks/
│   ├── 00_Problem_Evaluation.ipynb   # Stage 1: problem framing, baseline, metrics
│   ├── 01_Data_Understanding.ipynb   # Stage 2: data dictionary, EDA, cleaning decisions
│   ├── 02_Preprocessing.ipynb        # applies those decisions, writes data/processed/
│   ├── 03_Models.ipynb               # Stage 3: comparison, tuning, selection
│   ├── 04_Feature_Selection.ipynb    # Stage 4: SelectKBest and RFE
│   ├── 05_Final_Evaluation&Conclusion.ipynb  # Stage 5: test set, error analysis, explainability
│   └── templates/
│       └── ML_Lifecycle_Project_Template.ipynb  # Executive Summary (start here)
├── pyproject.toml
├── requirements.txt                  # pip alternative to uv (includes shap)
├── uv.lock
└── README.md
```

## Assignment
See [docs/Project Description.pdf](docs/Project%20Description.pdf).

## Setup
```bash
uv sync                      # creates .venv and installs locked dependencies
uv run jupyter lab           # or open the notebooks in PyCharm with the .venv interpreter
```
Without uv:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```
Place `loan_data_group_38.csv` in `data/raw/`, then run the notebooks **in order (00 → 05)**, each top to bottom, and finally the template.
Keep the folder structure: the notebooks read data through relative paths such as `../data/raw/`.

`data/processed/` is not committed. To recreate it, run `02_Preprocessing.ipynb`.
`03`, `04` and `05` need those files to exist.