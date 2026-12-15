# Loan Approval - ML Lifecycle Project

Data & A.I. 5 - Artificial Intelligence: Machine Learning Lifecycle Project

**Team:** Maksym Tkach, Dawid Uwa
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
│   └── templates/
│       └── ML_Lifecycle_Project_Template.ipynb
├── pyproject.toml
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
Place `loan_data_group_38.csv` in `data/raw/`, then run the notebooks **in order (00, 01, 02, 03)**, each top to bottom.

`data/processed/` is not committed. To recreate it, run `02_Preprocessing.ipynb`.
`03_Models.ipynb` needs those files to exist.