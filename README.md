# Loan Approval - ML Lifecycle Project

Data & A.I. 5 - Artificial Intelligence: Machine Learning Lifecycle Project

**Team:** Maksym Tkach, David Uwa, Massa Kamara
**Dataset:** `loan_data_group_38.csv` (45,213 loan applications, 14 columns)
**Task:** Binary classification. Predict `loan_status` (1 = approved, 0 = rejected)

## Start here
Open `notebooks/templates/ML_Lifecycle_Project.ipynb`.
It contains the full project: the Executive Summary (section 0) with links to the
supporting evidence, followed by the complete analysis (sections 1 to 5).
The notebook is submitted in executed state, so all results are visible without running it.

## Goal
Build and evaluate a supervised ML model that supports loan approval decisions,
with the focus on sound methodology, evidence-based choices and explainability
rather than the highest possible score.

## Result
The final model is a HistGradientBoosting classifier, selected by cross-validation.

| | F1-score |
|---|---|
| Cross-validation (training set) | 0.8288 |
| Test set | 0.8331 |
| Best rule-based baseline (test set) | 0.5933 |

## Submitted files
```
├── data/
│   └── raw/
│       └── loan_data_group_38.csv        # original dataset (never modified)
├── notebooks/
│   └── templates/
│       └── ML_Lifecycle_Project.ipynb    # main deliverable
├── pyproject.toml
├── requirements.txt                      # pip alternative to uv
├── uv.lock
└── README.md
```

The Git repository also contains earlier working notebooks. They are not part of the
submission and are not needed to run the final notebook.

## Setup
With uv:
```bash
uv sync
uv run jupyter lab
```

Without uv:
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Reproduce the results
Open the notebook and choose **Restart & Run All**. The hyperparameter tuning in
section 3.3 takes the longest.

Keep the folder structure: the notebook reads the data from
`../../data/raw/loan_data_group_38.csv`, relative to its own location.