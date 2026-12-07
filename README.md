# transportML

Machine learning applied to transport and logistics: coursework, a production-style term project, and a capstone in progress.

| Part | Folder | Status | Highlights |
|---|---|---|---|
| **1. Assets** | [`assets/`](assets) | done | 2101-565 *Data Analytics & ML in Transportation Engineering*: labs, homework, exams and notes, plus a [knowledge map](assets/README.md#what-i-learned) |
| ↳ Term project | [`assets/term-project-nyc-taxi/`](assets/term-project-nyc-taxi) | done (v2) | NYC taxi fare regression on 418k trips: tested Python package, CLI, leak-free CV, 10 models compared |
| **2. Capstone** | [`projects/logistics-capstone/`](projects/logistics-capstone) | scaffold | Transport-engineering toolkit (queueing, traffic flow, engineering economics) with tests; topic shortlist in [`docs/project-ideas.md`](projects/logistics-capstone/docs/project-ideas.md) |

## Repository layout

```
transportML/
├── assets/                         # Part 1: course 2101-565 (R + Python)
│   ├── README.md                   #   what I learned + how to run everything
│   ├── labs/                       #   01 hypothesis tests … 06 random forest / XGBoost
│   ├── homework/                   #   hw1 statistical tests, hw2 regularisation
│   ├── exams/                      #   midterm (classification), final (PCA + clustering)
│   ├── notes/                      #   Thai exam notes and cheat sheets
│   └── term-project-nyc-taxi/      #   Python package `taxifare`
└── projects/
    └── logistics-capstone/         # Part 2: package `logikit` + project template
```

## Quick start

```bash
# Term project
cd assets/term-project-nyc-taxi
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,map]"
pytest && taxifare run

# Capstone toolkit
cd projects/logistics-capstone
pip install -e ".[dev]" && pytest
```

R material: see [`assets/README.md#how-to-run`](assets/README.md#how-to-run).

## Skills shown

- **ML**: regression and classification (linear/regularised, kNN, NB, LDA/QDA, SVM, trees, RF, XGBoost), PCA and clustering, CV, nested CV, hyperparameter search
- **Statistics**: parametric, non-parametric and categorical hypothesis tests
- **Transport engineering**: queueing (M/M/N), Greenshields traffic flow, engineering economics (NPW, payback), domain feature engineering for taxi fares
- **Engineering practice**: packaged Python, CLI, pytest, ruff, reproducible pipelines, documented data cleaning
