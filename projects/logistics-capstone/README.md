# Logistics capstone (working title)

> **Status: scaffold.** The topic is not chosen yet. See [`docs/project-ideas.md`](docs/project-ideas.md).
> The engineering toolkit in `src/logikit` is finished and tested; everything else is a template to fill in.

A transport and logistics portfolio project that combines closed-form engineering models from
**2101-337 Transportation Engineering** with ML from **2101-565 Data Analytics & ML in Transportation**.

---

## Quick start

```bash
cd projects/logistics-capstone
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest            # 18 tests, < 1 s
ruff check .      # lint
```

```python
from logikit.queueing import mmn, min_servers
from logikit.econ import npw, ap
from logikit.traffic import Greenshields

mmn(lam=6, mu=2, n_servers=4)          # EV chargers: rho=3, Q≈1.53, wait≈0.255 h
min_servers(lam=6, mu=2, max_wait=0.1) # chargers needed for <= 6 min average wait
npw(0.08, [-1_000_000] + [180_000] * 10)
Greenshields(u_f=100, k_j=120).capacity  # 3000 veh/h
```

## What's in `logikit`

| Module | Contents | Verified against |
|---|---|---|
| `queueing` | Poisson pmf, M/D/1, M/M/1, M/M/N, `min_servers` | L04 worked examples: toll booth (M/D/1 vs M/M/1), 4-charger EV station |
| `econ` | F/P, P/F, F/A, A/F, P/A, A/P, NPW, payback | standard interest-table values, factor identities |
| `traffic` | Greenshields speed/flow/capacity, two-regime densities, least-squares fit | closed-form capacity point, parameter recovery |

All rates are per unit time; keep λ and μ in the same unit. Unstable systems (ρ ≥ 1, or ρ/N ≥ 1) raise instead of returning negative queues.

## Layout

```
logistics-capstone/
├── README.md               ← this file; becomes the project write-up
├── pyproject.toml
├── src/logikit/            ← reusable engineering models (done)
├── tests/                  ← pytest; oracles are lecture worked examples
├── docs/
│   ├── project-ideas.md    ← three candidate topics + recommendation
│   └── knowledge-map.md    ← course topic → module → where it is used
├── data/
│   ├── raw/                ← untouched source data (git-ignored)
│   └── processed/          ← derived tables (git-ignored)
├── notebooks/              ← exploration only; move anything reused into src/
└── reports/figures/        ← committed figures referenced from this README
```

## Roadmap

- [x] Engineering toolkit with tests (queueing, economics, traffic flow)
- [ ] Choose topic (A / B / C in `docs/project-ideas.md`) and write the business question
- [ ] Data: source, licence check, `data/README` with download steps
- [ ] Baseline (naive rule) + metric fixed before modelling
- [ ] ML model with leak-free CV (reuse the pattern from `assets/term-project-nyc-taxi`)
- [ ] Engineering layer: turn predictions into a decision (servers, fleet, mode, NPW)
- [ ] CLI entry point + end-to-end smoke test on a small sample
- [ ] Fill in the write-up template below

---

## Write-up template (replace when the project is done)

### Problem
_One paragraph: who has the problem, what decision it affects, and what it costs today._

### Data
_Source, size, period, licence, and the cleaning rules with row counts per step._

### Approach
_Diagram or bullets: forecast → engineering model → decision. Name the baseline._

### Results
| Metric | Baseline | Model |
|---|---|---|
| | | |

_Then the decision: e.g. "4 chargers instead of 6 saves X THB over 10 years at MARR 8%, with average wait under 15 min."_

### What I applied
_Pull from `docs/knowledge-map.md`._

### Limitations & next steps
