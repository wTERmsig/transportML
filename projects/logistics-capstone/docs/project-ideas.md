# Capstone candidates

Three directions for a transport and logistics internship portfolio. Each one combines:

- an **engineering model** from 2101-337 Transportation Engineering (already in `logikit`),
- an **ML component** from 2101-565 (see `../../../assets/README.md`), and
- a **decision with money attached**, because a logistics hiring manager reads results as cost, time and service level.

Choose one and delete the other two. The README template applies to any of them.

| | A. Dock-door & labour planning | B. Freight mode choice | C. Last-mile ETA + EV fleet |
|---|---|---|---|
| Business question | How many dock doors and crews per shift keep truck waiting under X minutes? | When should a shipment move by truck, rail or water? | How accurate can delivery ETAs be, and how many chargers does an EV fleet need? |
| Engineering model | M/M/N queue (`logikit.queueing`), total-cost trade-off | Fixed vs variable cost structure by mode, total logistics cost concept | M/M/N charging queue, fleet sizing, NPW of EV vs diesel (`logikit.econ`) |
| ML component | Forecast hourly truck arrivals (gradient boosting / time-series features) | Classifier for mode choice; explain with feature importance / SHAP | Regression for stop-to-stop travel time (reuses the NYC taxi pipeline) |
| Output | Shift-by-shift door/crew schedule + waiting-cost curve | Mode recommendation + cost and CO2 per tonne-km comparison | ETA model + charger count + 10-year NPW comparison |
| Data (check licence first) | Synthetic generator seeded with realistic arrival patterns, or a company dataset if an internship allows | US Commodity Flow Survey public-use microdata | Amazon Last Mile Routing Research Challenge dataset |
| Risk | Synthetic data must be defended | Data is US, not Thai; framing must say so | Large dataset; scope creep |

**Recommendation: C.** It reuses the strongest piece already built (the taxi fare pipeline), and the EV-charger queue is a lecture example (`tests/test_queueing.py::test_ev_charging_station_four_chargers`) that can scale up to a real fleet. It also touches three course topics (queueing, fleet sizing, project evaluation) instead of one. Choose A if you want a warehouse or 3PL internship specifically. That role is about dock and labour planning more than routing.

## Before you start (any option)

1. Write the one-sentence business question and the decision it changes.
2. Confirm the dataset licence allows a public repo; otherwise commit only a synthetic sample.
3. Fix the evaluation metric and a naive baseline before training anything.
4. Fill in `docs/knowledge-map.md` as you go, so the README's "What I applied" section writes itself.
