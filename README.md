# Advanced ML - Assignment 4: AutoML (tuning batch size and activation)

Digits-only Federated EMNIST (10 classes), network 784-64-10, SGD, macro-F1. Tuned: batch size B (16-1024) and activation (relu/sigmoid/tanh).
Report: `report/report.pdf` (10 pages).

```
README.md, requirements.txt
report/report.pdf        the report (make_report.py builds it)
src/common.py            data (digits, 80/20 split), network, SGD training, macro-F1, the black box fitness(B, act)
src/ga.py                genetic algorithm from scratch (roulette, one-point crossover, age-based survivor selection)
src/bo.py                Bayesian optimization with the bayes_opt package
src/run_all.py           experiments: ga | bo | final | grid | full | multi
src/study.py             30-seed comparison of GA / BO variants / random search on the exact landscape
src/make_plots.py        all figures
tests/test_a4.py         46 edge-case and behaviour checks (writes tests/test_evidence.json)
results/  figures/       saved results (.json) and graphs
data/                    NOT included: put Canvas Assignment3-data/ here
```
Run from the main folder: `python src/run_all.py ga`, `bo`, `final`; `python src/study.py`; `python src/make_plots.py`; `python tests/test_a4.py`.
Results: GA B=26 relu, test F1 0.9620; BO B=37 relu, test F1 0.9639; exact best on validation B=32 relu.
