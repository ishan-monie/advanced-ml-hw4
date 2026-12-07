"""Many-seed comparison of the search methods on the exact landscape (results/grid_full.json = the black box evaluated at
every B in 16..1024 for the 3 activations). The black box is deterministic, so looking its value up is the same as running it.
Methods (all given ~40 distinct evaluations): GA (age-based, with / without elite), BO (package default; search in log2 B; log2 B + expected improvement), random search.
Usage: python src/study.py
"""
import sys, os, json
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c
from ga import run_ga
from bo import run_bo

RES = os.path.join(c.ROOT, "results")


def table():
    return {(b, a): v for b, a, v in json.load(open(os.path.join(RES, "grid_full.json")))}


T = None


def lookup(B, a):
    return T[(int(B), a)]


def one(args):
    global T
    if T is None:
        T = table()
    method, seed = args
    q = lambda *_: None
    if method == "ga":
        h = run_ga(lookup, seed=seed, log=q); return method, seed, h["final_best_fit"], h["evals"], max(h["best"])
    if method == "ga_noelite":
        h = run_ga(lookup, seed=seed, elite=0, log=q); return method, seed, h["final_best_fit"], h["evals"], max(h["best"])
    if method in ("bo", "bo_log", "bo_log_ei"):
        from bayes_opt import acquisition as aq
        kw = {} if method == "bo" else dict(log_b=True)
        if method == "bo_log_ei":
            kw["acq"] = aq.ExpectedImprovement(xi=0.01)
        h = run_bo(lookup, seed=seed, init_points=8, n_iter=32, log=q, **kw)
        return method, seed, h["best_fit"], h["evals"], h["best_fit"]
    if method == "random":
        rng = np.random.default_rng(1000 + seed); seen = set()
        while len(seen) < 40:
            seen.add((int(rng.integers(c.B_MIN, c.B_MAX + 1)), c.ACTS[int(rng.integers(3))]))
        v = max(lookup(*k) for k in seen); return method, seed, v, 40, v
    raise ValueError(method)


if __name__ == "__main__":
    T = table(); opt = max(T.values()); n = 30
    jobs = [(m, s) for m in ("ga", "ga_noelite", "bo", "bo_log", "bo_log_ei", "random") for s in range(100, 100 + n)]
    with Pool(18) as p:
        res = p.map(one, jobs)
    out = {}
    for m in ("ga", "ga_noelite", "bo", "bo_log", "bo_log_ei", "random"):
        r = [x for x in res if x[0] == m]; reg = np.array([opt - x[2] for x in r])
        out[m] = dict(regret=reg.tolist(), mean_regret=float(reg.mean()), median_regret=float(np.median(reg)), frac_within_0005=float(np.mean(reg < 0.005)),
                      worst=float(reg.max()), mean_evals=float(np.mean([x[3] for x in r])))
        print(f"{m:11s} mean regret {reg.mean():.4f}  median {np.median(reg):.4f}  within 0.005 of best: {np.mean(reg < 0.005):.0%}  worst {reg.max():.3f}  evals {np.mean([x[3] for x in r]):.1f}")
    out["optimum"] = opt
    json.dump(out, open(os.path.join(RES, "study.json"), "w"), indent=1)
