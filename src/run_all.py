"""Runs everything for the report. Usage: python src/run_all.py grid | ga | bo | multi | final
full  : every B in 16..1024 x 3 activations (3,024 runs, validation only) = the exact landscape
grid  : exhaustive grid (B in 16,32,..,1024 style list x 3 activations), the 'ground truth' landscape (uses validation only)
ga    : main GA run (seed 0)
bo    : main BO run (seed 0), prints the progress table
multi : GA and BO repeated with 5 seeds each (for the comparison / tests)
final : train chosen hyperparameters on train+val, evaluate on test (the only place the test set is used)
"""
import sys, os, json, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c
from ga import run_ga
from bo import run_bo

RES = os.path.join(c.ROOT, "results")
GRID_B = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]


def _f(k):
    return c.fitness(*k)


def pool_eval(pool):
    return lambda keys: pool.map(_f, keys)


def dump(name, obj):
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def ga_to_json(h):
    h = dict(h); h["cache"] = [[k[0], k[1], v] for k, v in h["cache"].items()]
    return h


if __name__ == "__main__":
    mode = sys.argv[1]
    t0 = time.time()
    if mode == "grid":
        keys = [(b, a) for a in c.ACTS for b in GRID_B]
        with Pool(18) as p:
            vals = p.map(_f, keys)
        dump("grid.json", [[b, a, v] for (b, a), v in zip(keys, vals)])
        for (b, a), v in zip(keys, vals):
            print(b, a, round(v, 4))
    elif mode == "full":
        keys = [(b, a) for a in c.ACTS for b in range(c.B_MIN, c.B_MAX + 1)]
        with Pool(18) as p:
            vals = p.map(_f, keys, chunksize=8)
        dump("grid_full.json", [[b, a, v] for (b, a), v in zip(keys, vals)])
        i = int(np.argmax(vals)); print("true optimum of the whole space:", keys[i], vals[i])
    elif mode == "ga":
        with Pool(18) as p:
            h = run_ga(None, seed=0, batch_eval=pool_eval(p))
        dump("ga_main.json", ga_to_json(h)); print("best", h["final_best"], h["final_best_fit"], "evals", h["evals"])
    elif mode == "bo":
        lines = []
        h = run_bo(c.fitness, seed=0, log=lambda s: (print(s), lines.append(s)))
        h["log"] = lines
        dump("bo_main.json", h); print("best", h["best"], h["best_fit"], "evals", h["evals"])
    elif mode == "multi":
        out = {"ga": [], "bo": []}
        with Pool(18) as p:
            for s in range(1, 6):
                h = run_ga(None, seed=s, batch_eval=pool_eval(p), log=lambda *_: None)
                out["ga"].append(ga_to_json(h)); print("ga", s, h["final_best"], round(h["final_best_fit"], 4), h["evals"])
        for s in range(1, 6):
            h = run_bo(c.fitness, seed=s, log=lambda *_: None)
            out["bo"].append(h); print("bo", s, h["best"], round(h["best_fit"], 4), h["evals"])
        dump("multi.json", out)
    elif mode == "final":
        ga = json.load(open(os.path.join(RES, "ga_main.json"))); bo = json.load(open(os.path.join(RES, "bo_main.json")))
        out = {}
        for name, (B, a) in (("ga", ga["final_best"]), ("bo", bo["best"])):
            r = c.final_train(B, a, seed=0)
            out[name] = dict(B=B, act=a, **r); print(name, B, a, "epochs", r["epochs"], "test F1", round(r["test_f1"], 4))
        dump("final.json", out)
    print("time", round(time.time() - t0, 1), "s")
