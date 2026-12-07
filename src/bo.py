"""Bayesian optimization with the `bayesian-optimization` package (bayes_opt). B and the activation are given to it as
two continuous numbers; we round B and turn `act` into a category: floor(act) in {0,1,2} (the upper end 3.0 is clamped to 2)."""
import numpy as np
from bayes_opt import BayesianOptimization
from common import B_MIN, B_MAX, ACTS


def decode_bo(B, act):
    return int(np.clip(round(B), B_MIN, B_MAX)), ACTS[int(min(np.floor(act), len(ACTS) - 1))]


def run_bo(fit_fn, init_points=8, n_iter=32, seed=0, log=print, log_b=False, acq=None):
    """log_b=True: the package searches log2(B) in [4,10] instead of B in [16,1024] (B = 2**value).
    acq: None = package default (upper confidence bound, kappa 2.576), or an acquisition object from bayes_opt.acquisition."""
    cache, trace = {}, []
    lo, hi = (np.log2(B_MIN), np.log2(B_MAX)) if log_b else (B_MIN, B_MAX)

    def black_box(B, act):
        k = decode_bo(2 ** B if log_b else B, act)
        if k not in cache:
            cache[k] = fit_fn(*k)
        trace.append((*k, cache[k]))
        return cache[k]

    opt = BayesianOptimization(f=black_box, pbounds={"B": (lo, hi), "act": (0.0, float(len(ACTS)))},
                               random_state=seed, verbose=0, allow_duplicate_points=True,
                               **({"acquisition_function": acq} if acq is not None else {}))
    opt.maximize(init_points=init_points, n_iter=n_iter)
    # progress output (what the package prints in verbose mode): iteration, target, parameters
    log("iter | target | B | activation")
    best = -1
    for i, (B, a, f) in enumerate(trace, 1):
        mark = "  <- new best" if f > best else ""
        best = max(best, f)
        log(f"{i:4d} | {f:.4f} | {B:5d} | {a}{mark}")
    bB, ba = decode_bo(2 ** opt.max["params"]["B"] if log_b else opt.max["params"]["B"], opt.max["params"]["act"])
    return dict(trace=trace, best=(bB, ba), best_fit=float(opt.max["target"]), evals=len(cache), seed=seed,
                init_points=init_points, n_iter=n_iter)
