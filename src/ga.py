"""Genetic algorithm written from scratch: bit-string individuals, roulette selection, one-point crossover, age-based survivor selection.

Individual = 12 bits: 10 bits for the batch size, 2 bits for the activation.
  B   = 16 + round(v * (1024-16) / 1023), v = integer value of the 10 bits  (always inside [16, 1024])
  act = bits 00 -> relu, 01 -> sigmoid, 10 -> tanh. Code 11 does not exist: it is repaired (see `repair`).
Each generation: `n_children` children are made by roulette parents + one-point crossover + bit-flip mutation, and the
same number of OLDEST individuals are removed (age-based; optionally the `elite` fittest are exempt). Every survivor gets older by 1, children start at age 0.
"""
import numpy as np
from common import B_MIN, B_MAX, ACTS

NB_B, NB_A = 10, 2
L = NB_B + NB_A


def decode(bits):
    bits = np.asarray(bits)
    v = int("".join(str(int(b)) for b in bits[:NB_B]), 2)
    B = B_MIN + int(round(v * (B_MAX - B_MIN) / (2 ** NB_B - 1)))
    a = int("".join(str(int(b)) for b in bits[NB_B:]), 2)
    return B, ACTS[a]


def repair(bits, rng):
    """Activation code 11 is not valid: redraw the two activation bits uniformly from the 3 valid codes."""
    bits = np.array(bits, dtype=np.int8)
    if bits[NB_B] == 1 and bits[NB_B + 1] == 1:
        bits[NB_B:] = [[0, 0], [0, 1], [1, 0]][rng.integers(3)]
    return bits


def random_individual(rng):
    return repair(rng.integers(0, 2, L), rng)


def roulette(fits, rng, k):
    """Pick k indices with probability fitness / sum(fitness). If the sum is 0 (all fitness 0) pick uniformly."""
    f = np.asarray(fits, dtype=float)
    if np.any(f < 0):
        raise ValueError("roulette needs non-negative fitness")
    s = f.sum()
    p = np.full(len(f), 1.0 / len(f)) if s <= 0 else f / s
    return rng.choice(len(f), size=k, p=p)


def one_point_crossover(a, b, rng):
    """Cut both parents at the same random point 1..L-1 and swap the tails."""
    c = int(rng.integers(1, L))
    return np.concatenate([a[:c], b[c:]]), np.concatenate([b[:c], a[c:]])


def mutate(bits, p, rng):
    flip = rng.random(len(bits)) < p
    return np.where(flip, 1 - bits, bits).astype(np.int8)


def run_ga(fit_fn, pop_size=12, n_children=6, generations=12, p_cross=0.9, p_mut=0.03, elite=1, seed=0, batch_eval=None, log=print):
    """fit_fn(B, act) -> fitness. batch_eval(list of (B,act)) -> list of fitness (optional, used to evaluate in parallel).
    Returns dict with per-generation history. Fitness values are cached by (B, act): the black box is deterministic."""
    if pop_size < 2 or not (1 <= n_children < pop_size):
        raise ValueError("need pop_size >= 2 and 1 <= n_children < pop_size (otherwise nobody survives a generation)")
    if not (0 <= p_mut <= 1 and 0 <= p_cross <= 1) or generations < 0 or not (0 <= elite < pop_size - n_children + 1):
        raise ValueError("bad GA parameters")
    rng = np.random.default_rng(seed)
    cache = {}

    def evaluate(inds):
        keys = [decode(i) for i in inds]
        todo = list(dict.fromkeys(k for k in keys if k not in cache))
        if todo:
            vals = batch_eval(todo) if batch_eval else [fit_fn(*k) for k in todo]
            for k, v in zip(todo, vals):
                cache[k] = v
        return [cache[k] for k in keys]

    pop = [random_individual(rng) for _ in range(pop_size)]
    ages = [0] * pop_size
    fits = evaluate(pop)
    hist = dict(avg=[], best=[], best_ind=[], pop=[], n_unique=[])

    def record(g):
        hist["avg"].append(float(np.mean(fits))); hist["best"].append(float(np.max(fits)))
        hist["best_ind"].append(decode(pop[int(np.argmax(fits))]))
        hist["pop"].append([(*decode(p), a, f) for p, a, f in zip(pop, ages, fits)])
        hist["n_unique"].append(len(cache))
        log(f"gen {g:2d}  avg {hist['avg'][-1]:.4f}  best {hist['best'][-1]:.4f}  {hist['best_ind'][-1]}  evaluated so far {len(cache)}")

    record(0)
    for g in range(1, generations + 1):
        kids = []
        while len(kids) < n_children:
            i, j = roulette(fits, rng, 2)
            a, b = pop[i].copy(), pop[j].copy()
            if rng.random() < p_cross:
                a, b = one_point_crossover(a, b, rng)
            for c in (a, b):
                if len(kids) < n_children:
                    kids.append(repair(mutate(c, p_mut, rng), rng))
        kfit = evaluate(kids)
        ages = [a + 1 for a in ages]
        # age-based survivor selection: drop the n_children oldest (ties broken at random)
        # elite=1: the single fittest individual is exempt from the age rule (otherwise it dies of old age like the others)
        protected = set(np.argsort(fits)[::-1][:elite].tolist()) if elite else set()
        order = sorted((i for i in range(len(pop)) if i not in protected), key=lambda i: (-ages[i], rng.random()))
        drop = set(order[:n_children])
        keep = [i for i in range(len(pop)) if i not in drop]
        pop = [pop[i] for i in keep] + kids
        fits = [fits[i] for i in keep] + kfit
        ages = [ages[i] for i in keep] + [0] * len(kids)
        record(g)
    k = int(np.argmax(fits))
    hist.update(final_best=decode(pop[k]), final_best_fit=float(fits[k]), cache=cache,
                evals=len(cache), seed=seed)
    return hist
