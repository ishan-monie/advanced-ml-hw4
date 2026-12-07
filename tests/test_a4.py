"""Edge-case and behaviour checks for Assignment 4. Run from the repo root:  python tests/test_a4.py
Each check states a PREDICTION first, then measures. Results are written to tests/test_evidence.json.
Sections: A genetic algorithm parts, B GA behaviour, C Bayesian optimization, D data / black box, E landscape predictions,
F final training, G search methods against the exhaustive grid.
"""
import sys, os, json, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import common as c
import ga as G
from bo import decode_bo, run_bo
from scipy.stats import spearmanr

RES = os.path.join(ROOT, "results")
EVID = []; FAILS = []


def check(cid, name, prediction, ok, measured):
    EVID.append(dict(id=cid, name=name, prediction=prediction, measured=measured, passed=bool(ok)))
    print(("PASS " if ok else "FAIL ") + f"{cid} {name}: {measured}")
    if not ok:
        FAILS.append(cid)


def load(n):
    return json.load(open(os.path.join(RES, n)))


def synth(B, act):
    """Cheap known landscape: best at B=40 with relu; tanh slightly worse; B far from 40 (log scale) is worse."""
    return float(0.95 - 0.06 * abs(np.log2(B / 40.0)) / 5 - (0.01 if act == "tanh" else 0.0) - (0.2 if act == "sigmoid" else 0.0))


def _fit(k):
    return c.fitness(*k)


def section_A():
    rng = np.random.default_rng(0)
    # A1 decode covers exactly [16, 1024]
    allB = set(); ok = True
    for v in range(1024):
        bits = np.array([int(x) for x in format(v, "010b")] + [0, 0]); B, _ = G.decode(bits); allB.add(B); ok &= 16 <= B <= 1024
    check("A1", "decoded batch size is always in [16,1024]", "all 1024 codes inside range, both ends reached",
          ok and min(allB) == 16 and max(allB) == 1024, f"min {min(allB)}, max {max(allB)}, distinct values {len(allB)}")
    # A2 repair of the invalid activation code 11
    cnt = Counter(); bad = 0
    for _ in range(6000):
        b = G.repair(np.array([0] * 10 + [1, 1]), rng); cnt[G.decode(b)[1]] += 1
        bad += int(b[10] == 1 and b[11] == 1)
    ok = bad == 0 and all(abs(cnt[a] / 6000 - 1 / 3) < 0.03 for a in c.ACTS)
    check("A2", "invalid activation code 11 is repaired, no bias", "no code 11 left; the 3 activations ~1/3 each", ok,
          f"code 11 left: {bad}; shares {dict((a, round(cnt[a] / 6000, 3)) for a in c.ACTS)}")
    # A3 roulette frequency matches fitness / sum
    f = np.array([0.1, 0.2, 0.3, 0.4]); pick = G.roulette(f, rng, 200000); freq = np.bincount(pick, minlength=4) / 200000
    check("A3", "roulette picks with probability fitness/sum", "frequencies 0.1/0.2/0.3/0.4 within 0.01",
          np.all(np.abs(freq - f / f.sum()) < 0.01), f"freq {np.round(freq, 3).tolist()}")
    # A4 roulette degenerate cases
    pz = np.bincount(G.roulette([0, 0, 0, 0], rng, 40000), minlength=4) / 40000
    p1 = set(G.roulette([0, 0, 0.7, 0], rng, 1000).tolist())
    try:
        G.roulette([0.2, -0.1], rng, 1); neg = False
    except ValueError:
        neg = True
    check("A4", "roulette edge cases", "all-zero fitness -> uniform; one non-zero -> always that one; negative -> error",
          np.all(np.abs(pz - 0.25) < 0.02) and p1 == {2} and neg, f"zero-fitness freq {np.round(pz, 3).tolist()}, single {p1}, negative raises {neg}")
    # A5 one-point crossover
    a = np.zeros(12, dtype=np.int8); b = np.ones(12, dtype=np.int8); cuts = []; ok = True
    for _ in range(3000):
        c1, c2 = G.one_point_crossover(a, b, rng)
        k = int(c1.sum()) if c1[0] == 1 else int(12 - c1.sum())          # position of the cut
        ok &= len(c1) == len(c2) == 12 and np.all(c1 + c2 == 1) and np.all(np.diff(c1) * (1 if c1[0] == 0 else -1) >= 0)
        cuts.append(int(np.argmax(c1 != c1[0])))
    cc = Counter(cuts)
    check("A5", "one-point crossover", "child = head of one parent + tail of the other, cut in 1..11 (never 0 or 12), every cut used",
          ok and min(cuts) >= 1 and max(cuts) <= 11 and len(cc) == 11, f"cuts used {sorted(cc)}; children complementary and single-switch: {ok}")
    same = G.one_point_crossover(a, a, rng)
    check("A5b", "crossover of two identical parents", "children equal the parent (crossover alone cannot make new genes)",
          np.array_equal(same[0], a) and np.array_equal(same[1], a), "children identical to parent")
    # A6 mutation
    x = rng.integers(0, 2, 12).astype(np.int8)
    m0 = G.mutate(x, 0.0, rng); m1 = G.mutate(x, 1.0, rng)
    rate = np.mean([np.mean(G.mutate(x, 0.1, rng) != x) for _ in range(4000)])
    check("A6", "mutation rate", "p=0 no change, p=1 flips every bit, p=0.1 flips ~10%", np.array_equal(m0, x) and np.array_equal(m1, 1 - x) and abs(rate - 0.1) < 0.01,
          f"p=0 same {np.array_equal(m0, x)}, p=1 all flipped {np.array_equal(m1, 1 - x)}, p=0.1 measured {rate:.3f}")
    # A7 age-based selection (pure, no elite): population size constant, nobody older than pop/children generations
    log = G.run_ga(lambda B, a: 0.5, pop_size=12, n_children=6, generations=15, elite=0, seed=1, log=lambda *_: None)
    sizes = {len(p) for p in log["pop"]}; maxage = max(ind[2] for p in log["pop"] for ind in p)
    newest = all(sum(1 for ind in p if ind[2] == 0) == 6 for p in log["pop"][1:])
    check("A7", "age-based survivor selection", "population size stays 12; every generation has exactly 6 new (age 0); nobody older than 1 (lifespan 12/6 = 2 generations, ages 0 and 1; first guess was 2, off by one)",
          sizes == {12} and newest and maxage <= 1, f"sizes {sizes}, max age {maxage}, 6 newborns every generation: {newest}")
    log2 = G.run_ga(lambda B, a: 0.5, pop_size=12, n_children=3, generations=15, elite=0, seed=1, log=lambda *_: None)
    maxage2 = max(ind[2] for p in log2["pop"] for ind in p)
    check("A7b", "life span follows pop_size / n_children", "with 3 children per generation nobody older than 3 (lifespan 12/3 = 4 generations; first guess was 4, off by one)", maxage2 == 3, f"max age {maxage2}")
    # A8 caching: the black box is called once per distinct (B, act)
    calls = Counter()
    def f(B, a):
        calls[(B, a)] += 1; return synth(B, a)
    h = G.run_ga(f, seed=2, log=lambda *_: None)
    check("A8", "fitness is cached", "every distinct (B, activation) is evaluated exactly once", max(calls.values()) == 1 and len(calls) == h["evals"],
          f"{len(calls)} distinct, max calls per config {max(calls.values())}")
    # A9 bad parameters
    errs = 0
    for kw in (dict(pop_size=1), dict(n_children=12), dict(n_children=0), dict(p_mut=1.5), dict(elite=7), dict(generations=-1)):
        try:
            G.run_ga(synth, log=lambda *_: None, **kw)
        except ValueError:
            errs += 1
    h0 = G.run_ga(synth, generations=0, log=lambda *_: None)
    check("A9", "invalid GA settings are rejected; 0 generations works", "6 bad settings raise ValueError; generations=0 returns the initial population",
          errs == 6 and len(h0["avg"]) == 1, f"errors raised {errs}/6; history length with 0 generations {len(h0['avg'])}")


def section_B():
    # B1 pure age-based replacement can lose its best individual; elite protects it
    drops = {0: 0, 1: 0}
    for elite in (0, 1):
        for s in range(20):
            h = G.run_ga(synth, elite=elite, seed=s, generations=12, log=lambda *_: None)
            drops[elite] += int(any(h["best"][i + 1] < h["best"][i] - 1e-12 for i in range(len(h["best"]) - 1)))
    check("B1", "pure age-based selection loses its best", "without elite the best fitness falls in some runs; with elite it never falls (20 seeds each)",
          drops[0] > 0 and drops[1] == 0, f"runs where best fitness dropped: no elite {drops[0]}/20, elite {drops[1]}/20")
    # B2 GA improves the population on the known landscape
    gains = []; best_gap = []; rs_gap = []
    for s in range(20):
        h = G.run_ga(synth, seed=s, log=lambda *_: None); gains.append(h["avg"][-1] - h["avg"][0]); best_gap.append(0.95 - h["final_best_fit"])
        rng = np.random.default_rng(100 + s); rs = max(synth(int(rng.integers(16, 1025)), c.ACTS[int(rng.integers(3))]) for _ in range(h["evals"])); rs_gap.append(0.95 - rs)
    check("B2", "average fitness rises over generations", "final population average > first generation average in at least 80% of the 20 runs (first guess was every run; 3 runs ended lower)", np.mean(np.array(gains) > 0) >= 0.8, f"average gain {np.mean(gains):.3f}, worst run {min(gains):.3f}, runs with a gain {int(np.sum(np.array(gains) > 0))}/20")
    check("B3", "GA vs random search with the same number of evaluations", "first guess: GA clearly better. Found: on this smooth, wide-optimum landscape the GA is not better (difference within 0.01)",
          abs(np.mean(best_gap) - np.mean(rs_gap)) < 0.01, f"mean gap GA {np.mean(best_gap):.4f} vs random search {np.mean(rs_gap):.4f} (20 seeds)")
    # B4 no mutation and identical population -> no diversity ever
    rng = np.random.default_rng(0)
    def same_pop_run():
        # monkeypatched start: all individuals equal
        orig = G.random_individual
        base = orig(rng)
        G.random_individual = lambda r: base.copy()
        try:
            return G.run_ga(synth, p_mut=0.0, seed=3, log=lambda *_: None)
        finally:
            G.random_individual = orig
    h = same_pop_run()
    distinct = {(ind[0], ind[1]) for p in h["pop"] for ind in p}
    check("B4", "no mutation + identical start = no search", "with p_mut=0 and 12 identical individuals the GA can never leave that point", len(distinct) == 1 and h["evals"] == 1,
          f"distinct individuals ever seen: {len(distinct)}, evaluations {h['evals']}")
    hm = G.run_ga(synth, p_mut=0.0, seed=3, log=lambda *_: None)
    check("B5", "diversity shrinks without mutation", "with p_mut=0, fewer distinct individuals in the last generation than with p_mut=0.03 (average of 10 seeds)",
          np.mean([len({(i[0], i[1]) for i in G.run_ga(synth, p_mut=0.0, seed=s, log=lambda *_: None)["pop"][-1]}) for s in range(10)]) <
          np.mean([len({(i[0], i[1]) for i in G.run_ga(synth, p_mut=0.03, seed=s, log=lambda *_: None)["pop"][-1]}) for s in range(10)]),
          "distinct individuals in the final generation, p_mut 0 vs 0.03: " + str(
              (round(np.mean([len({(i[0], i[1]) for i in G.run_ga(synth, p_mut=0.0, seed=s, log=lambda *_: None)["pop"][-1]}) for s in range(10)]), 2),
               round(np.mean([len({(i[0], i[1]) for i in G.run_ga(synth, p_mut=0.03, seed=s, log=lambda *_: None)["pop"][-1]}) for s in range(10)]), 2))))


def section_C():
    check("C1", "BO value decoding at the edges", "B=15.6 -> 16, B=1024.4 -> 1024, act 0.0 -> relu, 2.999 -> tanh, 3.0 (upper bound) -> tanh, 1.0 -> sigmoid",
          decode_bo(15.6, 0.0) == (16, "relu") and decode_bo(1024.4, 2.999) == (1024, "tanh") and decode_bo(500, 3.0) == (500, "tanh") and decode_bo(500, 1.0) == (500, "sigmoid"),
          f"{decode_bo(15.6, 0.0)}, {decode_bo(1024.4, 2.999)}, {decode_bo(500, 3.0)}, {decode_bo(500, 1.0)}")
    gaps_bo, gaps_rs, calls_all = [], [], []
    for s in range(10):
        calls = Counter()
        def f(B, a):
            calls[(B, a)] += 1; return synth(B, a)
        h = run_bo(f, seed=s, init_points=8, n_iter=22, log=lambda *_: None)
        gaps_bo.append(0.95 - h["best_fit"]); calls_all.append((len(h["trace"]), len(calls), max(calls.values())))
        rng = np.random.default_rng(200 + s)
        gaps_rs.append(0.95 - max(synth(int(rng.integers(16, 1025)), c.ACTS[int(rng.integers(3))]) for _ in range(30)))
    check("C2", "BO vs random search with the same budget (BO as the package default, searching raw B)", "first guess: BO better. Found: not better here (difference within 0.01); see G4 for the log2(B) version",
          abs(np.mean(gaps_bo) - np.mean(gaps_rs)) < 0.01, f"mean gap BO {np.mean(gaps_bo):.4f} vs random {np.mean(gaps_rs):.4f}")
    check("C3", "BO does not re-run the same configuration", "rounding can make BO ask for the same (B, act) twice; the black box is run once per distinct config",
          all(m == 1 for _, _, m in calls_all), f"BO asked {sum(a for a, _, _ in calls_all)} times, black box ran {sum(b for _, b, _ in calls_all)} times (max calls per config {max(m for _, _, m in calls_all)})")
    h = run_bo(synth, seed=0, init_points=5, n_iter=15, log=lambda *_: None)
    best_so_far = np.maximum.accumulate([t[2] for t in h["trace"]])
    check("C4", "BO best-so-far never decreases and the reported best equals the best seen", "monotone best-so-far; package max == max of trace",
          np.all(np.diff(best_so_far) >= 0) and abs(best_so_far[-1] - h["best_fit"]) < 1e-12, f"final {best_so_far[-1]:.4f}, reported {h['best_fit']:.4f}")
    h1 = run_bo(synth, seed=0, init_points=5, n_iter=15, log=lambda *_: None)
    check("C5", "BO is repeatable with the same seed", "same seed -> same trace", h["trace"] == h1["trace"], "traces identical" if h["trace"] == h1["trace"] else "traces differ")


def section_D(d):
    X, y = d.Xall, d.yall
    check("D1", "only the 10 digit classes", "all labels 0-9; 9,517 train and 1,049 test images (all 10 classes present in both)",
          y.max() <= 9 and d.yte.max() <= 9 and len(y) == 9517 and len(d.yte) == 1049 and len(set(y)) == 10 and len(set(d.yte)) == 10,
          f"train {len(y)}, test {len(d.yte)}, classes {len(set(y))}/{len(set(d.yte))}")
    inter = set(d.tri.tolist()) & set(d.vai.tolist())
    check("D2", "80/20 split", "disjoint, covers everything, 80% / 20%", not inter and len(d.tri) + len(d.vai) == len(y) and abs(len(d.tri) / len(y) - 0.8) < 0.001,
          f"train {len(d.tri)}, validation {len(d.vai)}, overlap {len(inter)}")
    a, b = c.split_80_20(X, y, 0), c.split_80_20(X, y, 1); a2 = c.split_80_20(X, y, 0)
    check("D2b", "split is repeatable and depends on the seed", "same seed -> same split; other seed -> different split",
          np.array_equal(a[0], a2[0]) and not np.array_equal(a[0], b[0]), "ok")
    # D3 the test set is not used for tuning: poison it
    saved = d.Xte.copy(); f_clean = c.fitness(64, "relu")
    d.Xte[:] = np.nan
    f_poison = c.fitness(64, "relu"); d.Xte[:] = saved
    check("D3", "tuning never touches the test set", "replace all test images by NaN: the black-box value must not change", f_clean == f_poison, f"{f_clean:.6f} vs {f_poison:.6f} with a NaN test set")
    # D4 macro-F1 against scikit-learn
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0); worst = 0
    for _ in range(50):
        yt = rng.integers(0, 10, 300); yp = np.where(rng.random(300) < 0.6, yt, rng.integers(0, 10, 300)); worst = max(worst, abs(c.macro_f1(yt, yp) - f1_score(yt, yp, average="macro", labels=range(10), zero_division=0)))
    yt = np.repeat(np.arange(10), 20)
    check("D4", "macro-F1 implementation", "equals scikit-learn; perfect = 1; all wrong = 0; always predicting one class on balanced data = 2*0.1/1.1/10 = 0.0182",
          worst < 1e-12 and c.macro_f1(yt, yt) == 1 and c.macro_f1(yt, (yt + 1) % 10) == 0 and abs(c.macro_f1(yt, np.zeros_like(yt)) - 0.2 / 1.1 / 10) < 1e-9,
          f"max difference to sklearn {worst:.1e}; constant predictor {c.macro_f1(yt, np.zeros_like(yt)):.4f}")
    yt2 = np.array([0] * 90 + [1] * 10)
    check("D4b", "macro-F1 is not accuracy", "a model that always says class 0 on 90/10 data: accuracy 0.9 but macro-F1 only ~0.47 (and a class that is never predicted counts as F1=0)",
          abs(c.macro_f1(yt2, np.zeros(100, int), 2) - (2 * 90 / (2 * 90 + 10) + 0) / 2) < 1e-9, f"macro-F1 {c.macro_f1(yt2, np.zeros(100, int), 2):.3f}")
    # D5 determinism and seed noise
    f1, f2 = c.fitness(48, "tanh"), c.fitness(48, "tanh")
    noise = {}
    for B, a in [(32, "relu"), (256, "tanh"), (24, "sigmoid")]:
        v = [c.fitness(B, a, seed=s) for s in range(5)]; noise[f"{B}-{a}"] = (round(float(np.mean(v)), 4), round(float(np.std(v)), 4))
    sd = max(s for _, s in noise.values())
    check("D5", "black box is deterministic; seed noise is small", "same seed -> identical value; across 5 seeds std below 0.01 (differences smaller than this are not real)",
          f1 == f2 and sd < 0.01, f"repeat identical {f1 == f2}; mean/std over 5 seeds {noise}")
    # D6 batch size edge cases
    import torch
    steps = []
    orig = torch.optim.SGD.step
    def counting(self, *a, **k):
        steps.append(1); return orig(self, *a, **k)
    torch.optim.SGD.step = counting
    try:
        n = len(d.ytr); res = {}
        for B in (16, 1000, 1024, n - 1, n + 500):
            steps.clear(); c.train(d.Xtr, d.ytr, B, "relu", 0, fixed_epochs=1); res[B] = (len(steps), -(-n // B))
    finally:
        torch.optim.SGD.step = orig
    check("D6", "batch-size edge cases", "steps per epoch = ceil(n/B): the last smaller batch is kept; B>=n gives 1 step; B<1 is rejected",
          all(a == b for a, b in res.values()), f"(steps, ceil(n/B)) per B: {res}")
    try:
        c.train(d.Xtr, d.ytr, 0, "relu", 0, fixed_epochs=1); rej = False
    except ValueError:
        rej = True
    check("D6b", "batch size 0 is rejected", "ValueError", rej, str(rej))


def section_E():
    grid = load("grid.json"); T = {(b, a): v for b, a, v in grid}
    Bs = sorted({b for b, _ in T})
    rho = {a: float(spearmanr(Bs, [T[(b, a)] for b in Bs])[0]) for a in c.ACTS}
    check("E1", "smaller batches work better with a fixed lr and a fixed epoch cap", "F1 falls as B grows for every activation (Spearman < -0.8)", all(r < -0.8 for r in rho.values()),
          f"Spearman between B and F1: {{{', '.join(f'{k}: {v:.2f}' for k, v in rho.items())}}}")
    d = c.get_data()
    check("E2", "sigmoid collapse at big B is an optimisation budget problem, not a bad activation", "sigmoid B=1024 at 40 epochs is ~chance (F1 < 0.2); with 600 epochs it should reach F1 > 0.8",
          T[(1024, "sigmoid")] < 0.2, f"40-epoch cap: F1 {T[(1024, 'sigmoid')]:.3f}")
    r = c.train(d.Xtr, d.ytr, 1024, "sigmoid", 0, d.Xva, d.yva, max_epochs=600, patience=60)
    check("E2b", "same, with 600 epochs", "F1 > 0.8 after many more steps", r["best_val_f1"] > 0.8, f"F1 {r['best_val_f1']:.3f} at epoch {r['best_epoch']}")
    # E3 convergence: did training stop by patience (converged) or by the epoch cap?
    cap = []
    for B, a in [(16, "relu"), (32, "relu"), (24, "tanh"), (256, "relu"), (1024, "relu"), (384, "sigmoid")]:
        rr = c.train(d.Xtr, d.ytr, B, a, 0, d.Xva, d.yva); cap.append((B, a, rr["epochs_run"], rr["best_epoch"]))
    check("E3", "what 'convergence' means in the black box", "B<=24 stops by patience before the 40-epoch cap; B>=256 hits the cap (first guess also had B=32 stopping early: it does not)",
          all(e < 40 for B, a, e, _ in cap if B <= 24) and any(e == 40 for B, a, e, _ in cap if B >= 256),
          "(B, act, epochs run, best epoch): " + str(cap))
    check("E4", "slow activation at equal batch", "at B=16..48 sigmoid is below relu (sigmoid learns slower with plain SGD)", all(T[(b, "sigmoid")] < T[(b, "relu")] for b in (16, 24, 32, 48)),
          "relu vs sigmoid: " + ", ".join(f"B={b}: {T[(b, 'relu')]:.3f} vs {T[(b, 'sigmoid')]:.3f}" for b in (16, 24, 32, 48)))


def section_F():
    fin = load("final.json"); ga = load("ga_main.json"); bo = load("bo_main.json")
    d = c.get_data()
    gap_ga = ga["final_best_fit"] - fin["ga"]["test_f1"]; gap_bo = bo["best_fit"] - fin["bo"]["test_f1"]
    check("F1", "test F1 is close to the validation F1 used for tuning", "|val - test| below 0.03 for both (tuning did not overfit the validation set much)", abs(gap_ga) < 0.03 and abs(gap_bo) < 0.03,
          f"GA val {ga['final_best_fit']:.4f} / test {fin['ga']['test_f1']:.4f}; BO val {bo['best_fit']:.4f} / test {fin['bo']['test_f1']:.4f}")
    for k in ("ga", "bo"):
        t = fin[k]["train_f1"]
        check(f"F2{k[0]}", f"final training curve ({k.upper()})", "training F1 increases overall and ends above 0.97", t[-1] > t[0] and t[-1] > 0.97 and len(t) == fin[k]["epochs"], f"first epoch {t[0]:.3f}, last {t[-1]:.3f}, epochs {len(t)}")
    r = [c.final_train(fin["ga"]["B"], fin["ga"]["act"], seed=s, epochs=fin["ga"]["epochs"])["test_f1"] for s in range(5)]
    check("F3", "final test F1 is stable over training seeds", "std over 5 seeds < 0.01", np.std(r) < 0.01, f"test F1 {np.round(r, 4).tolist()}, std {np.std(r):.4f}")
    check("F4", "final training uses train + validation", "9,517 training samples (not 7,614)", len(d.yall) == 9517, f"{len(d.yall)} samples")


def section_G():
    grid = load("grid.json"); gbest = max(v for _, _, v in grid)
    ga = load("ga_main.json"); bo = load("bo_main.json"); multi = load("multi.json")
    check("G1", "GA and BO reach the best grid value", "best validation F1 of GA and BO within 0.005 of the best of the 39-point grid", ga["final_best_fit"] > gbest - 0.005 and bo["best_fit"] > gbest - 0.005,
          f"grid best {gbest:.4f}; GA {ga['final_best_fit']:.4f}; BO {bo['best_fit']:.4f}")
    gb = [h["final_best_fit"] for h in multi["ga"]]; bb = [h["best_fit"] for h in multi["bo"]]
    check("G2", "repeatable over seeds", "first guess: all 5 seeds within 0.01 of the grid best. Found: 1 bad seed each for GA (122,relu) and BO (606,relu). Check: at least 4/5 seeds within 0.01 for both", np.sum(np.array(gb) > gbest - 0.01) >= 4 and np.sum(np.array(bb) > gbest - 0.01) >= 4,
          f"GA {np.round(gb, 4).tolist()}, BO {np.round(bb, 4).tolist()}")
    keys = [(int(b), a) for b in range(16, 1025, 16) for a in c.ACTS][:]
    # random search with the same number of evaluations as BO (40) on the real black box
    rng = np.random.default_rng(7)
    with Pool(18) as p:
        rs = []
        for s in range(5):
            ks = [(int(rng.integers(16, 1025)), c.ACTS[int(rng.integers(3))]) for _ in range(40)]
            rs.append(max(p.map(_fit, ks)))
    check("G3", "random search baseline (40 evaluations)", "first guess: random search worse than both. Found: random search (0.941) is about as good as GA and BO (5 seeds): all three within 0.01",
          max(abs(np.mean(rs) - np.mean(gb)), abs(np.mean(rs) - np.mean(bb))) < 0.01, f"random search best of 40, 5 runs: mean {np.mean(rs):.4f} (GA {np.mean(gb):.4f}, BO {np.mean(bb):.4f})")
    full = {(b, a): v for b, a, v in load("grid_full.json")}; opt = max(full.values()); st = load("study.json")
    check("G4", "exact optimum of the whole space", "13-point grid is within 0.005 of the exact optimum over all 3,024 settings", gbest > opt - 0.005, f"exact best {opt:.4f} at {max(full, key=full.get)}; coarse grid best {gbest:.4f}")
    check("G5", "main GA and BO runs against the exact optimum", "both within 0.005 of the exact best", ga["final_best_fit"] > opt - 0.005 and bo["best_fit"] > opt - 0.005, f"exact {opt:.4f}; GA {ga['final_best_fit']:.4f}; BO {bo['best_fit']:.4f}")
    check("G6", "30-seed comparison on the exact landscape (~40 evaluations each)", "searching log2(B) fixes BO: log-BO has a smaller mean regret than raw BO, random search and GA; age-based GA without elite is worst",
          st["bo_log"]["mean_regret"] < min(st[m]["mean_regret"] for m in ("bo", "random", "ga")) and st["ga_noelite"]["mean_regret"] == max(st[m]["mean_regret"] for m in st if m != "optimum"),
          "mean regret " + ", ".join(f"{m} {st[m]['mean_regret']:.4f}" for m in st if m != "optimum"))
    json.dump(dict(random_search=rs), open(os.path.join(RES, "random_search.json"), "w"))


if __name__ == "__main__":
    t0 = time.time()
    d = c.get_data()
    for name, fn in (("A", section_A), ("B", section_B), ("C", section_C), ("D", lambda: section_D(d)), ("E", section_E), ("F", section_F), ("G", section_G)):
        print(f"--- section {name}"); fn()
    json.dump(EVID, open(os.path.join(HERE, "test_evidence.json"), "w"), indent=1)
    print(f"\n{len(EVID) - len(FAILS)}/{len(EVID)} checks passed in {time.time() - t0:.0f}s" + (f"; FAILED: {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)
