"""All figures -> figures/. Usage: python src/make_plots.py"""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results"); F = os.path.join(ROOT, "figures"); os.makedirs(F, exist_ok=True)
L = lambda n: json.load(open(os.path.join(R, n)))
COL = {"relu": "#1b7837", "sigmoid": "#c51b7d", "tanh": "#2166ac"}
ga, bo, fin, full, st = L("ga_main.json"), L("bo_main.json"), L("final.json"), L("grid_full.json"), L("study.json")
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3})

# 1 GA fitness per generation
g = np.arange(len(ga["avg"]))
fig, ax = plt.subplots(figsize=(5.2, 3.2)); ax.plot(g, ga["best"], "o-", label="highest fitness"); ax.plot(g, ga["avg"], "s--", label="average fitness")
ax.set_xlabel("generation"); ax.set_ylabel("validation macro-F1"); ax.set_title("Genetic algorithm: fitness per generation"); ax.legend(); fig.tight_layout(); fig.savefig(f"{F}/fig1_ga_fitness.png", dpi=200); plt.close()

# 2 final training curves
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for ax, k, nm in zip(axs, ("ga", "bo"), ("Genetic algorithm", "Bayesian optimization")):
    t = fin[k]["train_f1"]; ax.plot(range(1, len(t) + 1), t, "o-", ms=3)
    ax.set_title(f"{nm}\nB={fin[k]['B']}, {fin[k]['act']}, test F1 = {fin[k]['test_f1']:.4f}", fontsize=9); ax.set_xlabel("training epoch")
axs[0].set_ylabel("training macro-F1"); fig.tight_layout(); fig.savefig(f"{F}/fig2_final_training.png", dpi=200); plt.close()

# 3 BO progress
tr = bo["trace"]; v = [t[2] for t in tr]
fig, ax = plt.subplots(figsize=(5.2, 3.2)); ax.plot(range(1, len(v) + 1), v, "o", ms=4, label="F1 of each query"); ax.plot(range(1, len(v) + 1), np.maximum.accumulate(v), "-", label="best so far")
ax.axvline(8.5, color="gray", ls=":"); ax.text(8.7, .35, "random start | model-guided", fontsize=8)
ax.set_xlabel("iteration"); ax.set_ylabel("validation macro-F1"); ax.set_title("Bayesian optimization: progress"); ax.legend(loc="center right"); fig.tight_layout(); fig.savefig(f"{F}/fig3_bo_progress.png", dpi=200); plt.close()

# 4 NON-STANDARD: exact landscape with the points GA and BO looked at
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for a in COL:
    xs = [b for b, aa, _ in full if aa == a]; ys = [v for b, aa, v in full if aa == a]; ax.plot(xs, ys, color=COL[a], lw=1.2, label=f"{a} (all B, exact)")
for k, (B, a, v) in enumerate(ga["cache"]): ax.scatter(B, v, s=34, facecolors="none", edgecolors=COL[a], marker="o", lw=1.2, label="GA evaluated" if k == 0 else None)
for k, (B, a, v) in enumerate(tr): ax.scatter(B, v, s=26, color=COL[a], marker="x", lw=1.2, label="BO evaluated" if k == 0 else None)
ax.set_xscale("log"); ax.set_xlabel("batch size B (log scale)"); ax.set_ylabel("validation macro-F1"); ax.set_ylim(0, 1)
ax.set_title("The true landscape (3,024 runs) and where GA and BO searched"); ax.legend(fontsize=7, ncol=2, loc="lower left"); fig.tight_layout(); fig.savefig(f"{F}/fig4_landscape.png", dpi=200); plt.close()

# 5 NON-STANDARD: population over generations, colour = activation, size = age
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for gi, pop in enumerate(ga["pop"]):
    for (B, a, age, f) in pop:
        ax.scatter(gi + (np.random.default_rng(int(B)).random() - .5) * .35, B, s=14 + 22 * age, color=COL[a], alpha=.7, edgecolors="k", linewidths=.3)
ax.set_yscale("log"); ax.set_xlabel("generation"); ax.set_ylabel("batch size B (log scale)"); ax.set_title("Genetic algorithm population (colour = activation, size = age)")
for a in COL: ax.scatter([], [], color=COL[a], label=a)
ax.legend(fontsize=8, loc="upper right"); fig.tight_layout(); fig.savefig(f"{F}/fig5_ga_population.png", dpi=200); plt.close()

# 6 regret over 30 seeds
names = [("ga", "GA"), ("ga_noelite", "GA no elite"), ("bo", "BO default"), ("bo_log", "BO log2 B"), ("bo_log_ei", "BO log2 B + EI"), ("random", "random")]
fig, ax = plt.subplots(figsize=(7.2, 3.2)); ax.boxplot([st[k]["regret"] for k, _ in names], labels=[n for _, n in names], showmeans=True)
ax.set_yscale("symlog", linthresh=1e-3); ax.set_ylabel("regret = best F1 - found F1"); ax.set_title("30 seeds per method, about 40 evaluations each"); plt.setp(ax.get_xticklabels(), fontsize=8)
fig.tight_layout(); fig.savefig(f"{F}/fig6_regret.png", dpi=200); plt.close()
print("ok")
