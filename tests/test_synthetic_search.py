# tests/test_synthetic_search.py - Do GA and BO actually find a KNOWN optimum?
# The real fitness (val F1) is expensive and noisy and its true optimum is unknown,
# so we plug a cheap synthetic fitness with a known optimum into the SAME
# run_ga / BO code and compare against random search and against ablations.
# Usage (from the project root):  python tests/test_synthetic_search.py
import os
import random
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bayes_opt import BayesianOptimization

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ga import run_ga, ACT_LIST

B_STAR, ACT_STAR = 200, "tanh"                     # known optimum
ACT_SCALE = {"relu": 0.85, "sigmoid": 0.6, "tanh": 1.0}


def synthetic(B, act):
    """Peak = 1.0 at (B=200, tanh). Smooth in log2(B); each activation scales the peak."""
    return ACT_SCALE[act] * np.exp(-(np.log2(B) - np.log2(B_STAR)) ** 2 / (2 * 0.35 ** 2))


def counted(f):
    """Wrap a fitness so we can record best-so-far vs. number of UNIQUE evaluations."""
    seen, curve = {}, []
    def g(B, act):
        if (B, act) not in seen:
            seen[(B, act)] = f(B, act)
            curve.append(max(seen.values()))
        return seen[(B, act)]
    return g, curve, seen


SEEDS = range(20)
BUDGET = 40                                         # unique evaluations compared at this budget
GA_PARAMS = dict(N=10, k=4, generations=25)


def ga_run(seed, **kw):
    g, curve, seen = counted(synthetic)
    (B, act), log = run_ga(g, seed=seed, verbose=False, **GA_PARAMS, **kw)
    return curve, (B, act), log


def random_search(seed):
    rng = np.random.default_rng(seed)
    g, curve, _ = counted(synthetic)
    while len(curve) < BUDGET:
        g(int(rng.integers(16, 1025)), ACT_LIST[rng.integers(3)])
    return curve


def bo_run(seed):
    g, curve, _ = counted(synthetic)
    def bb(log2B, act_x):
        B = int(np.clip(round(2 ** log2B), 16, 1024))
        return g(B, ACT_LIST[int(np.clip(np.floor(act_x), 0, 2))])
    opt = BayesianOptimization(f=bb, pbounds={"log2B": (4, 10), "act_x": (0, 3)},
                               random_state=seed, verbose=0)
    opt.maximize(init_points=5, n_iter=BUDGET)
    return curve


def at_budget(curve):
    return curve[min(BUDGET, len(curve)) - 1]


methods = {
    "GA (roulette, age-based)": [ga_run(s)[0] for s in SEEDS],
    "GA ablation: uniform parent selection": [ga_run(s, selection="uniform")[0] for s in SEEDS],
    "Random search": [random_search(s) for s in SEEDS],
    "BO (GP + UCB)": [bo_run(s) for s in SEEDS],
}

print(f"Synthetic optimum: B={B_STAR}, act={ACT_STAR}, fitness=1.0")
print(f"Best fitness after {BUDGET} unique evaluations, over {len(SEEDS)} seeds:")
print(f"{'method':40s} {'mean':>7s} {'std':>7s} {'P(>=0.95)':>10s}")
for name, curves in methods.items():
    v = np.array([at_budget(c) for c in curves])
    print(f"{name:40s} {v.mean():7.4f} {v.std():7.4f} {np.mean(v >= 0.95):10.2f}")

# Expected-behaviour check: does the GA's final population sit near the optimum?
finals = [ga_run(s)[1] for s in SEEDS]
hit_act = np.mean([a == ACT_STAR for _, a in finals])
med_B = np.median([B for B, _ in finals])
print(f"\nGA final choice over seeds: activation = tanh in {hit_act:.0%} of runs, "
      f"median B = {med_B:.0f} (optimum 200)")

# Age-based vs. elitist survivor selection: is 'max fitness' monotone?
drops = {"age-based (spec)": 0, "age-based + elitism (ablation)": 0}
for s in SEEDS:
    for name, kw in [("age-based (spec)", {}), ("age-based + elitism (ablation)", {"elitism": True})]:
        _, _, log = ga_run(s, **kw)
        mx = [r["max"] for r in log]
        drops[name] += sum(b < a - 1e-12 for a, b in zip(mx, mx[1:]))
print("\nNumber of generations where the population max DECREASED (summed over seeds):")
for name, d in drops.items():
    print(f"  {name:32s} {d}")

# Plot: mean best-so-far curve with a +-1 std band
plt.figure(figsize=(6.5, 4))
for name, curves in methods.items():
    L = BUDGET
    M = np.array([[c[min(i, len(c) - 1)] for i in range(L)] for c in curves])
    m, sd = M.mean(0), M.std(0)
    plt.plot(range(1, L + 1), m, label=name)
    plt.fill_between(range(1, L + 1), m - sd, m + sd, alpha=0.15)
plt.axhline(1.0, color="k", ls=":", lw=1)
plt.xlabel("Unique fitness evaluations")
plt.ylabel("Best synthetic fitness so far")
plt.title(f"Known-optimum test (mean ± std over {len(SEEDS)} seeds)")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/test_synthetic_search.png", dpi=150)
print("\nSaved figures/test_synthetic_search.png")
