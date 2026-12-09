# run_bo.py - Tune (B, activation) with Bayesian Optimization (bayesian-optimization package).
# Usage:  python run_bo.py            (full run)
#         python run_bo.py --quick    (tiny run to check everything works)
#
# The package only optimizes CONTINUOUS variables, so both hyperparameters are
# encoded as continuous inputs and decoded inside the black-box function:
#   log2B in [4, 10]  -> B = round(2 ** log2B)        (B in [16, 1024], log scale)
#   act_x in [0, 3)   -> floor(act_x) -> 0 relu, 1 sigmoid, 2 tanh
import json
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bayes_opt import BayesianOptimization

from common import load_train_val, train

ACT_LIST = ["relu", "sigmoid", "tanh"]
QUICK = "--quick" in sys.argv
Xtr, Xva, ytr, yva = load_train_val()


def decode(log2B, act_x):
    B = int(np.clip(round(2 ** log2B), 16, 1024))
    a = int(np.clip(np.floor(act_x), 0, 2))     # edge case: act_x == 3.0 exactly -> tanh
    return B, ACT_LIST[a]


cache, history = {}, []
def black_box(log2B, act_x):
    """Validation macro-F1 at convergence (early stopping) for the decoded config."""
    B, act = decode(log2B, act_x)
    if (B, act) not in cache:
        _, h = train(B, act, Xtr, ytr, Xva, yva,
                     **({"max_epochs": 5} if QUICK else {}))
        cache[(B, act)] = max(h["val_f1"])
    history.append({"iter": len(history) + 1, "B": B, "act": act, "f1": cache[(B, act)]})
    return cache[(B, act)]


init_points, n_iter = (2, 3) if QUICK else (5, 25)
optimizer = BayesianOptimization(
    f=black_box,
    pbounds={"log2B": (4, 10), "act_x": (0, 3)},
    random_state=0,
    verbose=2,                    # prints the progress table required by the assignment
)
t0 = time.time()
optimizer.maximize(init_points=init_points, n_iter=n_iter)
elapsed = time.time() - t0

best_B, best_act = decode(optimizer.max["params"]["log2B"], optimizer.max["params"]["act_x"])
print(f"\nBest found: B={best_B}, activation={best_act}, val F1={optimizer.max['target']:.4f}")
print(f"Unique trainings: {len(cache)} | time: {elapsed:.0f} s")

with open("results/bo_log.json", "w") as f:
    json.dump({"init_points": init_points, "n_iter": n_iter,
               "best": {"B": best_B, "act": best_act, "val_f1": optimizer.max["target"]},
               "unique_evals": len(cache), "seconds": elapsed, "history": history}, f, indent=1)

# Progress plot: F1 of each evaluation and the best-so-far curve
it = [h["iter"] for h in history]
f1 = [h["f1"] for h in history]
plt.figure(figsize=(6, 4))
plt.plot(it, f1, "o", alpha=0.6, label="Evaluated config")
plt.plot(it, np.maximum.accumulate(f1), "-", label="Best so far")
plt.axvline(init_points + 0.5, color="gray", ls=":", label="Random init | GP-guided")
plt.xlabel("Iteration")
plt.ylabel("Validation macro-F1")
plt.title("Bayesian Optimization progress")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("figures/bo_progress.png", dpi=150)
print("Saved results/bo_log.json and figures/bo_progress.png")
