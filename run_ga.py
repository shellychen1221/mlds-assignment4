# run_ga.py - Tune (B, activation) with the Genetic Algorithm on the validation set.
# Usage:  python run_ga.py            (full run)
#         python run_ga.py --quick    (tiny run to check everything works)
import json
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import load_train_val, train
from ga import run_ga

QUICK = "--quick" in sys.argv
Xtr, Xva, ytr, yva = load_train_val()

# Fitness = best validation macro-F1 at convergence (early stopping).
# Cache: the search space only has 3 x 1009 points, so a repeated (B, act)
# is never retrained. This also keeps the fitness of a config consistent.
cache = {}
def fitness(B, act):
    if (B, act) not in cache:
        _, h = train(B, act, Xtr, ytr, Xva, yva,
                     **({"max_epochs": 5} if QUICK else {}))
        cache[(B, act)] = max(h["val_f1"])
    return cache[(B, act)]

params = dict(N=4, k=2, generations=2) if QUICK else dict(N=10, k=4, generations=15)
t0 = time.time()
(best_B, best_act), log = run_ga(fitness, seed=0, **params)
elapsed = time.time() - t0

print(f"\nBest in last generation: B={best_B}, activation={best_act}, "
      f"val F1={cache[(best_B, best_act)]:.4f}")
print(f"Unique trainings: {len(cache)} | time: {elapsed:.0f} s")

# Save everything for the report / later plots
with open("results/ga_log.json", "w") as f:
    json.dump({"params": params, "best": {"B": best_B, "act": best_act},
               "unique_evals": len(cache), "seconds": elapsed, "log": log}, f, indent=1)

# Required plot: average and highest fitness vs. generation
gens = [r["generation"] for r in log]
plt.figure(figsize=(6, 4))
plt.plot(gens, [r["max"] for r in log], "o-", label="Highest fitness")
plt.plot(gens, [r["avg"] for r in log], "s--", label="Average fitness")
plt.xlabel("Generation")
plt.ylabel("Validation macro-F1")
plt.title("Genetic Algorithm: population fitness")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("figures/ga_fitness.png", dpi=150)
print("Saved results/ga_log.json and figures/ga_fitness.png")
