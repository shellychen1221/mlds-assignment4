# tests/test_noise_floor.py - Is the ranking produced by GA / BO larger than the noise?
# The fitness (val F1) of ONE configuration changes with the training seed
# (weight init + mini-batch order). If the gaps between the configurations that
# GA / BO selected are smaller than this seed-to-seed noise, their ranking is
# not meaningful. We also check whether BO's higher TEST F1 (vs. GA) is real.
# Usage (after run_ga.py and run_bo.py):
#     python tests/test_noise_floor.py 
import json
import os
import sys

import numpy as np
from scipy.stats import ttest_ind

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_train_val, load_full_train, load_test, train, macro_f1

SEEDS = [0, 1, 2, 3, 4]
ga = json.load(open("results/ga_log.json"))
bo = json.load(open("results/bo_log.json"))

# GA's best-ever configuration (it may have died before the last generation)
ga_all = {}
for gen in ga["log"]:
    for (B, act), f in zip(gen["population"], gen["fitness"]):
        ga_all[(B, act)] = f
ga_best_ever = max(ga_all, key=ga_all.get)

configs = {
    "GA selected": (ga["best"]["B"], ga["best"]["act"]),
    "BO selected": (bo["best"]["B"], bo["best"]["act"]),
    "GA best-ever": tuple(ga_best_ever),
    "Bad reference": (1024, "sigmoid"),
}

Xtr, Xva, ytr, yva = load_train_val()          # the split itself is fixed (seed 0)
X_full, y_full = load_full_train()
X_test, y_test = load_test()                   # used ONLY to evaluate already-selected configs

print(f"Seed-to-seed variability over seeds {SEEDS}\n")
print(f"{'config':15s} {'(B, act)':16s} {'val F1 mean ± std':>20s} {'range':>17s}")
val, test = {}, {}
for name, (B, act) in configs.items():
    v, t = [], []
    for s in SEEDS:
        _, h = train(B, act, Xtr, ytr, Xva, yva, seed=s)
        v.append(max(h["val_f1"]))
        if name in ("GA selected", "BO selected"):
            n_ep = int(np.argmax(h["val_f1"])) + 1          # same protocol as final_train.py
            model, _ = train(B, act, X_full, y_full, max_epochs=n_ep, seed=s)
            t.append(macro_f1(model, X_test, y_test))
    val[name], test[name] = np.array(v), np.array(t)
    print(f"{name:15s} {str((B, act)):16s} {np.mean(v):10.4f} ± {np.std(v, ddof=1):.4f} "
          f"   [{min(v):.4f}, {max(v):.4f}]")

noise = np.mean([val[k].std(ddof=1) for k in ("GA selected", "BO selected", "GA best-ever")])
gap = abs(val["BO selected"].mean() - val["GA selected"].mean())
print(f"\nAverage seed noise (std) of the good configs : {noise:.4f}")
print(f"Gap BO-selected vs GA-selected (val F1 mean) : {gap:.4f}  ({gap / noise:.1f} x noise)")
p_val = ttest_ind(val["BO selected"], val["GA selected"], equal_var=False).pvalue
print(f"Welch t-test on val F1, BO vs GA             : p = {p_val:.3f}")

print("\nTEST macro-F1 of the two selected configs over seeds:")
for k in ("GA selected", "BO selected"):
    print(f"  {k:12s} {test[k].mean():.4f} ± {test[k].std(ddof=1):.4f}  {np.round(test[k], 4).tolist()}")
p_test = ttest_ind(test["BO selected"], test["GA selected"], equal_var=False).pvalue
print(f"  Welch t-test, BO vs GA: p = {p_test:.3f}  "
      f"({'significant' if p_test < 0.05 else 'NOT significant'} at 0.05)")

json.dump({"configs": {k: list(v) for k, v in configs.items()},
           "val": {k: v.tolist() for k, v in val.items()},
           "test": {k: v.tolist() for k, v in test.items()},
           "p_val": p_val, "p_test": p_test},
          open("results/test_noise_floor.json", "w"), indent=1)
print("\nSaved results/test_noise_floor.json")
