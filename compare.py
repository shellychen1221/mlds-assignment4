# compare.py - Side-by-side comparison of GA and BO (table + sample-efficiency plot).
# Run after: run_ga.py, run_bo.py, final_train.py ga, final_train.py bo
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ga = json.load(open("results/ga_log.json"))
bo = json.load(open("results/bo_log.json"))
ga_f = json.load(open("results/ga_final.json"))
bo_f = json.load(open("results/bo_final.json"))

# GA: list unique configs in the order they were first evaluated
seen, ga_curve = {}, []
for gen in ga["log"]:
    for (B, act), f in zip(gen["population"], gen["fitness"]):
        if (B, act) not in seen:
            seen[(B, act)] = f
            ga_curve.append(f)
ga_best_ever = max(seen.items(), key=lambda kv: kv[1])

# BO: unique configs in evaluation order
seen_bo, bo_curve = set(), []
for h in bo["history"]:
    if (h["B"], h["act"]) not in seen_bo:
        seen_bo.add((h["B"], h["act"]))
        bo_curve.append(h["f1"])

rows = [
    ("Selected B", ga["best"]["B"], bo["best"]["B"]),
    ("Selected activation", ga["best"]["act"], bo["best"]["act"]),
    ("Val F1 of selected config", f"{max(gen['fitness'][i] for gen in ga['log'][-1:] for i in range(len(gen['fitness']))):.4f}",
     f"{bo['best']['val_f1']:.4f}"),
    ("Best val F1 ever evaluated", f"{ga_best_ever[1]:.4f} {ga_best_ever[0]}", f"{max(bo_curve):.4f}"),
    ("Unique trainings", ga["unique_evals"], bo["unique_evals"]),
    ("Tuning time (s)", f"{ga['seconds']:.0f}", f"{bo['seconds']:.0f}"),
    ("Final epochs (train+val)", ga_f["epochs"], bo_f["epochs"]),
    ("TEST macro-F1", f"{ga_f['test_f1']:.4f}", f"{bo_f['test_f1']:.4f}"),
]
print(f"{'':30s} {'GA':>22s} {'BO':>22s}")
for name, a, b in rows:
    print(f"{name:30s} {str(a):>22s} {str(b):>22s}")

# Sample-efficiency plot: best-so-far vs. number of unique trainings
plt.figure(figsize=(6, 4))
plt.plot(range(1, len(ga_curve) + 1), np.maximum.accumulate(ga_curve), "-", label="GA")
plt.plot(range(1, len(bo_curve) + 1), np.maximum.accumulate(bo_curve), "-", label="BO")
plt.xlabel("Number of unique model trainings (cost)")
plt.ylabel("Best validation macro-F1 so far")
plt.title("Sample efficiency: GA vs. BO")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("figures/ga_vs_bo_efficiency.png", dpi=150)
print("\nSaved figures/ga_vs_bo_efficiency.png")
