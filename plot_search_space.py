# plot_search_space.py - Non-standard plot: how GA and BO move through the
# (batch size, activation) search space over time.
#  Left : GA population map. x = generation, y = batch size (log2 scale),
#         marker = activation, colour = fitness, marker size = age.
#         Each individual is drawn in every generation it survives, so one can
#         see lineages appear, converge, and die out under age-based selection.
#  Right: BO query trajectory. x = iteration, y = batch size (log2 scale),
#         marker = activation, colour = F1, grey line = order of queries.
# Usage (after run_ga.py and run_bo.py):  python plot_search_space.py
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MARK = {"relu": "o", "sigmoid": "^", "tanh": "s"}
ga = json.load(open("results/ga_log.json"))
bo = json.load(open("results/bo_log.json"))

all_f = [f for g in ga["log"] for f in g["fitness"]] + [h["f1"] for h in bo["history"]]
vmin, vmax = np.percentile(all_f, 5), max(all_f)        # robust colour range

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
rng = np.random.default_rng(0)
for g in ga["log"]:
    for (B, act), f, age in zip(g["population"], g["fitness"], g["ages"]):
        sc = ax[0].scatter(g["generation"] + rng.uniform(-0.18, 0.18), B, marker=MARK[act],
                           c=[f], cmap="viridis", vmin=vmin, vmax=vmax,
                           s=30 + 45 * age, edgecolors="k", linewidths=0.4)
best_ever = max(((tuple(p), f, g["generation"]) for g in ga["log"]
                 for p, f in zip(g["population"], g["fitness"])), key=lambda t: t[1])
ax[0].annotate(f"best ever {best_ever[0]}\nF1={best_ever[1]:.4f}",
               xy=(best_ever[2], best_ever[0][0]), xytext=(best_ever[2] + 1.5, 400),
               arrowprops=dict(arrowstyle="->"), fontsize=8)
ax[0].set_title("GA population (marker size = age, colour = val F1)")
ax[0].set_xlabel("Generation")
ax[0].set_ylabel("Mini-batch size B (log scale)")
ax[0].set_yscale("log", base=2)
ax[0].grid(alpha=0.3)

it = [h["iter"] for h in bo["history"]]
Bs = [h["B"] for h in bo["history"]]
ax[1].plot(it, Bs, "-", color="grey", lw=0.8, zorder=1)
for h in bo["history"]:
    ax[1].scatter(h["iter"], h["B"], marker=MARK[h["act"]], c=[h["f1"]], cmap="viridis",
                  vmin=vmin, vmax=vmax, s=60, edgecolors="k", linewidths=0.4, zorder=2)
ax[1].axvline(bo["init_points"] + 0.5, color="red", ls=":", lw=1)
ax[1].text(bo["init_points"] + 0.7, 700, "GP-guided →", color="red", fontsize=8)
ax[1].set_title("BO query trajectory (colour = val F1)")
ax[1].set_xlabel("Iteration")
ax[1].grid(alpha=0.3)

for act, m in MARK.items():                         # activation legend
    ax[1].scatter([], [], marker=m, c="white", edgecolors="k", label=act)
ax[1].legend(title="activation", loc="upper right", fontsize=8)
fig.colorbar(sc, ax=ax, label="Validation macro-F1", shrink=0.9)
plt.savefig("figures/search_space_trajectories.png", dpi=150, bbox_inches="tight")
print("Saved figures/search_space_trajectories.png")
