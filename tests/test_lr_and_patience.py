# tests/test_lr_and_patience.py - Is the tuner's preference for small B real, or an
# artifact of our fixed training protocol?
#  (a) Fixed lr vs. lr scaled with batch size. Theory: with a fixed lr, a larger B
#      makes fewer SGD updates per epoch, so it should look worse. If we scale
#      lr ~ sqrt(B) (a common heuristic), the large-B penalty should shrink.
#  (b) Early-stopping patience. A too-small patience can stop slow learners
#      (large B, sigmoid) on an initial plateau and report a falsely low fitness.
# Usage:  python tests/test_lr_and_patience.py
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_train_val, train

Xtr, Xva, ytr, yva = load_train_val()
BS = [16, 64, 256, 1024]
BASE_LR, BASE_B = 0.1, 64

# (a) learning-rate scaling
print("(a) ReLU, val F1 at convergence")
print(f"{'B':>6s} {'updates/epoch':>14s} {'fixed lr=0.1':>14s} {'scaled lr':>10s} {'F1 (scaled)':>12s}")
fixed, scaled = [], []
for B in BS:
    lr_s = BASE_LR * np.sqrt(B / BASE_B)
    _, h1 = train(B, "relu", Xtr, ytr, Xva, yva, lr=BASE_LR)
    _, h2 = train(B, "relu", Xtr, ytr, Xva, yva, lr=lr_s)
    fixed.append(max(h1["val_f1"]))
    scaled.append(max(h2["val_f1"]))
    print(f"{B:6d} {int(np.ceil(len(Xtr) / B)):14d} {fixed[-1]:14.4f} {lr_s:10.3f} {scaled[-1]:12.4f}")
print(f"Spread (best - worst B): fixed lr = {max(fixed) - min(fixed):.4f}, "
      f"scaled lr = {max(scaled) - min(scaled):.4f}")

# (b) early-stopping patience
print("\n(b) Effect of early-stopping patience")
print(f"{'config':18s} {'patience':>8s} {'epochs run':>10s} {'best val F1':>12s}")
curves = {}
for B, act in [(1024, "sigmoid"), (64, "relu")]:
    for pat in [3, 10]:
        _, h = train(B, act, Xtr, ytr, Xva, yva, patience=pat)
        curves[(B, act, pat)] = h["val_f1"]
        print(f"{str((B, act)):18s} {pat:8d} {len(h['val_f1']):10d} {max(h['val_f1']):12.4f}")

# figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(BS, fixed, "o-", label="fixed lr = 0.1")
ax[0].plot(BS, scaled, "s--", label="lr = 0.1·sqrt(B/64)")
ax[0].set_xscale("log", base=2)
ax[0].set_xlabel("Mini-batch size B")
ax[0].set_ylabel("Validation macro-F1")
ax[0].set_title("(a) Large-B penalty vs. learning-rate scaling (ReLU)")
ax[0].legend()
ax[0].grid(alpha=0.3)
colors = {(1024, "sigmoid"): "tab:orange", (64, "relu"): "tab:blue"}
for (B, act, pat), c in sorted(curves.items(), key=lambda kv: -kv[0][2]):   # patience 10 first
    x = range(1, len(c) + 1)
    if pat == 10:
        ax[1].plot(x, c, color=colors[(B, act)], lw=1, label=f"B={B}, {act}, patience=10")
    else:   # same seed -> identical prefix; draw thick and mark where it stopped
        ax[1].plot(x, c, color=colors[(B, act)], lw=4, alpha=0.5)
        ax[1].plot(len(c), c[-1], "X", color="k", ms=9,
                   label=f"B={B}, {act}: stopped by patience=3 (F1={max(c):.2f})")
ax[1].set_xlabel("Epoch")
ax[1].set_ylabel("Validation macro-F1")
ax[1].set_title("(b) Early stopping on an initial plateau")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/test_lr_and_patience.png", dpi=150)
print("\nSaved figures/test_lr_and_patience.png")
