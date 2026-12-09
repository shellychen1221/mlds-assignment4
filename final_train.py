# final_train.py - Retrain with the selected hyperparameters on train+validation,
#                  plot training F1 vs. epoch, and report the TEST macro-F1.
# Usage:  python final_train.py ga     (reads results/ga_log.json)
#         python final_train.py bo     (reads results/bo_log.json, Step 4)
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import load_train_val, load_full_train, load_test, train, macro_f1

method = sys.argv[1] if len(sys.argv) > 1 else "ga"
with open(f"results/{method}_log.json") as f:
    best = json.load(f)["best"]
B, act = int(best["B"]), best["act"]
print(f"[{method.upper()}] selected hyperparameters: B={B}, activation={act}")

# 1) How many epochs? Train+val has no held-out set for early stopping, so we
#    reuse the epoch at which validation F1 peaked during tuning (80/20 split).
Xtr, Xva, ytr, yva = load_train_val()
_, h = train(B, act, Xtr, ytr, Xva, yva)
n_epochs = int(np.argmax(h["val_f1"])) + 1
print(f"Validation F1 peaked at epoch {n_epochs} (val F1 = {max(h['val_f1']):.4f})")

# 2) Retrain on ALL training data (train + validation) for n_epochs
X_full, y_full = load_full_train()
model, hist = train(B, act, X_full, y_full, max_epochs=n_epochs)
print(f"Final training F1 (train+val): {hist['train_f1'][-1]:.4f}")

# 3) First and only use of the test set
X_test, y_test = load_test()
test_f1 = macro_f1(model, X_test, y_test)
print(f"TEST macro-F1: {test_f1:.4f}")

# 4) Required plot: training F1 vs. training epochs
ep = range(1, len(hist["train_f1"]) + 1)
plt.figure(figsize=(6, 4))
plt.plot(ep, hist["train_f1"], "-", label="Training macro-F1 (train+val)")
plt.axhline(test_f1, color="red", ls="--", label=f"Test macro-F1 = {test_f1:.4f}")
plt.xlabel("Epoch")
plt.ylabel("Macro-F1")
plt.title(f"{method.upper()}-selected model: B={B}, activation={act}")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(f"figures/{method}_final_train_f1.png", dpi=150)

with open(f"results/{method}_final.json", "w") as f:
    json.dump({"B": B, "act": act, "epochs": n_epochs,
               "train_f1": hist["train_f1"], "test_f1": test_f1}, f, indent=1)
print(f"Saved figures/{method}_final_train_f1.png and results/{method}_final.json")
