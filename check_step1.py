# check_step1.py - Sanity-check the data split and time one training run.
import time
import numpy as np
from common import load_train_val, train

Xtr, Xva, ytr, yva = load_train_val()
print("train:", Xtr.shape, " val:", Xva.shape)
print("pixel range:", Xtr.min(), "~", Xtr.max())
print("labels:", np.unique(ytr))
print("train class counts:", np.bincount(ytr))
print("val   class counts:", np.bincount(yva))

# Two deliberately different configs: small B + ReLU vs. large B + sigmoid.
for B, act in [(64, "relu"), (1024, "sigmoid")]:
    t = time.time()
    model, hist = train(B, act, Xtr, ytr, Xva, yva)
    print(f"\nB={B}, act={act}")
    print(f"  epochs run : {len(hist['val_f1'])}")
    print(f"  best val F1: {max(hist['val_f1']):.4f}")
    print(f"  time       : {time.time() - t:.1f} s")
