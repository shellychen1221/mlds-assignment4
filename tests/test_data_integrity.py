# tests/test_data_integrity.py - Test-set isolation and split sanity.
#  T1  The tuning pipeline never reads the test files (runtime check: we record
#      every .npy file opened while running a short GA and a short BO).
#  T2  Data quality: exact duplicate images inside train and between train and test.
#  T3  The 80/20 split is disjoint (by sample index), complete, and stratified.
# Usage:  python tests/test_data_integrity.py
import glob
import hashlib
import os
import runpy
import shutil
import sys
import tempfile
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
ok_all = []


def report(name, ok, detail):
    ok_all.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n        {detail}")


# T1: record every file np.load opens during tuning
# The --quick runs below overwrite results/ and figures/, so back them up first
# and restore them afterwards (your full GA/BO results are not touched).
backup = tempfile.mkdtemp()
saved = glob.glob("results/*") + glob.glob("figures/*")
for f in saved:
    os.makedirs(os.path.join(backup, os.path.dirname(f)), exist_ok=True)
    shutil.copy2(f, os.path.join(backup, f))
opened = []
_real_load = np.load
def spy_load(path, *a, **kw):
    opened.append(os.path.basename(str(path)))
    return _real_load(path, *a, **kw)
np.load = spy_load
argv = sys.argv
for script in ["run_ga.py", "run_bo.py"]:
    sys.argv = [script, "--quick"]
    runpy.run_path(script, run_name="__main__")
sys.argv = argv
np.load = _real_load
for f in saved:
    shutil.copy2(os.path.join(backup, f), f)                 # restore full results
test_reads = [f for f in opened if f.startswith("test")]
report("T1 GA and BO tuning never open the test files",
       len(test_reads) == 0, f"files opened during tuning: {sorted(set(opened))}")

# T2: exact duplicates (data-quality diagnostic)
def md5(x):
    return hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()
X_all, y_all = np.load("data/train_X.npy"), np.load("data/train_y.npy")
X_te, y_te = np.load("data/test_X.npy"), np.load("data/test_y.npy")
groups = defaultdict(list)
for i, x in enumerate(X_all):
    groups[md5(x)].append(i)
dup_groups = [g for g in groups.values() if len(g) > 1]
cross = [(j, groups[md5(x)]) for j, x in enumerate(X_te) if md5(x) in groups]
same_label = all(len(set(y_all[g])) == 1 for g in dup_groups) and \
    all(y_te[j] == y_all[g[0]] for j, g in cross)
report("T2 (diagnostic) exact duplicate images in the provided data",
       True,
       f"{len(dup_groups)} duplicate groups inside train (e.g. indices {dup_groups[:3]}); "
       f"{len(cross)} of {len(X_te)} test images also appear in train "
       f"(test idx -> train idx: {[(j, g[0]) for j, g in cross]}); labels agree = {same_label}.\n"
       f"        Upper bound on test-accuracy inflation from this overlap: "
       f"{len(cross) / len(X_te):.2%}")

# T3: the 80/20 split, checked by sample INDEX
from sklearn.model_selection import train_test_split
from common import load_train_val
idx = np.arange(len(y_all))
i_tr, i_va = train_test_split(idx, test_size=0.2, stratify=y_all, random_state=0)
Xtr, Xva, ytr, yva = load_train_val()          # must reproduce the same split
same = np.array_equal(ytr, y_all[i_tr]) and np.array_equal(yva, y_all[i_va])
p_tr = np.bincount(ytr) / len(ytr)
p_va = np.bincount(yva) / len(yva)
gap = np.abs(p_tr - p_va).max()
leak_pairs = sum(1 for g in dup_groups if set(g) & set(i_tr) and set(g) & set(i_va))
report("T3 split is index-disjoint, complete (80/20), stratified and reproducible",
       len(set(i_tr) & set(i_va)) == 0 and len(i_tr) + len(i_va) == len(idx)
       and abs(len(i_va) / len(idx) - 0.2) < 0.001 and gap < 0.005 and same,
       f"index overlap = {len(set(i_tr) & set(i_va))}, sizes {len(i_tr)}/{len(i_va)}, "
       f"max class-proportion gap = {gap:.4f}, matches load_train_val = {same}; "
       f"{leak_pairs} duplicate pairs straddle train/val")

print(f"\n{sum(ok_all)}/{len(ok_all)} checks passed")
