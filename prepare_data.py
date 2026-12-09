# prepare_data.py - Convert the Assignment 3 FEMNIST files into the 4 files Assignment 4 expects.
# Source data: train_data.npy (100 clients, each a dict {'images': [...], 'labels': [...]})
#              test_data.npy  (a single dict)
# The source has 62 classes (digits 0-9 + upper/lower-case letters);
# this assignment uses digits only, so we keep labels 0-9.
import sys
import numpy as np


def flatten_clients(path):
    """Merge all clients into one (X, y) pair."""
    clients = np.load(path, allow_pickle=True)
    X = np.concatenate([np.asarray(c["images"], dtype=np.float32) for c in clients])
    y = np.concatenate([np.asarray(c["labels"]).ravel() for c in clients]).astype(np.int64)
    return X, y


def main(src_dir="data", out_dir="data"):
    for split in ["train", "test"]:
        X, y = flatten_clients(f"{src_dir}/{split}_data.npy")
        n_all = len(y)
        keep = y < 10                    # keep digits 0-9 only
        X, y = X[keep], y[keep]
        X = 1.0 - X                      # invert: white background (1) -> black background (0)
        np.save(f"{out_dir}/{split}_X.npy", X)
        np.save(f"{out_dir}/{split}_y.npy", y)
        print(f"{split}: {n_all} samples (62 classes) -> {len(y)} digits, X {X.shape}, "
              f"range [{X.min():.2f}, {X.max():.2f}], counts {np.bincount(y).tolist()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
