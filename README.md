# Assignment 4 – AutoML: Genetic Algorithm and Bayesian Optimization

This repository tunes two hyperparameters of an MLP digit classifier on Federated EMNIST
(digits 0–9 only):

* **mini-batch size** `B ∈ [16, 1024]`
* **hidden-layer activation** `∈ {ReLU, sigmoid, tanh}`

The objective is the **macro-averaged F1** on a held-out 20 % validation split.
Part 1 uses a from-scratch **Genetic Algorithm** (roulette-wheel selection, one-point crossover,
age-based survivor selection). Part 2 uses **Bayesian Optimization**
([`bayesian-optimization`](https://github.com/bayesian-optimization/BayesianOptimization)).
The test set is opened only after tuning has finished.

---

## 1. Setup

```bash
git clone https://github.com/shellychen1221/mlds-assignment4.git
cd mlds-assignment4
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.11 / PyTorch 2.x on CPU (macOS, Apple silicon).

## 2. Data

The dataset is the one used in Assignment 3 (Canvas). It is **not** committed to the repo.

1. Put `train_data.npy` and `test_data.npy` in `data/`.
2. Run:

```bash
python prepare_data.py
```

This merges the 100 FEMNIST clients, keeps only labels 0–9 (the raw files have 62 classes),
and inverts the pixels to black background / white digit. It then writes
`data/train_X.npy`, `data/train_y.npy`, `data/test_X.npy` and `data/test_y.npy`.

Expected output: train 31,825 → **9,517 digits**; test 3,621 → **1,049 digits**.

## 3. Reproducing the main results (run from the project root)

| Step | Command | Output | Time* |
|---|---|---|---|
| Sanity check | `python check_step1.py` | split sizes, timing of one training run | ~10 s |
| Part 1: GA tuning | `python run_ga.py` | `results/ga_log.json`, `figures/ga_fitness.png` | ~3 min |
| Part 1: final model | `python final_train.py ga` | test F1, `figures/ga_final_train_f1.png` | ~15 s |
| Part 2: BO tuning | `python run_bo.py` | progress table, `results/bo_log.json`, `figures/bo_progress.png` | ~2 min |
| Part 2: final model | `python final_train.py bo` | test F1, `figures/bo_final_train_f1.png` | ~15 s |
| Comparison | `python compare.py` | GA vs. BO table, `figures/ga_vs_bo_efficiency.png` | <1 s |
| Non-standard plot | `python plot_search_space.py` | `figures/search_space_trajectories.png` | <1 s |

\*on an Apple-silicon MacBook, CPU only.

`run_ga.py --quick` and `run_bo.py --quick` run a tiny configuration in about 1 s, which is useful for checking the pipeline.
All randomness is seeded (`seed=0`), so results reproduce exactly on the same machine.

## 4. Validation and test experiments (`tests/`)

These scripts are **not** unit tests of data formats. Each one checks a behavioural prediction about
the algorithm or about the tuning protocol. Every script prints `PASS/FAIL` or a table of numbers;
the expected outcome of each is listed below.

| Script | What it does | How it validates | Expected result | Time |
|---|---|---|---|---|
| `tests/test_ga_operators.py` | Statistical tests of every GA operator | χ² test of roulette frequencies vs. fᵢ/Σf; all-zero-fitness and single-winner edge cases; all 3×1024 chromosomes decode legally; unbiased repair of the invalid activation code `11`; crossover conserves parental alleles and its cut point is uniform; observed mutation rate = p_m; age-based selection keeps size N, adds k newborns per generation and bounds the lifespan by ⌈N/k⌉−1 | 11/11 PASS | ~10 s |
| `tests/test_synthetic_search.py` | Runs the **same** GA/BO code on a cheap synthetic fitness with a **known** optimum (B=200, tanh), 20 seeds | Compares GA, a GA without fitness-proportional selection, random search, and BO at an equal budget of 40 evaluations; also compares age-based selection with and without elitism | BO ≈ 1.0 > GA > uniform-selection GA ≈ random search; GA picks tanh with median B ≈ 200; with elitism, the population max never decreases | ~1 min |
| `tests/test_noise_floor.py` | Retrains the selected configurations with 5 seeds | Seed-to-seed std of val F1 vs. the gap between configurations; Welch t-tests on val and test F1 | GA/BO ranking is ~2× larger than the seed noise | ~5–10 min |
| `tests/test_lr_and_patience.py` | (a) fixed lr vs. lr ∝ √B; (b) early-stopping patience 3 vs. 10 | Tests whether the preference for small B comes from the fixed-lr protocol, and whether a short patience stops slow learners on a plateau | (a) the large-B penalty shrinks by more than half with scaled lr; (b) patience=3 reports F1 0.19 instead of 0.84 for B=1024/sigmoid | ~3 min |
| `tests/test_data_integrity.py` | Test-set isolation and split sanity | Wraps `np.load` during GA and BO tuning to record every file opened; hashes images to find duplicates; checks the split is index-disjoint, 80/20 and stratified | Tuning opens only `train_*`; 5/1049 test images are exact duplicates of train images (≤0.48 % inflation) | ~30 s |

Run all of them with:

```bash
python tests/test_ga_operators.py
python tests/test_synthetic_search.py
python tests/test_data_integrity.py      # backs up and restores results/ and figures/
python tests/test_lr_and_patience.py
python tests/test_noise_floor.py         # needs results/ga_log.json and results/bo_log.json
```

## 5. Repository layout

```
prepare_data.py        FEMNIST (62 classes, 100 clients) -> digits-only arrays
common.py              data loading, 80/20 stratified split, MLP, SGD training, macro-F1
ga.py                  Genetic Algorithm (no GA libraries)
run_ga.py              GA tuning on the validation set
run_bo.py              Bayesian Optimization tuning on the validation set
final_train.py         retrain on train+val with the chosen hyperparameters, evaluate on test
compare.py             GA vs. BO table and sample-efficiency plot
plot_search_space.py   non-standard plot: GA population map + BO query trajectory
check_step1.py         quick sanity check / timing
tests/                 validation experiments (section 4)
results/               JSON logs written by the scripts
figures/               all plots used in the report
```

## 6. Design choices (summary)

* **Model:** 784 → 128 → 10 MLP; the hidden activation is the tuned hyperparameter.
* **Optimizer:** plain mini-batch SGD with lr = 0.1.
* **Convergence:** training stops when validation F1 has not improved for 10 epochs (max 150 epochs).
  The fitness / black-box value is the best validation macro-F1 reached.
* **Final model:** trained on train + validation for the number of epochs at which validation F1 peaked during tuning.
* **GA encoding:** 12 bits = 10 bits for B (mapped linearly onto [16, 1024]) + 2 bits for the activation. The invalid code `11` is re-sampled uniformly.
  Defaults: N = 10, k = 4 offspring per generation, 15 generations, p_m = 1/12.
* **BO encoding:** `log2B ∈ [4, 10]` and `act_x ∈ [0, 3)` → `floor`. The value `act_x = 3.0` is clipped to tanh.
  5 random initial points + 25 GP-guided iterations.
* Both tuners cache fitness by (B, activation), so a repeated configuration is never retrained.
