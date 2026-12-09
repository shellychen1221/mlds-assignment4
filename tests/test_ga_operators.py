# tests/test_ga_operators.py - Statistical / invariant tests of the GA building blocks.
# No neural-network training: runs in a few seconds.
# Usage (from the project root):  python tests/test_ga_operators.py
import os
import random
import sys
from collections import Counter

import numpy as np
from scipy.stats import chisquare

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ga import (ACT_LIST, NA, NB, decode, encode, int2bits, mutate, one_point_crossover,
                random_individual, roulette, run_ga)

random.seed(0)
np.random.seed(0)
results = []


def report(name, passed, detail):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}\n        {detail}")


# T1. Roulette rule: empirical selection frequencies must match f_i / sum(f).
#     Chi-square goodness-of-fit; a large p-value means no evidence of mismatch.
pop = list(range(5))
fits = [0.10, 0.20, 0.30, 0.15, 0.25]
n = 100_000
counts = Counter(roulette(pop, fits) for _ in range(n))
obs = np.array([counts[i] for i in pop])
exp = np.array(fits) / sum(fits) * n
p = chisquare(obs, exp).pvalue
report("T1 roulette frequencies match f_i / sum(f)",
       p > 0.01,
       f"observed {np.round(obs / n, 4).tolist()} vs expected {np.round(exp / n, 4).tolist()}, "
       f"chi-square p = {p:.3f}")

# T1b. Edge case: all fitness values are 0 -> uniform selection (no division by 0)
counts = Counter(roulette(pop, [0, 0, 0, 0, 0]) for _ in range(50_000))
obs = np.array([counts[i] for i in pop])
p = chisquare(obs).pvalue
report("T1b all-zero fitness falls back to uniform selection",
       p > 0.01, f"frequencies {np.round(obs / 50_000, 3).tolist()}, chi-square p = {p:.3f}")

# T1c. Edge case: one individual has all the fitness -> it is always selected
picks = {roulette(pop, [0, 0, 1, 0, 0]) for _ in range(5_000)}
report("T1c a single non-zero fitness is always selected", picks == {2}, f"selected set {picks}")

# T1d. Selection pressure with REAL F1 values (close together, ~0.90-0.96).
#      Ratio of selection probability between best and worst individual.
real = np.array([0.9592, 0.9533, 0.9511, 0.9467, 0.9020, 0.8983])
ratio = real.max() / real.min()
report("T1d (diagnostic) roulette selection pressure on real F1 values",
       True, f"P(best)/P(worst) = {ratio:.3f}  -> roulette is almost uniform when F1 values are close")

# T2. Encoding: every chromosome decodes to a legal (B, act); encode/decode round-trip.
all_ok, roundtrip = True, True
for b in range(2 ** NB):
    for a in range(3):
        ch = int2bits(b, NB) + int2bits(a, NA)
        B, act = decode(ch)
        all_ok &= 16 <= B <= 1024 and act in ACT_LIST
        roundtrip &= decode(encode(B, act)) == (B, act)
report("T2 all 3 x 1024 chromosomes decode to legal values; round-trip exact",
       all_ok and roundtrip,
       f"B range [{decode([0] * 12)[0]}, {decode([1] * 10 + [0, 0])[0]}], round-trip = {roundtrip}")

# T2b. Edge case: invalid activation code '11' is repaired WITHOUT bias.
acts = Counter(decode(random_individual())[1] for _ in range(60_000))
obs = np.array([acts[a] for a in ACT_LIST])
p = chisquare(obs).pvalue
mod3 = Counter(ACT_LIST[x % 3] for x in np.random.randint(0, 4, 60_000))   # the naive alternative
report("T2b repair of invalid code '11' keeps activations uniform",
       p > 0.01,
       f"repair: {dict(acts)} (p = {p:.3f});  naive '% 3' would give {dict(mod3)} (relu doubled)")

# T3. One-point crossover invariants.
ok_conserve, ok_identical, cuts = True, True, Counter()
for _ in range(20_000):
    p1, p2 = random_individual(), random_individual()
    c1, c2 = one_point_crossover(p1, p2)
    # Before repair, each locus keeps the two parental alleles; check the B bits
    ok_conserve &= all(sorted([c1[i], c2[i]]) == sorted([p1[i], p2[i]]) for i in range(NB))
    # identical parents must produce identical children
    q1, q2 = one_point_crossover(p1, p1)
    ok_identical &= q1 == p1 and q2 == p1
    # recover the cut point from two parents that differ at EVERY locus
    # (act codes 01 vs 10 so the first child never needs repair)
    z, o = [0] * NB + [0, 1], [1] * NB + [1, 0]
    a, _ = one_point_crossover(z, o)
    cuts[next((i for i in range(12) if a[i] != z[i]), 12)] += 1
report("T3 crossover conserves parental alleles; identical parents -> identical children",
       ok_conserve and ok_identical, f"conserve = {ok_conserve}, identical = {ok_identical}")
obs = np.array([cuts[c] for c in range(1, 12)])
p = chisquare(obs).pvalue
report("T3b cut point is uniform over the 11 valid positions (never 0 or 12)",
       p > 0.01 and cuts[12] == 0, f"cut counts {obs.tolist()}, chi-square p = {p:.3f}")

# T4. Mutation rate: observed flip rate on the B bits equals pm.
pm, flips, total = 1 / 12, 0, 0
for _ in range(20_000):
    ch = random_individual()
    m = mutate(ch, pm)
    flips += sum(a != b for a, b in zip(ch[:NB], m[:NB]))
    total += NB
report("T4 mutation flip rate equals pm", abs(flips / total - pm) < 0.005,
       f"observed {flips / total:.4f}, expected {pm:.4f}")
report("T4b pm = 0 never changes a chromosome",
       all(mutate(c, 0) == c for c in (random_individual() for _ in range(2000))), "")

# T5. Age-based selection invariants, checked on a cheap random fitness.
#     With N individuals and k children per generation, every individual must
#     be removed after at most ceil(N / k) generations, and the population
#     size must stay N.
N, k, G = 10, 4, 40
_, log = run_ga(lambda B, a: random.random(), N=N, k=k, generations=G, verbose=False)
max_age = max(max(r["ages"]) for r in log)
sizes = {len(r["population"]) for r in log}
newborn = all(r["ages"].count(0) == k for r in log[1:])
bound = int(np.ceil(N / k)) - 1
report("T5 age-based selection: constant size, k newborns per generation, bounded lifespan",
       sizes == {N} and newborn and max_age <= bound,
       f"population sizes {sizes}, newborns/gen = {k}, max age observed {max_age} (bound {bound})")

print(f"\n{sum(results)}/{len(results)} checks passed")
