# ga.py - Genetic Algorithm (roulette-wheel selection, one-point crossover,
#         age-based survivor selection), implemented from scratch.
#
# Chromosome encoding (12 bits):
#   bits 0-9  : batch size B, integer b in [0, 1023] mapped linearly onto [16, 1024]
#   bits 10-11: activation, 00 = relu, 01 = sigmoid, 10 = tanh, 11 = INVALID (repaired)
import random
import numpy as np

ACT_LIST = ["relu", "sigmoid", "tanh"]
NB, NA = 10, 2                      # number of bits for B and for the activation
B_MIN, B_MAX = 16, 1024


def bits2int(bits):
    return int("".join(map(str, bits)), 2)


def int2bits(x, n):
    return [int(c) for c in format(x, f"0{n}b")]


def repair(ch):
    """Edge case: the 2 activation bits can decode to 3 ('11'), which is not a
    valid activation. Re-sample a valid code uniformly instead of using '% 3',
    because '% 3' would map both '00' and '11' to relu and bias the search."""
    ch = list(ch)
    if bits2int(ch[NB:]) == 3:
        ch[NB:] = random.choice([[0, 0], [0, 1], [1, 0]])
    return ch


def decode(ch):
    """Chromosome -> (B, activation). B is always inside [16, 1024]."""
    b = bits2int(ch[:NB])
    B = B_MIN + round(b * (B_MAX - B_MIN) / (2 ** NB - 1))
    return B, ACT_LIST[bits2int(ch[NB:])]


def encode(B, act):
    """(B, activation) -> chromosome (inverse of decode, used in tests)."""
    b = round((B - B_MIN) * (2 ** NB - 1) / (B_MAX - B_MIN))
    return int2bits(b, NB) + int2bits(ACT_LIST.index(act), NA)


def random_individual():
    return repair([random.randint(0, 1) for _ in range(NB + NA)])


def roulette(pop, fits):
    """Roulette rule: P(select i) = f_i / sum(f).
    Edge case: if every fitness is 0, fall back to uniform selection."""
    f = np.asarray(fits, dtype=float)
    s = f.sum()
    p = f / s if s > 0 else np.full(len(f), 1.0 / len(f))
    return pop[np.random.choice(len(pop), p=p)]


def one_point_crossover(p1, p2):
    """Pick one cut point c in [1, L-1]; swap the tails after c."""
    c = random.randint(1, len(p1) - 1)
    return repair(p1[:c] + p2[c:]), repair(p2[:c] + p1[c:])


def mutate(ch, pm):
    """Bit-flip mutation with probability pm per bit."""
    return repair([1 - g if random.random() < pm else g for g in ch])


def run_ga(fitness, N=10, k=4, generations=15, pm=1 / 12, seed=0, verbose=True,
           selection="roulette", elitism=False):
    """
    fitness(B, act) -> float >= 0 (validation macro-F1).
    N : population size
    k : offspring per generation; age-based selection removes the k OLDEST
        individuals, so each individual lives about N/k generations.
    selection / elitism: only used for ablation tests (defaults = assignment spec).
      selection="uniform" picks parents uniformly at random (no fitness pressure);
      elitism=True protects the current best individual from age-based removal.
    Returns (best (B, act) in the LAST generation, per-generation log).
    """
    pick = roulette if selection == "roulette" else (lambda p, f: p[np.random.randint(len(p))])
    random.seed(seed)
    np.random.seed(seed)
    pop = [random_individual() for _ in range(N)]
    ages = [0] * N
    fits = [fitness(*decode(c)) for c in pop]
    log = []

    def record(g):
        log.append({
            "generation": g,
            "avg": float(np.mean(fits)),
            "max": float(np.max(fits)),
            "population": [list(decode(c)) for c in pop],
            "fitness": [float(f) for f in fits],
            "ages": list(ages),
        })
        if verbose:
            bB, bA = decode(pop[int(np.argmax(fits))])
            print(f"gen {g:2d} | avg {np.mean(fits):.4f} | max {np.max(fits):.4f} "
                  f"| best B={bB}, act={bA}")

    record(0)
    for g in range(1, generations + 1):
        # 1) Parent selection (roulette) + one-point crossover + mutation
        kids = []
        while len(kids) < k:
            c1, c2 = one_point_crossover(pick(pop, fits), pick(pop, fits))
            kids += [mutate(c1, pm), mutate(c2, pm)]
        kids = kids[:k]
        kid_fits = [fitness(*decode(c)) for c in kids]

        # 2) Age-based survivor selection: the k oldest die (ties broken randomly)
        order = sorted(range(N), key=lambda i: (-ages[i], random.random()))
        if elitism:                                   # ablation only
            b = int(np.argmax(fits))
            order.remove(b)
            order.append(b)                           # best is never among the k removed
        keep = order[k:]
        pop = [pop[i] for i in keep] + kids
        fits = [fits[i] for i in keep] + kid_fits
        ages = [ages[i] + 1 for i in keep] + [0] * k
        record(g)

    best = pop[int(np.argmax(fits))]
    return decode(best), log
