"""Simulate the Lilliefors distribution (the Kolmogorov-Smirnov distance of a normal sample from the
normal with the sample's own mean and SD) and print the table refract/stats/normality.py embeds
(LILLIEFORS_P, LILLIEFORS_N, LILLIEFORS_Q): for each n, sqrt(n) D at the upper-tail probabilities P.

Prism reports the Dallal-Wilkinson P only up to 0.10 ("P > 0.10" above). The table decides a test at
a significance level above 0.10 from a supported P instead of that bound (E-audit6, H30).

Usage: .venv/bin/python -I tools/lilliefors_table.py [--reps 400000] [--seed 20261215]
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy import stats

P = (0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)
N = (5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 1000)


def distances(n: int, reps: int, rng: np.random.Generator, chunk: int = 20000) -> np.ndarray:
    out = []
    i = np.arange(1, n + 1)
    for start in range(0, reps, chunk):
        x = rng.standard_normal((min(chunk, reps - start), n))
        z = np.sort((x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, ddof=1, keepdims=True), axis=1)
        c = stats.norm.cdf(z)
        out.append(np.maximum((i / n - c).max(axis=1), (c - (i - 1) / n).max(axis=1)))
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400000)
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    print(f"# tools/lilliefors_table.py --reps {a.reps} --seed {a.seed}")
    print(f"LILLIEFORS_P = {P}")
    print(f"LILLIEFORS_N = {N}")
    print("LILLIEFORS_Q = (  # sqrt(n) D exceeded with probability P, per n")
    for n in N:
        d = distances(n, a.reps, rng)
        q = np.quantile(d, [1 - p for p in P]) * np.sqrt(n)
        print("    (" + ", ".join(f"{v:.4f}" for v in q) + f"),  # n = {n}")
    print(")")


if __name__ == "__main__":
    main()
