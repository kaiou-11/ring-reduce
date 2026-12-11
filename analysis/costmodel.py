"""alpha-beta-gamma cost model for all-reduce.

    alpha : seconds per message (latency)
    beta  : seconds per byte sent (1 / bandwidth)
    gamma : seconds per byte reduced (the dst[i] += src[i] loop)
    n     : message size in bytes, P : number of processes

Usage:
    python analysis/costmodel.py results/pingpong.csv results/gamma.csv [P ...]
prints the fitted constants and the predicted ring-vs-recursive-doubling
crossover size for each P.
"""
import math
import sys

import numpy as np
import pandas as pd


def fit_alpha_beta(pingpong_csv):
    """alpha from small messages, beta from the slope over large messages."""
    df = pd.read_csv(pingpong_csv)
    t = df["one_way_us"].to_numpy() * 1e-6
    b = df["bytes"].to_numpy(dtype=float)
    alpha = float(np.median(t[b <= 1024]))
    big = b >= (1 << 20)
    beta = float(np.polyfit(b[big], t[big], 1)[0])
    return alpha, beta


def fit_gamma(gamma_csv):
    df = pd.read_csv(gamma_csv)
    big = df["bytes"] >= (1 << 20)
    return float(np.median(df.loc[big, "add_us"] * 1e-6 / df.loc[big, "bytes"]))


def predict(algo, n, P, alpha, beta, gamma):
    """Predicted time in seconds for one all-reduce of n bytes on P processes."""
    n = np.asarray(n, dtype=float)
    lg = math.log2(P)
    if algo == "naive":
        return 2 * (P - 1) * (alpha + n * beta) + (P - 1) * n * gamma
    if algo == "recursive_doubling":
        return lg * (alpha + n * beta + n * gamma)
    if algo == "ring":
        f = (P - 1) / P
        return 2 * (P - 1) * alpha + 2 * f * n * beta + f * n * gamma
    raise ValueError(algo)


def crossover(P, alpha, beta, gamma):
    """Message size (bytes) above which ring beats recursive doubling.

    Setting T_RD = T_ring:
        n* = alpha (2(P-1) - log2 P) / (log2P (beta+gamma) - (P-1)/P (2 beta + gamma))
    Returns None when the model says ring never wins.
    """
    lg, f = math.log2(P), (P - 1) / P
    denom = lg * (beta + gamma) - f * (2 * beta + gamma)
    if denom <= 0:
        return None
    return alpha * (2 * (P - 1) - lg) / denom


def measured_crossover(bench_df, P):
    """Smallest measured size where ring is faster than recursive doubling
    (and stays faster for every larger size), or None."""
    d = bench_df[bench_df["P"] == P].pivot_table(index="bytes", columns="algo", values="time_us")
    if not {"ring", "recursive_doubling"} <= set(d.columns):
        return None
    ring_wins = (d["ring"] < d["recursive_doubling"]).to_numpy()
    sizes = d.index.to_numpy()
    for i in range(len(sizes)):
        if ring_wins[i:].all():
            return float(sizes[i])
    return None


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    alpha, beta = fit_alpha_beta(sys.argv[1])
    gamma = fit_gamma(sys.argv[2])
    print(f"alpha = {alpha * 1e6:.2f} us   beta = {beta * 1e9:.4f} ns/B "
          f"({1 / beta / 1e9:.2f} GB/s)   gamma = {gamma * 1e9:.4f} ns/B")
    for P in [int(p) for p in sys.argv[3:]] or [4, 8, 16, 32]:
        n = crossover(P, alpha, beta, gamma)
        print(f"P = {P:3d}: predicted crossover n* = " + ("ring never wins" if n is None else f"{n / 1024:.1f} KB"))


if __name__ == "__main__":
    main()
