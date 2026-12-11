"""Data-parallel training with my own all-reduce (from scratch: NumPy + MPI).

Every rank holds the same MLP (784 -> H -> H -> 10), trains on its own
mini-batches, and after each backward pass the gradients are summed across
ranks with one of my C all-reduce algorithms (called through ctypes), then
averaged. All parameters and gradients live in ONE contiguous float32 buffer,
so the all-reduce runs on the gradient memory directly, with no copies.

    srun -n 8 python train/train.py --algo ring --out results/train_ring_P8.csv

Weak scaling: the per-worker batch is fixed, so P workers process P times
more images per step. Data is synthetic (10 Gaussian classes) so it runs on
compute nodes without internet; pass --data file.npz (X: N x 784, y: N) to use
a real dataset such as MNIST.
"""
import argparse
import ctypes
import os
import time

import numpy as np
from mpi4py import MPI

ALGOS = {"naive": 0, "recursive_doubling": 1, "ring": 2, "MPI_Allreduce": 3}


def load_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    lib = ctypes.CDLL(os.path.join(here, "..", "build", "libringreduce.so"), mode=ctypes.RTLD_GLOBAL)
    lib.rr_allreduce.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
    lib.rr_allreduce.restype = ctypes.c_int
    return lib


class MLP:
    """Parameters are views into one flat buffer; so are the gradients."""

    def __init__(self, sizes, seed=0):
        self.shapes = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.shapes += [(a, b), (b,)]
        total = sum(int(np.prod(s)) for s in self.shapes)
        self.flat = np.zeros(total, dtype=np.float32)
        self.grad = np.zeros(total, dtype=np.float32)
        self.params, self.grads, off = [], [], 0
        for s in self.shapes:
            k = int(np.prod(s))
            self.params.append(self.flat[off:off + k].reshape(s))
            self.grads.append(self.grad[off:off + k].reshape(s))
            off += k
        rng = np.random.default_rng(seed)               # same seed on every rank
        for i in range(0, len(self.params), 2):
            fan_in = self.params[i].shape[0]
            self.params[i][...] = rng.standard_normal(self.params[i].shape) * np.sqrt(2.0 / fan_in)

    def forward_backward(self, x, y):
        acts, h = [x], x
        nl = len(self.params) // 2
        for l in range(nl):
            h = h @ self.params[2 * l] + self.params[2 * l + 1]
            if l < nl - 1:
                h = np.maximum(h, 0)
            acts.append(h)
        z = h - h.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
        acc = (p.argmax(1) == y).mean()
        d = p
        d[np.arange(len(y)), y] -= 1
        d /= len(y)
        for l in reversed(range(nl)):
            self.grads[2 * l][...] = acts[l].T @ d
            self.grads[2 * l + 1][...] = d.sum(0)
            if l > 0:
                d = (d @ self.params[2 * l].T) * (acts[l] > 0)
        return float(loss), float(acc)


class SyntheticData:
    def __init__(self, dim=784, classes=10, noise=3.0, seed=0):
        self.means = np.random.default_rng(seed).standard_normal((classes, dim)).astype(np.float32)
        self.noise, self.classes, self.dim = noise, classes, dim

    def batch(self, rng, n):
        y = rng.integers(0, self.classes, n)
        x = self.means[y] + self.noise * rng.standard_normal((n, self.dim)).astype(np.float32)
        return x, y


class NpzData:
    def __init__(self, path):
        d = np.load(path)
        self.X = d["X"].reshape(len(d["X"]), -1).astype(np.float32)
        self.X /= max(1.0, float(self.X.max()))
        self.y = d["y"].astype(np.int64)
        self.dim, self.classes = self.X.shape[1], int(self.y.max()) + 1

    def batch(self, rng, n):
        idx = rng.integers(0, len(self.y), n)
        return self.X[idx], self.y[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=list(ALGOS), default="ring")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64, help="per-worker batch size")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--bucket-mb", type=float, default=0, help="all-reduce in buckets of this size (0 = one buffer)")
    ap.add_argument("--data", default="synthetic")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, P = comm.Get_rank(), comm.Get_size()
    if a.algo == "recursive_doubling" and P & (P - 1):
        if rank == 0:
            print("recursive_doubling needs P = power of 2; skipping")
        return
    lib, fcomm = load_lib(), comm.py2f()

    data = SyntheticData() if a.data == "synthetic" else NpzData(a.data)
    model = MLP([data.dim, a.hidden, a.hidden, data.classes])
    rng = np.random.default_rng(1000 + rank)            # different data shard per rank
    n = model.grad.size
    bucket = int(a.bucket_mb * (1 << 20) / 4) if a.bucket_mb > 0 else n
    gptr = model.grad.ctypes.data

    def allreduce_grads():
        for off in range(0, n, bucket):
            k = min(bucket, n - off)
            ptr = ctypes.cast(gptr + 4 * off, ctypes.POINTER(ctypes.c_float))
            if lib.rr_allreduce(ALGOS[a.algo], ptr, k, fcomm) != 0:
                raise RuntimeError("all-reduce failed")
        model.grad /= P

    losses, accs = [], []
    t_comp = t_comm = 0.0
    warmup = 5
    comm.Barrier()
    for step in range(a.steps + warmup):
        if step == warmup:
            comm.Barrier()
            t_start, t_comp, t_comm = time.perf_counter(), 0.0, 0.0
        t0 = time.perf_counter()
        x, y = data.batch(rng, a.batch)
        loss, acc = model.forward_backward(x, y)
        t1 = time.perf_counter()
        allreduce_grads()
        t2 = time.perf_counter()
        model.flat -= a.lr * model.grad
        t_comp += t1 - t0
        t_comm += t2 - t1
        losses.append(loss)
        accs.append(acc)
    comm.Barrier()
    elapsed = time.perf_counter() - t_start

    # Every rank must hold identical parameters after synchronous SGD.
    checksum = float(np.abs(model.flat).sum(dtype=np.float64))
    cs = comm.allgather(checksum)
    drift = (max(cs) - min(cs)) / max(cs)

    final_loss = comm.allreduce(float(np.mean(losses[-10:])), op=MPI.SUM) / P
    final_acc = comm.allreduce(float(np.mean(accs[-10:])), op=MPI.SUM) / P
    comm_frac = comm.allreduce(t_comm / (t_comm + t_comp), op=MPI.MAX)
    ips = P * a.batch * a.steps / elapsed
    if rank == 0:
        print(f"{a.algo:18s} P={P:3d} params={n / 1e6:.2f}M grad={4 * n / 2**20:.1f}MB  "
              f"{ips:8.0f} img/s  comm {comm_frac * 100:4.1f}% of step  loss {losses[0]:.3f}->{final_loss:.3f}  "
              f"acc {final_acc * 100:.1f}%  param drift {drift:.1e}")
        if a.out:
            new = not os.path.exists(a.out)
            with open(a.out, "a") as f:
                if new:
                    f.write("algo,P,batch,params,bucket_mb,steps,images_per_s,comm_frac,final_loss,final_acc,param_drift\n")
                f.write(f"{a.algo},{P},{a.batch},{n},{a.bucket_mb},{a.steps},{ips:.1f},{comm_frac:.4f},"
                        f"{final_loss:.4f},{final_acc:.4f},{drift:.2e}\n")


if __name__ == "__main__":
    main()
