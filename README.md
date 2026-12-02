# RingReduce: Bandwidth-Optimal All-Reduce for Distributed Deep Learning

**CSCI596 Final Project (Fall 2026)** · KAI · *Work in progress: preliminary repository*

Implementing ring all-reduce from scratch with **MPI + CUDA**, comparing it with the hypercube sum from class and with NVIDIA NCCL, and using it to train a neural network across GPUs.

---

## 1. The problem

Every large AI model is trained in parallel (**data parallelism**). Each of P workers holds a copy of the model, computes gradients on its own slice of the data, and then **all workers must sum their gradient vectors** before taking the next step. This operation is **all-reduce**, and it runs on every training step.

Gradients are huge: a 100M-parameter model means **~400 MB** of data to sum on every step. In CSCI596 we computed global sums with **recursive doubling on a hypercube**, which is ideal for *one number* but sends the *whole vector* log₂P times. For large vectors, **communication, not computation, becomes the bottleneck**.

| Algorithm | Messages (latency) | Data sent per process | Example: 400 MB, P = 16 |
|---|---|---|---|
| Naive (gather to rank 0) | 2(P−1) at rank 0 | 2(P−1)·n at rank 0 | **12 GB** through one rank |
| Recursive doubling (class) | log₂P | n·log₂P | **1.6 GB** |
| **Ring** | 2(P−1) | 2·(P−1)/P·n ≈ **2n** | **0.75 GB** |

**Research question:** *For which message sizes and process counts does each algorithm win? Can a simple cost model predict the crossover, and how much training speedup does the right choice buy?*

## 2. Methods

### Ring all-reduce

<p align="center"><img src="docs/ring_allreduce.svg" width="620" alt="One step of ring reduce-scatter with 4 ranks"></p>

Split the vector into P chunks and arrange the ranks in a ring.
1. **Reduce-scatter (P−1 steps):** each rank sends one chunk to its right neighbor, receives one from its left, and adds it in. Afterwards each rank owns one fully summed chunk.
2. **All-gather (P−1 steps):** pass the finished chunks around the ring until every rank has all of them.

### Plan

| Phase | What | Tools |
|---|---|---|
| 1. CPU collectives | Naive, binomial tree, recursive doubling and ring, using **only MPI point-to-point calls**; verified against `MPI_Allreduce` | C, MPI |
| 2. Cost model | Measure latency α, inverse bandwidth β and reduction cost γ on CARC (ping-pong); predict the crossover size n* | C, Python |
| 3. GPU version | Gradients on the GPU: CUDA kernels for chunk reduction, CUDA streams to overlap copy and compute, CUDA-aware MPI vs host staging, **compare against NCCL** | CUDA, MPI, NCCL |
| 4. Real training | Plug my all-reduce into a from-scratch data-parallel trainer (ResNet-18 / CIFAR-10) with gradient bucketing; compare with PyTorch DDP | Python, PyTorch |
| 5. Scaling study | Benchmarks for 8 B–256 MB messages, P = 2–32; strong and weak scaling on CARC Discovery | SLURM |

### Cost model (α–β–γ)

$$T_{\text{RD}} = \log_2 P\,(\alpha + n\beta + n\gamma) \qquad T_{\text{ring}} = 2(P-1)\,\alpha + 2\tfrac{P-1}{P}\,n\beta + \tfrac{P-1}{P}\,n\gamma$$

Ring pays more latency but its bandwidth term stays ≈ 2nβ for any P. Setting T_RD = T_ring predicts the crossover size n*.

## 3. Expected results

- **Crossover:** recursive doubling wins for small, latency-bound messages; ring wins above n*, and the cost model predicts n* within 2×.
- **Large gradients:** at P = 16, ring should be about log₂P / 2 = **2× faster** than recursive doubling.
- **GPU:** my CUDA ring should approach NCCL's bus bandwidth within one node, showing where NCCL's extra tricks matter.
- **Training:** ring + bucketing reaches **≥ 80% scaling efficiency at 16 workers**, while the naive approach collapses.

## Repository layout

```
ringreduce/
├── csrc/            # all-reduce algorithms (C + MPI): naive.c, recursive_doubling.c, ring.c
├── tests/           # correctness test against MPI_Allreduce
├── bench/           # microbenchmark: time and bus bandwidth vs message size
├── slurm/           # CARC Discovery job scripts
├── docs/            # figures
└── results/         # benchmark CSVs (coming)
```

## Build and run

```bash
make                 # builds build/test_allreduce and build/bench_allreduce
make test NP=4       # correctness: every algorithm vs MPI_Allreduce
make bench NP=8      # CSV: algo,P,bytes,time_us,busbw_GBps
sbatch slurm/test.slurm   # on CARC Discovery
```

## Roadmap

- [x] Repository scaffold, Makefile, SLURM script
- [x] Naive, recursive doubling and ring all-reduce (CPU, MPI point-to-point)
- [x] Correctness test vs `MPI_Allreduce` (passes for P = 2, 3, 4, 8)
- [x] Benchmark driver
- [ ] Binomial tree all-reduce
- [ ] Ping-pong measurement of α, β; cost-model predictions
- [ ] Full benchmark sweep on CARC (multi-node) + plots
- [ ] CUDA version: GPU buffers, reduction kernels, CUDA-aware MPI; NCCL comparison
- [ ] Data-parallel trainer with gradient bucketing; scaling study vs PyTorch DDP

## References

- R. Thakur, R. Rabenseifner, W. Gropp, "Optimization of collective communication operations in MPICH," *IJHPCA* 19(1), 2005.
- P. Patarasuk, X. Yuan, "Bandwidth optimal all-reduce algorithms for clusters of workstations," *JPDC* 69(2), 2009.
- A. Sergeev, M. Del Balso, "Horovod: fast and easy distributed deep learning in TensorFlow," arXiv:1802.05799, 2018.
- S. Li et al., "PyTorch Distributed: experiences on accelerating data parallel training," *VLDB* 13(12), 2020.
