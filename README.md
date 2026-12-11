# RingReduce: Bandwidth-Optimal All-Reduce for Distributed Deep Learning

**CSCI596 Final Project (Fall 2026)** · KAI

I implemented ring all-reduce from scratch with MPI and CUDA and compared it with the hypercube sum from class (recursive doubling), a naive gather-and-broadcast, `MPI_Allreduce` and NVIDIA NCCL. I also built a latency–bandwidth cost model that predicts when each algorithm wins, and used my all-reduce to train a neural network data-parallel on USC CARC.

---

## 1. Problem

Large AI models are trained with **data parallelism**: each of P workers holds a copy of the model, computes gradients on its own slice of data, and then **all workers must sum their gradient vectors** before the next step. This operation is **all-reduce**, and it runs on every training step.

In CSCI596 we summed one number per process with **recursive doubling on a hypercube**. The same algorithm works on vectors, but in every round each process sends its *entire* vector. Gradients are large (a 100M-parameter model means ~400 MB per step), so **communication, not computation, becomes the bottleneck**.

| Algorithm | Messages (latency) | Data sent per process | Example: 400 MB, P = 16 |
|---|---|---|---|
| Naive (gather to rank 0) | 2(P−1) at rank 0 | 2(P−1)·n at rank 0 | **12 GB** through one rank |
| Recursive doubling (class) | log₂P | n·log₂P | **1.6 GB** |
| **Ring** | 2(P−1) | 2·(P−1)/P·n ≈ **2n** | **0.75 GB** |

**Research questions**
1. For which message sizes and process counts does each algorithm win?
2. Can a simple α–β–γ cost model predict the crossover where ring overtakes recursive doubling?
3. How close does my GPU ring get to NVIDIA's NCCL, and how much does CUDA-aware MPI help?
4. Does the algorithm choice change end-to-end training throughput?

## 2. Methods

### 2.1 Algorithms (C + MPI point-to-point only)

<p align="center"><img src="docs/ring_allreduce.svg" width="620" alt="One step of ring reduce-scatter with 4 ranks"></p>

| File | Algorithm |
|---|---|
| [`csrc/naive.c`](csrc/naive.c) | Every rank sends to rank 0, which sums and sends the result back |
| [`csrc/recursive_doubling.c`](csrc/recursive_doubling.c) | Round k: swap the full vector with rank `r XOR 2^k` and add (hypercube; P must be a power of 2) |
| [`csrc/ring.c`](csrc/ring.c) | Split into P chunks. **Reduce-scatter** (P−1 steps: send one chunk right, receive one from the left, add), then **all-gather** (P−1 steps: pass the finished chunks around). Handles n not divisible by P |

All three use `MPI_Sendrecv` (so a ring of simultaneous sends cannot deadlock) and are checked against `MPI_Allreduce` in [`tests/test_allreduce.c`](tests/test_allreduce.c). Results differ from `MPI_Allreduce` only by float rounding, because each algorithm adds in a different order (order-invariant summation, as in lecture).

### 2.2 Cost model

With α = latency per message, β = time per byte sent, γ = time per byte added, and n = bytes per process:

$$T_{\text{naive}} \approx 2(P-1)(\alpha + n\beta) + (P-1)\,n\gamma$$

$$T_{\text{RD}} = \log_2 P\,(\alpha + n\beta + n\gamma)$$

$$T_{\text{ring}} = 2(P-1)\,\alpha + 2\tfrac{P-1}{P}\,n\beta + \tfrac{P-1}{P}\,n\gamma$$

Setting T_RD = T_ring gives the predicted crossover

$$n^* = \frac{\alpha\,\big(2(P-1) - \log_2 P\big)}{\log_2 P\,(\beta+\gamma) - \frac{P-1}{P}(2\beta+\gamma)}$$

α and β come from an MPI ping-pong between two nodes ([`bench/pingpong.c`](bench/pingpong.c)); γ comes from timing the add loop. The fitting code is in [`analysis/costmodel.py`](analysis/costmodel.py).

### 2.3 GPU version (CUDA + NCCL)

[`gpu/bench_gpu.cu`](gpu/bench_gpu.cu) runs the same ring and recursive-doubling schedules on vectors in **GPU memory**, one MPI rank per GPU:
- the reduction `dst[i] += src[i]` is a **CUDA kernel**;
- chunks move between GPUs either **host-staged** (GPU→host copy into pinned memory, `MPI_Sendrecv`, host→GPU copy) or with **CUDA-aware MPI** (`MPI_Sendrecv` directly on GPU pointers, detected with `MPIX_Query_cuda_support`);
- **`ncclAllReduce`** is the reference, with the NCCL communicator bootstrapped by broadcasting `ncclUniqueId` over MPI.

Every variant is verified against NCCL before timing.

### 2.4 Data-parallel training

[`train/train.py`](train/train.py) trains an MLP (784 → 1024 → 1024 → 10, 1.86M parameters, 7.1 MB of gradients) with synchronous SGD. All parameters and gradients live in **one contiguous buffer**, which is passed straight to my C all-reduce through `ctypes` (no copies). Each rank draws its own mini-batches, and a checksum confirms every rank ends with identical parameters. It measures throughput (images/s) and the share of each step spent in communication. Optional `--bucket-mb` splits the all-reduce into buckets.

## 3. Results

All experiments ran on USC CARC Discovery; the scripts are in [`slurm/`](slurm/). Full numbers are in [`results/summary.md`](results/summary.md), which is generated together with the figures by [`analysis/make_plots.py`](analysis/make_plots.py).

| Experiment | Hardware and setup |
|---|---|
| CPU sweep (P = 2–32) | Up to 4 CPU nodes, 8 ranks per node, ranks placed round-robin across nodes (`--distribution=cyclic`). Each point is the median of 20 runs (5 above 1 MB). |
| Cost model | Ping-pong between 2 ranks on 2 different nodes |
| GPU | 1 node with 2× NVIDIA Tesla P100, CUDA 12.6, NCCL 2.21.5. The MPI build was not CUDA-aware, so only the host-staged GPU variants ran. |
| Training | One 32-core CPU node, MLP with 1.86M parameters, 64 images per worker per step, 50 timed steps |

**All-reduce time vs message size, with the cost-model prediction (dotted).** For small messages, latency dominates and the algorithm with fewer steps wins. For large messages, bandwidth dominates and ring wins.

<p align="center"><img src="plots/time_vs_size.png" width="680"></p>

**Predicted vs measured crossover.** This tests whether the cost model predicts where ring overtakes recursive doubling.

<p align="center"><img src="plots/crossover.png" width="520"></p>

**Bus bandwidth vs number of processes for large messages.** Ring's bandwidth should stay nearly flat as P grows, while recursive doubling and naive fall off.

<p align="center"><img src="plots/busbw_vs_P.png" width="620"></p>

**GPU: my CUDA ring vs NCCL.**

<p align="center"><img src="plots/gpu_busbw.png" width="620"></p>

**Training throughput (weak scaling).**

<p align="center"><img src="plots/training_scaling.png" width="620"></p>

### Key findings

**1. Ring wins for large messages, and its lead grows with P.** At 64 MB, ring's bus bandwidth was 1.7×, 2.1×, 2.3× and 2.6× that of recursive doubling at P = 4, 8, 16 and 32. The α–β–γ model predicts 1.8×, 2.3×, 2.8× and 3.4×: close at P = 4 and 8, and an overestimate at larger P.

| P | Naive | Recursive doubling | Ring | `MPI_Allreduce` |
|---|---|---|---|---|
| 4 | 2.08 | 2.76 | **4.71** | 3.57 |
| 8 | 1.14 | 1.80 | **3.85** | 0.74 |
| 16 | 0.58 | 0.51 | 1.15 | **1.31** |
| 32 | 0.28 | 0.22 | 0.57 | **0.63** |

*Bus bandwidth (GB/s) at 64 MB per process.*

**2. Naive collapses, as expected.** Its bandwidth fell 13× from P = 2 to P = 32 (3.68 → 0.28 GB/s), because every byte passes through rank 0.

**3. My ring is competitive with the MPI library.** It beat `MPI_Allreduce` at P = 2, 4 and 8 (by up to 5× at P = 8) and came within 11–14% of it at P = 16 and 32, where the library likely switches to topology-aware algorithms.

**4. The cost model predicts the direction of the crossover but not its location.** For P ≥ 4, ring overtook recursive doubling at 32 KB at every P, while the model predicted 122–428 KB, 4–14× too large. The model uses α and β from an idle two-node ping-pong (21.7 GB/s). In a real collective, up to 8 ranks per node share one network link, so the bandwidth each process actually gets is far lower (ring achieved 0.6–5.3 GB/s). That makes bandwidth matter at smaller sizes than predicted, which moves the crossover down. That the measured crossover sits at 32 KB for every P suggests it is also tied to an MPI protocol switch for large messages (my hypothesis, not tested). Lesson: **a cost model must use bandwidth measured under contention, not from an idle link.**

**5. Ring's bandwidth does not stay flat on a real cluster.** Theory says ring's per-process traffic is independent of P. In practice its bus bandwidth fell from 4.71 to 0.57 GB/s between P = 4 and P = 32, because with round-robin placement P = 8, 16 and 32 put 2, 4 and 8 ranks on each node, all sharing that node's network link.

**6. GPU: NCCL is 3.1× faster than my host-staged ring.** On 2 P100s at 64 MB, NCCL reached 7.35 GB/s, against 2.35 GB/s for my ring and 2.28 GB/s for recursive doubling. Each of my steps copies GPU → host, sends, then copies host → GPU, one after another. NCCL moves data directly between GPUs and pipelines small slices, so the copies, transfers and additions overlap. With only 2 GPUs, ring and recursive doubling send the same amount of data, so their near-equal speed is expected.

**7. In training, the algorithm changes the speed, not the result.** Every algorithm reached the same final loss (0.031–0.034), confirming the all-reduce is correct inside a real training loop. At P = 32, ring trained at 45,448 images/s: 2.3× naive and 1.3× recursive doubling. `MPI_Allreduce` was fastest from P = 8 on (55,850 images/s at P = 32), matching finding 3. Communication grew from 34–40% of each step at P = 2 to 79–92% at P = 32, so this small model (7.1 MB of gradients against 64 images of compute per step) is communication-bound. That is why weak-scaling efficiency drops to 8–23% at P = 32, and why overlap and larger per-worker batches are the next steps.

## 4. Reproduce

```bash
# on a CARC login node
git clone https://github.com/<your-username>/ringreduce.git && cd ringreduce
module load gcc openmpi
make all && make test NP=4                 # quick correctness check

sbatch slurm/cpu_sweep.slurm               # correctness, ping-pong, sweep P = 2..32
sbatch slurm/gpu_bench.slurm               # CUDA ring / recursive doubling vs NCCL
pip install --user numpy mpi4py            # once, after module load ... python
sbatch slurm/train.slurm                   # training, P = 1..32

pip install --user pandas matplotlib
python analysis/make_plots.py              # -> plots/*.png and results/summary.md
python analysis/costmodel.py results/pingpong.csv results/gamma.csv
```

**GPU build.** `make gpu` needs `nvcc` and NCCL. If NCCL is not available as a module, use the pip wheel:
```bash
pip install --user nvidia-nccl-cu12
NCCL=$(python -c "import nvidia.nccl,os;print(os.path.dirname(nvidia.nccl.__file__))")
make gpu NCCL_HOME=$NCCL NCCL_LIB=-l:libnccl.so.2
```

## Repository layout

```
ringreduce/
├── csrc/       naive.c, recursive_doubling.c, ring.c, capi.c (Python entry point), allreduce.h
├── gpu/        bench_gpu.cu: CUDA ring + recursive doubling vs NCCL
├── bench/      bench_allreduce.c (CPU sweep), pingpong.c (α, β, γ)
├── tests/      test_allreduce.c: every algorithm vs MPI_Allreduce
├── train/      train.py: data-parallel training using my all-reduce
├── analysis/   costmodel.py, make_plots.py
├── slurm/      cpu_sweep.slurm, gpu_bench.slurm, train.slurm
├── results/    raw CSVs + summary.md
├── plots/      figures
└── docs/       diagram
```

## Limitations and next steps

- **Overlap:** the trainer all-reduces after the whole backward pass. Launching each bucket's all-reduce as soon as its gradients are ready (as PyTorch DDP does) would hide most of the communication.
- **GPU pipelining:** the host-staged ring copies, sends and adds each chunk one after another. Splitting chunks into sub-chunks on CUDA streams would overlap the three stages.
- **Topology and contention:** the cost model assumes every link is equal and uncontended. Findings 4 and 5 show that ranks sharing a node's network link dominate at scale. Two natural next steps: calibrate β with all ranks communicating at once, and implement a hierarchical all-reduce (reduce inside each node, then ring across nodes), which is what `MPI_Allreduce` appears to gain from at P ≥ 16.
- **CUDA-aware MPI:** the CUDA-aware variants are implemented but could not be measured, because the MPI build on the GPU node was not CUDA-aware. With only 2 P100s available, the GPU comparison also covers just P = 2.
- **Model:** a NumPy MLP keeps the trainer dependency-free and the gradient buffer under my control; a PyTorch/ResNet version would be closer to production.

## References

- R. Thakur, R. Rabenseifner, W. Gropp, "Optimization of collective communication operations in MPICH," *IJHPCA* 19(1), 2005.
- P. Patarasuk, X. Yuan, "Bandwidth optimal all-reduce algorithms for clusters of workstations," *JPDC* 69(2), 2009.
- A. Sergeev, M. Del Balso, "Horovod: fast and easy distributed deep learning in TensorFlow," arXiv:1802.05799, 2018.
- S. Li et al., "PyTorch Distributed: experiences on accelerating data parallel training," *VLDB* 13(12), 2020.
- NVIDIA Collective Communications Library (NCCL) documentation.
