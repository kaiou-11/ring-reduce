/*
 * GPU all-reduce: my ring and recursive doubling on GPU buffers vs NVIDIA NCCL.
 *
 * Each MPI rank drives one GPU. The vector lives in GPU memory; the reduction
 * dst[i] += src[i] runs as a CUDA kernel. Data moves between GPUs in two ways:
 *   staged : GPU -> host copy, MPI_Sendrecv on host buffers, host -> GPU copy
 *   aware  : MPI_Sendrecv directly on GPU pointers (CUDA-aware MPI)
 * NCCL's ncclAllReduce is the reference.
 *
 * Build: make gpu          Run: srun ./build/bench_gpu [max_bytes] > results/gpu_P4.csv
 * Output CSV: algo,P,bytes,time_us,busbw_GBps   (correctness report on stderr)
 */
#include <cuda_runtime.h>
#include <math.h>
#include <mpi.h>
#include <nccl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(OPEN_MPI) && OPEN_MPI
#include <mpi-ext.h>
#endif

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)
#define NCCL_CHECK(x) do { ncclResult_t r = (x); if (r != ncclSuccess) { \
    fprintf(stderr, "NCCL error %s at %s:%d\n", ncclGetErrorString(r), __FILE__, __LINE__); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

enum { STAGED = 0, AWARE = 1 };

/* Workspace: one chunk-sized device buffer plus pinned host buffers for staging. */
typedef struct {
    float *d_tmp, *h_send, *h_recv;
    cudaStream_t stream;
} work_t;

__global__ void add_kernel(float *dst, const float *src, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

static void gpu_add(float *dst, const float *src, int n, cudaStream_t s)
{
    if (n <= 0) return;
    add_kernel<<<(n + 255) / 256, 256, 0, s>>>(dst, src, n);
    CUDA_CHECK(cudaGetLastError());
}

/* Send d_send[0..scount) to `to` and receive rcount floats from `from` into d_recv,
 * either directly between GPU buffers or staged through pinned host memory. */
static void xfer(const float *d_send, int scount, int to, float *d_recv, int rcount, int from,
                 int tag, int mode, work_t *w, MPI_Comm comm)
{
    if (mode == AWARE) {
        MPI_Sendrecv(d_send, scount, MPI_FLOAT, to, tag, d_recv, rcount, MPI_FLOAT, from, tag,
                     comm, MPI_STATUS_IGNORE);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(w->h_send, d_send, scount * sizeof(float), cudaMemcpyDeviceToHost, w->stream));
        CUDA_CHECK(cudaStreamSynchronize(w->stream));
        MPI_Sendrecv(w->h_send, scount, MPI_FLOAT, to, tag, w->h_recv, rcount, MPI_FLOAT, from, tag,
                     comm, MPI_STATUS_IGNORE);
        CUDA_CHECK(cudaMemcpyAsync(d_recv, w->h_recv, rcount * sizeof(float), cudaMemcpyHostToDevice, w->stream));
    }
}

static int clen(int c, int n, int P) { return n / P + (c < n % P); }
static int coff(int c, int n, int P) { int b = n / P, r = n % P; return c * b + (c < r ? c : r); }
static int md(int a, int P) { return ((a % P) + P) % P; }

/* Ring all-reduce on a GPU buffer: same schedule as csrc/ring.c. */
static void ring_gpu(float *d, int n, int mode, work_t *w, MPI_Comm comm)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    if (P == 1) return;
    int right = md(rank + 1, P), left = md(rank - 1, P);
    for (int s = 0; s < P - 1; s++) {                    /* reduce-scatter */
        int sc = md(rank - s, P), rc = md(rank - s - 1, P);
        xfer(d + coff(sc, n, P), clen(sc, n, P), right, w->d_tmp, clen(rc, n, P), left, s, mode, w, comm);
        gpu_add(d + coff(rc, n, P), w->d_tmp, clen(rc, n, P), w->stream);
        CUDA_CHECK(cudaStreamSynchronize(w->stream));   /* chunk rc is sent next step */
    }
    for (int s = 0; s < P - 1; s++) {                    /* all-gather */
        int sc = md(rank - s + 1, P), rc = md(rank - s, P);
        xfer(d + coff(sc, n, P), clen(sc, n, P), right, d + coff(rc, n, P), clen(rc, n, P), left, P + s,
             mode, w, comm);
        CUDA_CHECK(cudaStreamSynchronize(w->stream));
    }
}

/* Recursive doubling on a GPU buffer (needs a full-size d_tmp). */
static void rd_gpu(float *d, int n, int mode, work_t *w, MPI_Comm comm)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    for (int mask = 1; mask < P; mask <<= 1) {
        xfer(d, n, rank ^ mask, w->d_tmp, n, rank ^ mask, mask, mode, w, comm);
        gpu_add(d, w->d_tmp, n, w->stream);
        CUDA_CHECK(cudaStreamSynchronize(w->stream));
    }
}

static int cmpd(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P, local;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local);
    int ndev;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    CUDA_CHECK(cudaSetDevice(local % ndev));

    long max_bytes = (argc > 1) ? atol(argv[1]) : (256L << 20);
    int aware = 0;
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
    aware = MPIX_Query_cuda_support();
#endif
    if (getenv("RR_NO_AWARE")) aware = 0;
    int pow2 = (P & (P - 1)) == 0;
    if (rank == 0) fprintf(stderr, "P=%d GPUs, CUDA-aware MPI: %s\n", P, aware ? "yes" : "no (staged only)");

    ncclUniqueId id;
    if (rank == 0) NCCL_CHECK(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t nccl;
    NCCL_CHECK(ncclCommInitRank(&nccl, P, id, rank));

    long nmax = max_bytes / 4;
    float *d_buf, *d_ref, *h_init;
    work_t w;
    CUDA_CHECK(cudaMalloc(&d_buf, max_bytes));
    CUDA_CHECK(cudaMalloc(&d_ref, max_bytes));
    CUDA_CHECK(cudaMalloc(&w.d_tmp, max_bytes));
    CUDA_CHECK(cudaMallocHost(&w.h_send, max_bytes));
    CUDA_CHECK(cudaMallocHost(&w.h_recv, max_bytes));
    CUDA_CHECK(cudaStreamCreate(&w.stream));
    h_init = (float *)malloc(max_bytes);
    srand(42 + rank);
    for (long i = 0; i < nmax; i++) h_init[i] = (float)((double)rand() / RAND_MAX) - 0.5f;

    const char *names[] = {"nccl", "ring_cuda_staged", "ring_cuda_aware", "rd_cuda_staged", "rd_cuda_aware"};
    int nalg = 5;

    /* Correctness: every algorithm vs NCCL on a few sizes (incl. n not divisible by P). */
    int sizes[] = {1, 1000, 4097, (int)(nmax < (1 << 20) ? nmax : (1 << 20))};
    float *h_out = (float *)malloc(max_bytes), *h_ref = (float *)malloc(max_bytes);
    for (int k = 0; k < 4; k++) {
        int n = sizes[k];
        CUDA_CHECK(cudaMemcpy(d_ref, h_init, n * 4, cudaMemcpyHostToDevice));
        NCCL_CHECK(ncclAllReduce(d_ref, d_ref, n, ncclFloat, ncclSum, nccl, w.stream));
        CUDA_CHECK(cudaStreamSynchronize(w.stream));
        CUDA_CHECK(cudaMemcpy(h_ref, d_ref, n * 4, cudaMemcpyDeviceToHost));
        for (int a = 1; a < nalg; a++) {
            int is_aware = (a == 2 || a == 4), is_rd = (a >= 3);
            if ((is_aware && !aware) || (is_rd && !pow2)) continue;
            CUDA_CHECK(cudaMemcpy(d_buf, h_init, n * 4, cudaMemcpyHostToDevice));
            if (is_rd) rd_gpu(d_buf, n, is_aware, &w, MPI_COMM_WORLD);
            else ring_gpu(d_buf, n, is_aware, &w, MPI_COMM_WORLD);
            CUDA_CHECK(cudaMemcpy(h_out, d_buf, n * 4, cudaMemcpyDeviceToHost));
            double err = 0, gerr;
            for (int i = 0; i < n; i++) err = fmax(err, fabs(h_out[i] - h_ref[i]));
            MPI_Allreduce(&err, &gerr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            if (rank == 0)
                fprintf(stderr, "check %-18s n=%-8d %s (max abs err %.1e)\n", names[a], n,
                        gerr < 1e-4 * P ? "PASS" : "FAIL", gerr);
        }
    }

    /* Benchmark */
    if (rank == 0) printf("algo,P,bytes,time_us,busbw_GBps\n");
    double t[20];
    for (long bytes = 8; bytes <= max_bytes; bytes *= 2) {
        int n = (int)(bytes / 4), reps = bytes > (1L << 20) ? 10 : 20;
        for (int a = 0; a < nalg; a++) {
            int is_aware = (a == 2 || a == 4), is_rd = (a >= 3);
            if ((is_aware && !aware) || (is_rd && !pow2)) continue;
            for (int r = 0; r < reps + 2; r++) {         /* first 2 = warm-up */
                CUDA_CHECK(cudaMemcpy(d_buf, h_init, bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaDeviceSynchronize());
                MPI_Barrier(MPI_COMM_WORLD);
                double t0 = MPI_Wtime();
                if (a == 0) {
                    NCCL_CHECK(ncclAllReduce(d_buf, d_buf, n, ncclFloat, ncclSum, nccl, w.stream));
                    CUDA_CHECK(cudaStreamSynchronize(w.stream));
                } else if (is_rd) {
                    rd_gpu(d_buf, n, is_aware, &w, MPI_COMM_WORLD);
                } else {
                    ring_gpu(d_buf, n, is_aware, &w, MPI_COMM_WORLD);
                }
                double dt = MPI_Wtime() - t0, slow;
                MPI_Allreduce(&dt, &slow, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                if (r >= 2) t[r - 2] = slow;
            }
            qsort(t, reps, sizeof(double), cmpd);
            double med = t[reps / 2];
            if (rank == 0)
                printf("%s,%d,%ld,%.2f,%.3f\n", names[a], P, bytes, med * 1e6,
                       2.0 * (P - 1) / P * bytes / med / 1e9);
            fflush(stdout);
        }
    }

    ncclCommDestroy(nccl);
    cudaFree(d_buf); cudaFree(d_ref); cudaFree(w.d_tmp);
    cudaFreeHost(w.h_send); cudaFreeHost(w.h_recv);
    free(h_init); free(h_out); free(h_ref);
    MPI_Comm_free(&node);
    MPI_Finalize();
    return 0;
}
