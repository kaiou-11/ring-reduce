#include <stdlib.h>
#include "allreduce.h"

/* Chunk c covers [off(c), off(c) + len(c)); sizes differ by at most 1
 * so n does not have to be divisible by P. */
static int chunk_len(int c, int n, int P) { return n / P + (c < n % P); }
static int chunk_off(int c, int n, int P)
{
    int base = n / P, rem = n % P;
    return c * base + (c < rem ? c : rem);
}
static int mod(int a, int P) { return ((a % P) + P) % P; }

void allreduce_ring(float *buf, int n, MPI_Comm comm)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    if (P == 1) return;

    int right = mod(rank + 1, P), left = mod(rank - 1, P);
    float *tmp = malloc((size_t)(n / P + 1) * sizeof(float));

    /* Phase 1, reduce-scatter: P-1 steps. Send one chunk right, receive one
     * from the left and add it in. Afterwards rank r owns the fully summed
     * chunk (r + 1) mod P. */
    for (int s = 0; s < P - 1; s++) {
        int send_c = mod(rank - s, P), recv_c = mod(rank - s - 1, P);
        MPI_Sendrecv(buf + chunk_off(send_c, n, P), chunk_len(send_c, n, P), MPI_FLOAT, right, s,
                     tmp, chunk_len(recv_c, n, P), MPI_FLOAT, left, s,
                     comm, MPI_STATUS_IGNORE);
        float *dst = buf + chunk_off(recv_c, n, P);
        for (int i = 0, len = chunk_len(recv_c, n, P); i < len; i++) dst[i] += tmp[i];
    }

    /* Phase 2, all-gather: P-1 steps passing finished chunks around the ring,
     * received straight into place (no addition needed). */
    for (int s = 0; s < P - 1; s++) {
        int send_c = mod(rank - s + 1, P), recv_c = mod(rank - s, P);
        MPI_Sendrecv(buf + chunk_off(send_c, n, P), chunk_len(send_c, n, P), MPI_FLOAT, right, P + s,
                     buf + chunk_off(recv_c, n, P), chunk_len(recv_c, n, P), MPI_FLOAT, left, P + s,
                     comm, MPI_STATUS_IGNORE);
    }
    free(tmp);
}
