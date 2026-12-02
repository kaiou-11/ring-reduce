#include <stdio.h>
#include <stdlib.h>
#include "allreduce.h"

void allreduce_recursive_doubling(float *buf, int n, MPI_Comm comm)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    if (P == 1) return;
    if (P & (P - 1)) {
        if (rank == 0)
            fprintf(stderr, "recursive doubling needs P = power of 2 (got %d)\n", P);
        MPI_Abort(comm, 1);
    }

    float *tmp = malloc((size_t)n * sizeof(float));
    /* Step k: swap the whole vector with the partner across dimension k. */
    for (int mask = 1; mask < P; mask <<= 1) {
        int partner = rank ^ mask;
        MPI_Sendrecv(buf, n, MPI_FLOAT, partner, mask,
                     tmp, n, MPI_FLOAT, partner, mask,
                     comm, MPI_STATUS_IGNORE);
        for (int i = 0; i < n; i++) buf[i] += tmp[i];
    }
    free(tmp);
}
