#include <stdlib.h>
#include "allreduce.h"

void allreduce_naive(float *buf, int n, MPI_Comm comm)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    if (P == 1) return;

    if (rank == 0) {
        float *tmp = malloc((size_t)n * sizeof(float));
        for (int src = 1; src < P; src++) {
            MPI_Recv(tmp, n, MPI_FLOAT, src, 0, comm, MPI_STATUS_IGNORE);
            for (int i = 0; i < n; i++) buf[i] += tmp[i];
        }
        for (int dst = 1; dst < P; dst++)
            MPI_Send(buf, n, MPI_FLOAT, dst, 1, comm);
        free(tmp);
    } else {
        MPI_Send(buf, n, MPI_FLOAT, 0, 0, comm);
        MPI_Recv(buf, n, MPI_FLOAT, 0, 1, comm, MPI_STATUS_IGNORE);
    }
}
