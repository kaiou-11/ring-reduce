/* Measures the three cost-model constants on the machine it runs on.
 *
 *   alpha, beta : MPI ping-pong between rank 0 and rank P-1 (put them on
 *                 different nodes to measure the network: --ntasks-per-node=1)
 *   gamma       : time per byte of the reduction loop dst[i] += src[i]
 *
 * Usage: mpirun -np 2 ./build/pingpong results/pingpong.csv results/gamma.csv
 *   pingpong.csv: bytes,one_way_us       (median of REPS round trips / 2)
 *   gamma.csv   : bytes,add_us           (median time to add two buffers)
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define REPS 50
#define MAX_BYTES (64L << 20)

static int cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (P < 2 || argc < 3) {
        if (rank == 0) fprintf(stderr, "usage: mpirun -np 2 %s pingpong.csv gamma.csv\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    int peer = (rank == 0) ? P - 1 : 0;
    int active = (rank == 0 || rank == P - 1);
    char *buf = malloc(MAX_BYTES);
    for (long i = 0; i < MAX_BYTES; i++) buf[i] = (char)i;
    double t[REPS];

    FILE *f = NULL;
    if (rank == 0) { f = fopen(argv[1], "w"); fprintf(f, "bytes,one_way_us\n"); }
    for (long bytes = 8; bytes <= MAX_BYTES; bytes *= 2) {
        int reps = bytes > (8L << 20) ? 10 : REPS;
        for (int r = 0; r < reps; r++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            if (active) {
                if (rank == 0) {
                    MPI_Send(buf, (int)bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD);
                    MPI_Recv(buf, (int)bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                } else {
                    MPI_Recv(buf, (int)bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    MPI_Send(buf, (int)bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD);
                }
            }
            t[r] = (MPI_Wtime() - t0) / 2.0;
        }
        qsort(t, reps, sizeof(double), cmp);
        if (rank == 0) fprintf(f, "%ld,%.3f\n", bytes, t[reps / 2] * 1e6);
    }
    if (rank == 0) fclose(f);

    /* gamma: reduction cost, measured on rank 0 only */
    if (rank == 0) {
        FILE *g = fopen(argv[2], "w");
        fprintf(g, "bytes,add_us\n");
        float *a = malloc(MAX_BYTES), *b = malloc(MAX_BYTES);
        for (long i = 0; i < MAX_BYTES / 4; i++) { a[i] = 1.0f; b[i] = 2.0f; }
        for (long bytes = 4096; bytes <= MAX_BYTES; bytes *= 4) {
            long n = bytes / 4;
            for (int r = 0; r < 11; r++) {
                double t0 = MPI_Wtime();
                for (long i = 0; i < n; i++) a[i] += b[i];
                t[r] = MPI_Wtime() - t0;
            }
            qsort(t, 11, sizeof(double), cmp);
            fprintf(g, "%ld,%.3f\n", bytes, t[5] * 1e6);
        }
        volatile float sink = a[0];
        (void)sink;
        fclose(g);
        free(a); free(b);
    }
    free(buf);
    MPI_Finalize();
    return 0;
}
