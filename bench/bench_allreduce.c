/* Microbenchmark: time each algorithm over message sizes, print CSV.
 * Run: mpirun -np 8 ./build/bench_allreduce > results/bench_P8.csv
 * Optional arg: max message size in bytes (default 64 MB).
 * Columns: algo,P,bytes,time_us (median),busbw_GBps
 * Bus bandwidth = 2(P-1)/P * bytes / time, the standard all-reduce metric. */
#include <stdio.h>
#include <stdlib.h>
#include "../csrc/allreduce.h"

#define REPS 20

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
    long max_bytes = argc > 1 ? atol(argv[1]) : (64L << 20);

    const char *names[] = {"naive", "recursive_doubling", "ring", "MPI_Allreduce"};
    int pow2 = (P & (P - 1)) == 0;
    if (rank == 0) printf("algo,P,bytes,time_us,busbw_GBps\n");

    float *buf = malloc(max_bytes), *out = malloc(max_bytes);
    double t[REPS];
    for (long bytes = 8; bytes <= max_bytes; bytes *= 2) {
        int n = (int)(bytes / sizeof(float));
        int reps = bytes > (1L << 20) ? 5 : REPS;
        for (int a = 0; a < 4; a++) {
            if (a == 1 && !pow2) continue;
            for (int r = 0; r < reps; r++) {
                for (int i = 0; i < n; i++) buf[i] = 1.0f;
                MPI_Barrier(MPI_COMM_WORLD);
                double t0 = MPI_Wtime();
                if (a == 0) allreduce_naive(buf, n, MPI_COMM_WORLD);
                else if (a == 1) allreduce_recursive_doubling(buf, n, MPI_COMM_WORLD);
                else if (a == 2) allreduce_ring(buf, n, MPI_COMM_WORLD);
                else MPI_Allreduce(buf, out, n, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
                double dt = MPI_Wtime() - t0, slowest;
                MPI_Allreduce(&dt, &slowest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                t[r] = slowest;
            }
            qsort(t, reps, sizeof(double), cmp);
            double med = t[reps / 2];
            if (rank == 0)
                printf("%s,%d,%ld,%.2f,%.3f\n", names[a], P, bytes, med * 1e6,
                       2.0 * (P - 1) / P * bytes / med / 1e9);
        }
    }
    free(buf); free(out);
    MPI_Finalize();
    return 0;
}
