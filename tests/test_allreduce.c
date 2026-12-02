/* Correctness test: every algorithm must match MPI_Allreduce(MPI_SUM).
 * Run: mpirun -np 4 ./build/test_allreduce */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../csrc/allreduce.h"

typedef void (*allreduce_fn)(float *, int, MPI_Comm);

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    const char *names[] = {"naive", "recursive_doubling", "ring"};
    allreduce_fn fns[] = {allreduce_naive, allreduce_recursive_doubling, allreduce_ring};
    int sizes[] = {1, 3, 7, 1000, 4097, 1 << 20};
    int pow2 = (P & (P - 1)) == 0, failures = 0;

    for (int a = 0; a < 3; a++) {
        if (a == 1 && !pow2) {
            if (rank == 0) printf("%-20s SKIP (P=%d is not a power of 2)\n", names[a], P);
            continue;
        }
        double worst = 0.0;
        for (int k = 0; k < (int)(sizeof sizes / sizeof *sizes); k++) {
            int n = sizes[k];
            float *x = malloc(n * sizeof(float)), *ref = malloc(n * sizeof(float));
            srand(1234 + 7 * rank + k);
            for (int i = 0; i < n; i++) x[i] = (float)rand() / RAND_MAX - 0.5f;
            MPI_Allreduce(x, ref, n, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
            fns[a](x, n, MPI_COMM_WORLD);
            /* Different algorithms add in different orders, so compare with a
             * tolerance rather than bit-for-bit (order-invariant summation). */
            double err = 0.0;
            for (int i = 0; i < n; i++) err = fmax(err, fabs(x[i] - ref[i]));
            double gerr;
            MPI_Allreduce(&err, &gerr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            worst = fmax(worst, gerr);
            free(x); free(ref);
        }
        int ok = worst < 1e-4 * P;
        failures += !ok;
        if (rank == 0) printf("%-20s %s (P=%d, max abs error %.2e)\n", names[a], ok ? "PASS" : "FAIL", P, worst);
    }
    MPI_Finalize();
    return failures ? 1 : 0;
}
