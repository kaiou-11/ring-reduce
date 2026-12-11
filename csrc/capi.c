/* C entry point for Python (ctypes). The communicator is passed as a Fortran
 * handle (an int), which is portable across MPI libraries: in Python,
 * comm.py2f() gives it, and MPI_Comm_f2c turns it back into an MPI_Comm. */
#include "allreduce.h"

enum { RR_NAIVE = 0, RR_RECURSIVE_DOUBLING = 1, RR_RING = 2, RR_MPI = 3 };

int rr_allreduce(int algo, float *buf, int n, int fcomm)
{
    MPI_Comm comm = MPI_Comm_f2c((MPI_Fint)fcomm);
    switch (algo) {
    case RR_NAIVE: allreduce_naive(buf, n, comm); return 0;
    case RR_RECURSIVE_DOUBLING: allreduce_recursive_doubling(buf, n, comm); return 0;
    case RR_RING: allreduce_ring(buf, n, comm); return 0;
    case RR_MPI: return MPI_Allreduce(MPI_IN_PLACE, buf, n, MPI_FLOAT, MPI_SUM, comm);
    default: return -1;
    }
}
