/*
 * RingReduce: all-reduce algorithms built only from MPI point-to-point calls.
 *
 * Every function takes a buffer of n floats on each rank and, on return,
 * leaves the elementwise SUM over all ranks in that buffer on every rank
 * (the same contract as MPI_Allreduce with MPI_SUM).
 */
#ifndef RINGREDUCE_ALLREDUCE_H
#define RINGREDUCE_ALLREDUCE_H

#include <mpi.h>

/* Gather everything to rank 0, sum there, send the result back.
 * Rank 0's link carries 2(P-1)*n data: the bottleneck we want to show. */
void allreduce_naive(float *buf, int n, MPI_Comm comm);

/* Hypercube / recursive doubling (the CSCI596 global sum, on a vector).
 * log2(P) steps, each exchanging the FULL vector. Requires P = power of 2. */
void allreduce_recursive_doubling(float *buf, int n, MPI_Comm comm);

/* Ring = reduce-scatter + all-gather, 2(P-1) steps of n/P elements each.
 * Each rank sends ~2n data in total, independent of P (bandwidth-optimal). */
void allreduce_ring(float *buf, int n, MPI_Comm comm);

/* TODO (week 2): binomial tree reduce + broadcast. */

#endif
