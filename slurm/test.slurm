#!/bin/bash
#SBATCH --job-name=ringreduce-test
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:10:00
#SBATCH --output=results/test_%j.out
# Adjust --partition / --account for your CARC allocation.

module purge
module load gcc openmpi   # check exact versions with: module avail openmpi

make all
srun ./build/test_allreduce
srun ./build/bench_allreduce > results/bench_P${SLURM_NTASKS}_${SLURM_JOB_ID}.csv
