#!/bin/bash
# CPU experiments: correctness, cost-model constants, and the full benchmark sweep.
# 4 nodes x 8 ranks = up to 32 processes. Ranks are placed round-robin across
# nodes (--distribution=cyclic), so neighbouring ranks talk over the network.
#SBATCH --job-name=rr-cpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/cpu_sweep_%j.out
##SBATCH --account=<your_project_account>   # uncomment if CARC requires it
##SBATCH --partition=main

module purge
module load gcc openmpi   # check versions with: module avail openmpi
cd "$SLURM_SUBMIT_DIR"
make all

echo "== correctness =="
srun --ntasks=8  ./build/test_allreduce
srun --ntasks=12 ./build/test_allreduce

echo "== cost-model constants (2 ranks on 2 different nodes) =="
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 ./build/pingpong results/pingpong.csv results/gamma.csv

echo "== benchmark sweep =="
for P in 2 4 8 16 32; do
    echo "P = $P"
    srun --ntasks=$P --distribution=cyclic ./build/bench_allreduce > results/cpu_P$P.csv
done
echo "done"
