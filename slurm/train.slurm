#!/bin/bash
# Data-parallel training with my all-reduce: weak scaling for P = 1..32.
# One-time setup on CARC (after the module load below):
#     pip install --user numpy mpi4py
#SBATCH --job-name=rr-train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/train_%j.out
##SBATCH --account=<your_project_account>

module purge
module load gcc openmpi python   # check names with: module avail python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
make lib

srun --ntasks=1 python train/train.py --algo ring --steps 50 --out results/train_scaling.csv
for P in 2 4 8 16 32; do
    for algo in naive recursive_doubling ring MPI_Allreduce; do
        srun --ntasks=$P --distribution=cyclic python train/train.py --algo $algo --steps 50 \
             --out results/train_scaling.csv
    done
done
echo "done"
