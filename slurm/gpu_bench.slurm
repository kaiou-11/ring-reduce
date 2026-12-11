#!/bin/bash
# GPU experiments: my CUDA ring / recursive doubling vs NCCL, one MPI rank per GPU.
# Asks for 1 node with 4 GPUs; change --gres and NGPU if fewer are available
# (e.g. --gres=gpu:2 and NGPU=2). Use a node type with several GPUs, e.g. a100 / v100.
#SBATCH --job-name=rr-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=results/gpu_bench_%j.out
##SBATCH --account=<your_project_account>

NGPU=4
module purge
module load gcc openmpi cuda nccl   # check names with: module avail cuda nccl
cd "$SLURM_SUBMIT_DIR"
make gpu            # if NCCL is not a module: make gpu NCCL_HOME=/path/to/nccl

for P in 2 $NGPU; do
    srun --ntasks=$P ./build/bench_gpu > results/gpu_P$P.csv
done
echo "done"
