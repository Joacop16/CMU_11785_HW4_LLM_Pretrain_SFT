#!/bin/bash -l
#SBATCH --job-name=HW4P2_sweep
#SBATCH --clusters=gpu
#SBATCH --partition=jmendoza-arenas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --mail-user=jop204@pitt.edu
#SBATCH --mail-type=FAIL,END
#SBATCH --output=/ix1/jmendoza-arenas/jop204/CMU_Intro_Deep_Learning_HWs/HW4/logs/%x-%j.out

# Usage (from the project folder, on the login node):
#   export WANDB_API_KEY=...        # or run `wandb login` once; sbatch passes your env along
#   sbatch --job-name=sweep_lora_1 CRC_Sweep_P2.sh <entity>/HW4P2/<lora_sweep_id> 5
#   sbatch --job-name=sweep_full_1 CRC_Sweep_P2.sh <entity>/HW4P2/<full_sweep_id> 5
# Second argument: max runs this agent will execute before exiting (default 5)

# Sweep path printed by `wandb sweep`, e.g. jpenuela-organization/HW4P2/abc123
SWEEP=${1:?Usage: sbatch CRC_Sweep_P2.sh <entity/project/sweep_id> [max_runs]}
COUNT=${2:-5}

# Project folder that contains P2_sweep.py
PROJ=/ix1/jmendoza-arenas/jop204/CMU_Intro_Deep_Learning_HWs/HW4
# Virtual environment for HW4
ENV=/ix1/jmendoza-arenas/jop204/envs/hw4

# Start from a clean module state, then load Python
module purge
module load python/3.12.8
# Activate the HW4 virtual environment
source $ENV/bin/activate

# Ignore ~/.local packages so only the venv is used
export PYTHONNOUSERSITE=1
# Flush log lines immediately
export PYTHONUNBUFFERED=1
# Script must run as a single process
unset WORLD_SIZE

cd $PROJ

# Log start time, node, GPU and sweep for debugging
echo "Start: $(date) on $(hostname)"
echo "Sweep: $SWEEP | Max runs: $COUNT"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Agent pulls hyperparameters from W&B and launches P2_sweep.py for each run
wandb agent --count "$COUNT" "$SWEEP"

echo "End: $(date)"
