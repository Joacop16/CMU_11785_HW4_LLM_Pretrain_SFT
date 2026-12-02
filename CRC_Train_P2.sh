#!/bin/bash -l
#SBATCH --job-name=HW4P2_train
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
#   mkdir -p logs
#   sbatch --job-name=HW4P2_full CRC_Train_P2.sh full
#   sbatch --job-name=HW4P2_lora CRC_Train_P2.sh lora
# Optional second argument: config file (default config_P2.yaml)

# Mode to train: full, lora, or full,lora
MODE=${1:?Usage: sbatch CRC_Train_P2.sh <full|lora|full,lora> [config.yaml]}
CONFIG=${2:-config_P2.yaml}

# Project folder that contains P2_train.py
PROJ=/ix1/jmendoza-arenas/jop204/CMU_Intro_Deep_Learning_HWs/HW4
# Virtual environment for HW4 (change the name if yours differs)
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

# Log start time, node, GPU, mode and config for debugging
echo "Start: $(date) on $(hostname)"
echo "Mode: $MODE | Config: $CONFIG"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Train the selected mode(s)
python -u P2_train.py "$CONFIG" "$MODE"

echo "End: $(date)"