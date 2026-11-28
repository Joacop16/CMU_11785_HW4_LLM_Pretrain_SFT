#!/bin/bash
# ---- EDIT THESE ----
BASE=/ix1/jmendoza-arenas/jop204                 # project root on CRC storage
HW4_DIR=$BASE/HW4                                # folder with requirements files (check with: ls $HW4_DIR)
ENV_NAME=hw4                                     # venv name
CUDA_TAG=cu126                                   # CUDA wheel tag
# --------------------

mkdir -p $BASE/envs $BASE/pip_cache $BASE/tmp    # env, cache, and temp dirs

module purge                                     # start from a clean module state
module load python/3.12.8                        # Python >= 3.10 is required by numpy>=2.2.6

export PYTHONNOUSERSITE=1                        # ignore ~/.local packages
export PIP_CACHE_DIR=$BASE/pip_cache             # keep pip cache off $HOME
export TMPDIR=$BASE/tmp                          # keep temp files off $HOME

python --version                                 # should print 3.12.x
python -m venv $BASE/envs/$ENV_NAME              # create the virtual environment
source $BASE/envs/$ENV_NAME/bin/activate         # activate it

# Stop if the wrong Python is active
case "$(which python)" in
  $BASE/envs/$ENV_NAME/*) echo "Env OK: $(which python)" ;;
  *) echo "ERROR: wrong python: $(which python)"; exit 1 ;;
esac

python -m pip install --upgrade pip              # update pip inside the env

# Install CUDA torch first so requirements.txt (torch>=2.7.0) sees it as satisfied
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/$CUDA_TAG

cd $HW4_DIR || { echo "ERROR: $HW4_DIR not found"; exit 1; }   # stop if the folder is missing
pip install -r requirements-hw4p2.txt            # HW4 deps (-> requirements.txt -> requirements-colab.txt)

python -m ipykernel install --user --name $ENV_NAME --display-name "Python ($ENV_NAME)"  # Jupyter kernel

pip list 2>/dev/null | grep -Ei "^(torch|torchvision|numpy|wandb|sacrebleu|rouge-score|tokenizers) "  # verify key packages
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"     # verify torch/CUDA build