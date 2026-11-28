#!/bin/bash
# ---- EDIT THESE FOR YOUR SERVER ----
BASE=$HOME/hw4_env_root                          # where the env and caches live (use a big disk, not a small $HOME)
HW4_DIR=$HOME/HW4                                # folder containing the requirements files
ENV_NAME=hw4                                     # name of the venv
CUDA_TAG=cu126                                   # match server driver: cu118, cu121, cu124, cu126...
PYBIN=python3                                    # python executable (e.g. python3.12 if available)
# ------------------------------------

mkdir -p $BASE/envs $BASE/pip_cache $BASE/tmp    # env, cache, and temp dirs

# module purge && module load python/3.12        # uncomment if your server uses modules

export PYTHONNOUSERSITE=1                        # ignore ~/.local packages
export PIP_CACHE_DIR=$BASE/pip_cache             # keep pip cache off $HOME
export TMPDIR=$BASE/tmp                          # keep temp files off $HOME

$PYBIN --version                                 # confirm Python version (needs >= 3.10 for numpy>=2.2.6)
$PYBIN -m venv $BASE/envs/$ENV_NAME              # create the virtual environment
source $BASE/envs/$ENV_NAME/bin/activate         # activate it

# Stop if the wrong Python is active
case "$(which python)" in
  $BASE/envs/$ENV_NAME/*) echo "Env OK: $(which python)" ;;
  *) echo "ERROR: wrong python: $(which python)"; exit 1 ;;
esac

python -m pip install --upgrade pip              # update pip inside the env

# Install CUDA torch first so requirements.txt (torch>=2.7.0) sees it as already satisfied
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/$CUDA_TAG

cd $HW4_DIR                                      # folder containing requirements files
pip install -r requirements-hw4p2.txt            # HW4 deps (-> requirements.txt -> requirements-colab.txt)

python -m ipykernel install --user --name $ENV_NAME --display-name "Python ($ENV_NAME)"  # Jupyter kernel for notebooks

pip list 2>/dev/null | grep -Ei "^(torch|torchvision|numpy|wandb|sacrebleu|rouge-score|tokenizers) "  # verify key packages
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"     # verify torch/CUDA build