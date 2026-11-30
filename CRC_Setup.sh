#!/bin/bash
# ---- EDIT THESE ----
BASE=/ix1/jmendoza-arenas/jop204                          # root for env and caches
HW4_DIR=$BASE/CMU_Intro_Deep_Learning_HWs/HW4             # folder with requirements files
ENV_NAME=hw4                                              # venv name
CUDA_TAG=cu126                                            # CUDA wheel tag
PY_MODULE=python/3.12.8                                   # confirmed in module spider output
# --------------------

[ -f $HW4_DIR/requirements-hw4p2.txt ] || { echo "ERROR: requirements not found in $HW4_DIR"; exit 1; }  # fail early on a bad path

mkdir -p $BASE/envs $BASE/pip_cache $BASE/tmp             # env, cache, and temp dirs

module purge                                              # clean module state
module load $PY_MODULE || { echo "ERROR: $PY_MODULE failed to load"; exit 1; }  # stop if load fails

export PYTHONNOUSERSITE=1                                 # ignore ~/.local packages
export PIP_CACHE_DIR=$BASE/pip_cache                      # keep pip cache off $HOME
export TMPDIR=$BASE/tmp                                   # keep temp files off $HOME

python --version                                          # print module Python version
python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" || { echo "ERROR: Python too old"; exit 1; }  # numpy>=2.2.6 needs 3.10+

rm -rf $BASE/envs/$ENV_NAME                               # delete any old env to avoid reusing 3.9
python -m venv $BASE/envs/$ENV_NAME                       # create the venv
source $BASE/envs/$ENV_NAME/bin/activate                  # activate it

case "$(which python)" in
  $BASE/envs/$ENV_NAME/*) echo "Env OK: $(which python)" ;;
  *) echo "ERROR: wrong python: $(which python)"; exit 1 ;;
esac
python --version                                          # confirm venv Python is 3.12.8

python -m pip install --upgrade pip                       # update pip

# Install CUDA torch first so requirements.txt (torch>=2.7.0) sees it as satisfied
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/$CUDA_TAG

cd $HW4_DIR || { echo "ERROR: $HW4_DIR not found"; exit 1; }   # go to the requirements folder
pip install -r requirements-hw4p2.txt                     # HW4 deps

python -m ipykernel install --user --name $ENV_NAME --display-name "Python ($ENV_NAME)"  # Jupyter kernel

pip list 2>/dev/null | grep -Ei "^(torch|torchvision|numpy|wandb|sacrebleu|rouge-score|tokenizers) "  # verify packages
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"     # verify torch/CUDA