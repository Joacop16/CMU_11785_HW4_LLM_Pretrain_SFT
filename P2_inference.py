import copy
import gc
import json
import os
import random
import subprocess
import sys
from pathlib import Path

# Use the installed CA certificate bundle for HTTPS requests in Slurm jobs.
if os.environ.get("SLURM_JOB_ID"):
    import certifi
    import urllib.request
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    urllib.request.install_opener(urllib.request.build_opener())

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from hw4lib.data import GPT2Tokenizer
from hw4lib.data.sft_dataset import SFTDataset
from hw4lib.data.window_sampler import EpochWindowSampler
from hw4lib.model import DecoderOnlyTransformer
from hw4lib.model.lora import inject_lora, save_adapter, load_adapter
from hw4lib.trainers.sft_trainer import SFTTrainer
from hw4lib.utils import create_scheduler
from hw4lib.utils.sft_experiment import load_base_weights, export_submission, evaluate_and_export
from hw4lib.utils.webnlg import (
    prepare_webnlg, load_webnlg_records, score_webnlg, write_predictions,
)

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

PROJECT_ROOT = os.getcwd()

# Config

# Pick config file and modes from the command line
CONFIG_FILE = sys.argv[1] if len(sys.argv) > 1 else "config_P2.yaml"
MODES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["full", "lora"]
config = yaml.safe_load(Path(CONFIG_FILE).read_text())
device = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(config["seed"])
for key in ("raw_dir", "prepared_dir"):
    config["data"][key] = os.path.expandvars(os.path.expanduser(config["data"][key]))
config["base_checkpoint"] = os.path.expandvars(os.path.expanduser(config["base_checkpoint"]))
config["output_dir"] = os.path.expandvars(os.path.expanduser(config["output_dir"]))
if os.environ.get("SLURM_JOB_ID") and config["output_dir"] == "expts":
    import getpass
    config["output_dir"] = f"/u/{getpass.getuser()}/hw4p2_runs"
print("Checkpoint:", config["base_checkpoint"])
print("Outputs:", config["output_dir"])
if config["training"]["use_wandb"]:
    import wandb
    # Uses WANDB_API_KEY or an interactive hidden prompt. Do not paste a key here.
    # wandb.login()

    WANDB_API_KEY = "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" #This is easier for running the scripts. It is not the best practice, but it is a homework.
    wandb.login(key=WANDB_API_KEY)

# Kaggle access

import os
import pprint
os.environ['KAGGLE_USERNAME'] = "joaquinpenuelaparra" # TODO: Verify in Settings
os.environ['KAGGLE_API_TOKEN'] = "KGAT_84bebbb8b8d75069e0f81e79ac508981" # TODO: Add your API token, KGAT_ followed by 32 letters and digits

# The new API token starts with KGAT_. The 32-character key in an older kaggle.json does not work here.
os.environ['KAGGLE_API_TOKEN'] = os.environ['KAGGLE_API_TOKEN'].strip()
assert os.environ['KAGGLE_API_TOKEN'].startswith("KGAT_"), "Use the API token that starts with KGAT_ (Kaggle Profile → Settings → Generate New Token)"

# Verify
import kaggle
api = kaggle.api  # Already authenticated on import
api.competitions_list_cli()

### Compare Saved Evaluation Results (Base, Full SFT, and LoRA metrics)
from pathlib import Path
import pandas as pd

# Inference

# Clear the previous inference and packaging state.
predictor = None
MODEL = None
results_df = None
KAGGLE_SUBMISSION_MESSAGE = None
code_archive = None

from pathlib import Path
import os
import csv
import json
import yaml
from hw4lib.data import GPT2Tokenizer
from hw4lib.trainers.sft_trainer import SFTTrainer
from hw4lib.utils.sft_experiment import load_selected_model

PROJECT_ROOT = Path.cwd().resolve()
CONFIG_PATH = PROJECT_ROOT / "config_P2.yaml"

# Use the saved configuration in a new session.
# Keep the current configuration when continuing in the same session.
if "config" not in globals():
    config = yaml.safe_load(CONFIG_PATH.read_text())

# Override which model is used for inference: python P2_interference.py <yaml> full|lora
if len(sys.argv) > 2:
    config["submission"]["model"] = sys.argv[2]

def resolve_project_path(value):
    path = Path(
        os.path.expandvars(os.path.expanduser(str(value)))
    )
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()

config["base_checkpoint"] = str(
    resolve_project_path(config["base_checkpoint"])
)
config["output_dir"] = str(
    resolve_project_path(config["output_dir"])
)

if not config["submission"].get("test_file"):
    raise ValueError(
        "Set submission.test_file to the competition test CSV."
    )

test_path = resolve_project_path(
    config["submission"]["test_file"]
)
full_dir = (
    Path(config["output_dir"]) / config["runs"]["full"]["name"]
)
lora_dir = (
    Path(config["output_dir"]) / config["runs"]["lora"]["name"]
)

device = "cuda" if torch.cuda.is_available() else "cpu"

inference_model = load_selected_model(
    config, full_dir, lora_dir
).to(device)

# Inference only: do not initialize a new training run.
predictor = object.__new__(SFTTrainer)
predictor.model = inference_model
predictor.tokenizer = GPT2Tokenizer()
predictor.config = config
predictor.device = device

with test_path.open(encoding="utf-8", newline="") as file:
    test_records = list(csv.DictReader(file))

for row in test_records:
    row["triples"] = json.loads(row["triples"])

print("Selected model:", config["submission"]["model"])
print("Test inputs:", len(test_records))

# W&B Run tracking for kaggle submission

# Optional W&B provenance override for this Kaggle submission.
# Normally, leave this as None.
KAGGLE_WANDB_RUN_OVERRIDE = None

# DO NOT CHANGE ================================

# Clear results from any previous inference attempt.
KAGGLE_SUBMISSION_MESSAGE = None
results_df = None

# Check provenance before running inference.
submission_message = predictor.build_kaggle_submission_message(
    homework_tag="HW4P2",
    manual_wandb_run=KAGGLE_WANDB_RUN_OVERRIDE,
)

# ===============================================

predictions = predictor.generate(test_records)

results_df = pd.DataFrame(
    {
        "id": [row["id"] for row in test_records],
        "prediction": predictions,
    }
)

KAGGLE_SUBMISSION_MESSAGE = submission_message

print("Kaggle submission tracking:")
print(KAGGLE_SUBMISSION_MESSAGE)

# Submit to Kaggle

# DO NOT CHANGE
if (
    globals().get("results_df") is None
    or not globals().get("KAGGLE_SUBMISSION_MESSAGE")
):
    raise RuntimeError("Run the inference cell successfully before submitting.")

results_df.to_csv("results.csv", index=False)

api.competition_submit(
    file_name="results.csv",
    message=KAGGLE_SUBMISSION_MESSAGE,
    competition="hw-4-p-2-student-competition-fall26",
)