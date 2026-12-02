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


# Data

data_dir = Path(config["data"]["prepared_dir"])
if not data_dir.exists():
    info = prepare_webnlg(Path(config["data"]["raw_dir"]), data_dir, download=config["data"]["download"])
else:
    info = json.loads((data_dir / "data_info.json").read_text())
train_records = load_webnlg_records(data_dir / "train.jsonl")
dev_records = load_webnlg_records(data_dir / "dev.jsonl")
all_dev_count = len(dev_records)
limit = config["data"]["dev_limit"]
if limit is not None:
    indices = sorted(random.Random(config["seed"]).sample(range(all_dev_count), min(limit, all_dev_count)))
    dev_records = [dev_records[i] for i in indices]
print(info)
print(f"Evaluating {len(dev_records)} / {all_dev_count} dev inputs")
print(json.dumps(train_records[0], indent=2, ensure_ascii=False))

tokenizer = GPT2Tokenizer()
# Over-context examples raise an error; facts and reference text are not truncated.
train_data = SFTDataset(train_records, tokenizer, config["model"]["max_len"], expand_references=True)
dev_data = SFTDataset(dev_records, tokenizer, config["model"]["max_len"], expand_references=False)
sampler = EpochWindowSampler(train_data, max_windows=config["training"]["max_examples_per_epoch"], seed=config["seed"])
train_loader = DataLoader(train_data, batch_size=config["training"]["batch_size"], sampler=sampler,
                          collate_fn=train_data.collate_fn, num_workers=config["training"]["num_workers"])
dev_loader = DataLoader(dev_data, batch_size=config["training"]["batch_size"], shuffle=False,
                        collate_fn=dev_data.collate_fn, num_workers=config["training"]["num_workers"])
print("Training pairs:", len(train_data), "| pairs per epoch:", len(sampler))
print("Dev loss: first reference per input. Generation: all references used for scoring.")
batch = next(iter(dev_loader))
print("Inputs:", tuple(batch["input_ids"].shape), "| supervised targets:", int((batch["labels"] != -100).sum()))

import zipfile

competition = "hw-4-p-2-student-competition-fall26"
download_dir = Path("data")
download_dir.mkdir(parents=True, exist_ok=True)

if not (download_dir / "test.csv").exists():
    api.competition_download_files(competition, path=str(download_dir), quiet=True)
    with zipfile.ZipFile(download_dir / f"{competition}.zip") as archive:
        archive.extract("test.csv", download_dir)

# Experiment setup

from hw4lib.utils.sft_experiment import save_wandb_run

def apply_overrides(base, mode):
    # Deep-merge config["overrides"][mode] over the shared config
    def merge(a, b):
        out = copy.deepcopy(a)
        for k, v in b.items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out
    return merge(base, base.get("overrides", {}).get(mode, {}))

def make_trainer(mode):
    cfg = apply_overrides(config, mode)            # <- new line
    set_seed(config["seed"])
    model = DecoderOnlyTransformer(**config["model"])
    load_base_weights(model, config["base_checkpoint"])
    if mode == "lora":
        print("LoRA projections:", inject_lora(model, **config["lora"]))
    run_config = copy.deepcopy(cfg)                # <- cfg, so epochs etc. reach SFTTrainer
    run_config["training"]["resume"] = config["runs"][mode]["resume"]
    run_config["experiment"] = mode
    run_name = config["runs"][mode]["name"]
    
    run_config["training"]["use_wandb"] = True
    if run_config["training"]["resume"]:
        run_dir = (
            Path(run_config["output_dir"]).expanduser().resolve()
            / run_name
        )
        run_file = run_dir / "wandb_run.json"

        if not run_file.is_file():
            raise FileNotFoundError(
                f"Cannot resume W&B: {run_file} is missing."
            )

        saved = json.loads(run_file.read_text())
        entity, project, run_id = saved["path"].split("/")

        run_config["training"]["wandb_entity"] = entity
        run_config["training"]["wandb_project"] = project
        run_config["training"]["wandb_run_id"] = run_id
    else:
        run_config["training"]["wandb_run_id"] = None
        
    trainer = SFTTrainer(model, tokenizer, run_config, run_name, str(Path(CONFIG_FILE).resolve()), device=device)
    parameters = [p for p in trainer.model.parameters() if p.requires_grad]
    trainer.optimizer = torch.optim.AdamW(parameters, **cfg["optimizer"])
    if cfg["scheduler"]["name"] == "cosine":
        trainer.scheduler = create_scheduler(trainer.optimizer, cfg["scheduler"], train_loader,
            gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"])
    elif cfg["scheduler"]["name"] != "constant":
        raise ValueError("Choose constant or cosine for this notebook")

    print(mode, "lr:", cfg["optimizer"]["lr"], "| epochs:", cfg["training"]["epochs"], "| sched:", cfg["scheduler"]["name"])
    
    if run_config["training"]["resume"]:
        trainer.load_checkpoint("last.pth")
    counts = {"total": sum(p.numel() for p in trainer.model.parameters()),
              "trainable": sum(p.numel() for p in parameters)}
    print(mode, counts)
    counts_file = trainer.expt_root / "parameter_counts.json"
    if not counts_file.exists():
        counts_file.write_text(json.dumps(counts, indent=2))
    if trainer.use_wandb:
        save_wandb_run(trainer)
    return trainer

def record_evaluation(trainer, prefix=""): # DO NOT MODIFY: score predictions with the same corpus metric in every run.
    metrics, predictions = evaluate_and_export(trainer, dev_loader, dev_records,
        available_inputs=all_dev_count, seed=config["seed"], prefix=prefix)
    print(json.dumps({k: v for k, v in metrics.items() if k != "evaluation"}, indent=2))
    return metrics, predictions

# Base evaluation and full fine-tuning

if "full" in MODES:

    full_trainer = make_trainer("full")
    full_dir = full_trainer.expt_root
    if not config["runs"]["full"]["resume"]:
        base_metrics, base_predictions = record_evaluation(full_trainer, prefix="base_")
    else:
        base_metrics = json.loads((full_dir / "base_metrics.json").read_text())
    full_trainer.train(train_loader, dev_loader, dev_records)

    load_base_weights(full_trainer.model, full_trainer.best_model_path)
    full_metrics, full_predictions = record_evaluation(full_trainer)
    full_trainer.cleanup()
    del full_trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# LoRa fine-tuning

if "lora" in MODES:

    lora_trainer = make_trainer("lora")
    lora_dir = lora_trainer.expt_root
    lora_trainer.train(train_loader, dev_loader, dev_records)

    load_base_weights(lora_trainer.model, lora_trainer.best_model_path)
    lora_metrics, lora_predictions = record_evaluation(lora_trainer)
    save_adapter(lora_trainer.model, lora_dir / "adapter.pth",
                {"base_checkpoint": config["base_checkpoint"], "model": config["model"]},
                reuse=config["runs"]["lora"]["resume"])
    lora_trainer.cleanup()
    del lora_trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Results

### Compare Saved Evaluation Results (Base, Full SFT, and LoRA metrics)
from pathlib import Path
import pandas as pd

output_root = Path(config["output_dir"]).expanduser().resolve()
full_dir = output_root / config["runs"]["full"]["name"]
lora_dir = output_root / config["runs"]["lora"]["name"]

metric_files = [
    ("P1 base", full_dir / "base_metrics.json"),
    ("Full SFT", full_dir / "metrics.json"),
    ("LoRA", lora_dir / "metrics.json"),
]
metric_keys = (
    "kaggle_score",
    "bleu",
    "rouge_l",
    "response_ce",
    "response_ppl",
)

rows = []
for name, path in metric_files:
    if not path.is_file():
        print(f"Note: {name} results are not available yet.")
        continue
    import json
    metrics = json.loads(path.read_text())
    rows.append({
        "model": name,
        **{key: metrics.get(key) for key in metric_keys},
    })
if rows:
    print(pd.DataFrame(rows).to_string())
else:
    print("No saved evaluation results found. Run an evaluation first.")

# Inspect Saved Dev Predictions
import csv
from pathlib import Path

root = Path(config["output_dir"]).expanduser()
saved = {}
for name, mode in [("Full SFT", "full"), ("LoRA", "lora")]:
    path = root / config["runs"][mode]["name"] / "dev_predictions.csv"
    with path.open(encoding="utf-8", newline="") if path.is_file() else __import__("contextlib").nullcontext(None) as f:
        saved[name] = {r["id"]: r["prediction"] for r in csv.DictReader(f)} if f else {}

for row in dev_records[:3]:
    print("Triples:", row["triples"])
    print("References:", row["references"])
    for name, predictions in saved.items():
        print(f"{name}:", predictions.get(row["id"], "No saved prediction for this example."))
    print()