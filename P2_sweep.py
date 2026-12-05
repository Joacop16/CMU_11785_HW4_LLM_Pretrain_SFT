# P2_sweep.py: one script for W&B sweeps of full fine-tuning OR LoRA (select with --mode)
import argparse
import copy
import gc
import json
import os
import random
import time
from pathlib import Path

# Use the installed CA certificate bundle for HTTPS requests in Slurm jobs.
if os.environ.get("SLURM_JOB_ID"):
    import certifi
    import urllib.request
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    urllib.request.install_opener(urllib.request.build_opener())

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from hw4lib.data import GPT2Tokenizer
from hw4lib.data.sft_dataset import SFTDataset
from hw4lib.data.window_sampler import EpochWindowSampler
from hw4lib.model import DecoderOnlyTransformer
from hw4lib.model.lora import inject_lora, save_adapter
from hw4lib.trainers.sft_trainer import SFTTrainer
from hw4lib.utils import create_scheduler
from hw4lib.utils.sft_experiment import load_base_weights, evaluate_and_export, save_wandb_run
from hw4lib.utils.webnlg import prepare_webnlg, load_webnlg_records

# ---------------------------------------------------------------- CLI args
# Sweep values arrive as --flag=value; None means "keep the YAML default".
parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config_P2.yaml")
parser.add_argument("--mode", required=True, choices=["full", "lora"])
parser.add_argument("--lr", type=float)
parser.add_argument("--epochs", type=int)
parser.add_argument("--weight_decay", type=float)
parser.add_argument("--dropout", type=float)
parser.add_argument("--rank", type=int)             # LoRA rank r
parser.add_argument("--alpha_ratio", type=float)    # LoRA alpha = alpha_ratio * rank
parser.add_argument("--lora_dropout", type=float)
parser.add_argument("--targets", type=str)          # "qv", "qkvo", or comma-separated module names
parser.add_argument("--grad_accum", type=int)       # effective batch = batch_size * grad_accum
parser.add_argument("--dev_limit", type=int)        # dev subset size for fast sweep evals
args = parser.parse_args()
MODE = args.mode
CONFIG_FILE = args.config

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# ---------------------------------------------------------------- Config
config = yaml.safe_load(Path(CONFIG_FILE).read_text())
device = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(config["seed"])
expand = lambda p: os.path.expandvars(os.path.expanduser(p))   # resolve ~ and $VARS in paths
for key in ("raw_dir", "prepared_dir"):
    config["data"][key] = expand(config["data"][key])
config["base_checkpoint"] = expand(config["base_checkpoint"])
config["output_dir"] = expand(config["output_dir"])

# Apply sweep values to the per-mode overrides that apply_overrides() merges later
ov = config.setdefault("overrides", {}).setdefault(MODE, {})
for section in ("optimizer", "training", "scheduler"):
    ov.setdefault(section, {})
ov["scheduler"].setdefault("cosine", {})

if args.lr is not None:
    ov["optimizer"]["lr"] = args.lr
if args.weight_decay is not None:
    ov["optimizer"]["weight_decay"] = args.weight_decay
if args.epochs is not None:
    ov["training"]["epochs"] = args.epochs
    ov["scheduler"]["cosine"]["T_max"] = args.epochs        # keep cosine period = number of epochs
if args.grad_accum is not None:
    ov["training"]["gradient_accumulation_steps"] = args.grad_accum
if args.dropout is not None:
    config["model"]["dropout"] = args.dropout               # make_trainer builds the model from config["model"]
if args.dev_limit is not None:
    config["data"]["dev_limit"] = args.dev_limit

# LoRA hyperparameters
TARGET_PRESETS = {"qv": ["q_proj", "v_proj"], "qkvo": ["q_proj", "k_proj", "v_proj", "o_proj"]}
if args.rank is not None:
    config["lora"]["rank"] = args.rank
if args.alpha_ratio is not None:
    config["lora"]["alpha"] = args.alpha_ratio * config["lora"]["rank"]   # scaling = alpha / rank
if args.lora_dropout is not None:
    config["lora"]["dropout"] = args.lora_dropout
if args.targets is not None:
    config["lora"]["targets"] = TARGET_PRESETS.get(args.targets, args.targets.split(","))

# Unique output dir per sweep run so checkpoints never overwrite each other
run_tag = os.environ.get("WANDB_RUN_ID", time.strftime("%m%d-%H%M%S"))
config["runs"][MODE]["name"] = f"{config['runs'][MODE]['name']}-sweep-{run_tag}"
config["runs"][MODE]["resume"] = False                      # sweep runs always start fresh

print("Mode:", MODE, "| run:", config["runs"][MODE]["name"])
print("Checkpoint:", config["base_checkpoint"])
print("Outputs:", config["output_dir"])
# W&B key is read from the WANDB_API_KEY environment variable (never hardcode it)

# ---------------------------------------------------------------- Data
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
    # Fixed-seed dev subset so every sweep run is scored on the same inputs
    indices = sorted(random.Random(config["seed"]).sample(range(all_dev_count), min(limit, all_dev_count)))
    dev_records = [dev_records[i] for i in indices]
print(f"Evaluating {len(dev_records)} / {all_dev_count} dev inputs")

# Effective training settings for this mode (needed to build the loaders)
def apply_overrides(base, mode):
    # Deep-merge config["overrides"][mode] over the shared config
    def merge(a, b):
        out = copy.deepcopy(a)
        for k, v in b.items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out
    return merge(base, base.get("overrides", {}).get(mode, {}))

cfg_mode = apply_overrides(config, MODE)

tokenizer = GPT2Tokenizer()
train_data = SFTDataset(train_records, tokenizer, config["model"]["max_len"], expand_references=True)
dev_data = SFTDataset(dev_records, tokenizer, config["model"]["max_len"], expand_references=False)
sampler = EpochWindowSampler(train_data, max_windows=config["training"]["max_examples_per_epoch"], seed=config["seed"])
train_loader = DataLoader(train_data, batch_size=cfg_mode["training"]["batch_size"], sampler=sampler,
                          collate_fn=train_data.collate_fn, num_workers=cfg_mode["training"]["num_workers"])
dev_loader = DataLoader(dev_data, batch_size=cfg_mode["training"]["batch_size"], shuffle=False,
                        collate_fn=dev_data.collate_fn, num_workers=cfg_mode["training"]["num_workers"])
print("Training pairs:", len(train_data), "| pairs per epoch:", len(sampler))

# ---------------------------------------------------------------- Experiment setup
def make_trainer(mode):
    cfg = apply_overrides(config, mode)                      # shared config + sweep overrides
    set_seed(config["seed"])
    model = DecoderOnlyTransformer(**config["model"])
    load_base_weights(model, config["base_checkpoint"])      # start from the P1 checkpoint
    if mode == "lora":
        print("LoRA projections:", inject_lora(model, **config["lora"]))   # freeze base, add low-rank adapters
    run_config = copy.deepcopy(cfg)
    run_config["training"]["resume"] = False
    run_config["experiment"] = mode
    run_config["training"]["use_wandb"] = True               # required for the P2 submission
    run_config["training"]["wandb_run_id"] = None            # agent supplies the id via WANDB_RUN_ID
    run_name = config["runs"][mode]["name"]

    trainer = SFTTrainer(model, tokenizer, run_config, run_name, str(Path(CONFIG_FILE).resolve()), device=device)
    parameters = [p for p in trainer.model.parameters() if p.requires_grad]   # only trainable params (LoRA: adapters)
    trainer.optimizer = torch.optim.AdamW(parameters, **cfg["optimizer"])
    if cfg["scheduler"]["name"] == "cosine":
        # Cosine decay: lr_t = eta_min + (lr - eta_min) * (1 + cos(pi * t / T_max)) / 2
        trainer.scheduler = create_scheduler(trainer.optimizer, cfg["scheduler"], train_loader,
            gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"])
    elif cfg["scheduler"]["name"] != "constant":
        raise ValueError("Choose constant or cosine")

    print(mode, "lr:", cfg["optimizer"]["lr"], "| epochs:", cfg["training"]["epochs"],
          "| wd:", cfg["optimizer"].get("weight_decay"), "| dropout:", config["model"]["dropout"])
    counts = {"total": sum(p.numel() for p in trainer.model.parameters()),
              "trainable": sum(p.numel() for p in parameters)}
    print(mode, counts)
    counts_file = trainer.expt_root / "parameter_counts.json"
    if not counts_file.exists():
        counts_file.write_text(json.dumps(counts, indent=2))
    if trainer.use_wandb:
        save_wandb_run(trainer)                              # store W&B run path for later inference/submission
    return trainer

def record_evaluation(trainer, prefix=""):  # DO NOT MODIFY: same corpus metric as every other run
    metrics, predictions = evaluate_and_export(trainer, dev_loader, dev_records,
        available_inputs=all_dev_count, seed=config["seed"], prefix=prefix)
    print(json.dumps({k: v for k, v in metrics.items() if k != "evaluation"}, indent=2))
    return metrics, predictions

# ---------------------------------------------------------------- Train + final dev evaluation
trainer = make_trainer(MODE)
trainer.train(train_loader, dev_loader, dev_records)         # per-epoch dev metrics are logged by the trainer

load_base_weights(trainer.model, trainer.best_model_path)    # reload the best-metric checkpoint
metrics, predictions = record_evaluation(trainer)            # final dev score of the best checkpoint

# Log the final dev score to the sweep run summary (visible in the W&B sweep table)
import wandb
if wandb.run is not None:
    wandb.run.summary["final_kaggle_score"] = metrics.get("kaggle_score")
    wandb.run.summary["final_bleu"] = metrics.get("bleu")
    wandb.run.summary["final_rouge_l"] = metrics.get("rouge_l")

if MODE == "lora":
    # Save the adapter so inference can rebuild the LoRA model later
    save_adapter(trainer.model, trainer.expt_root / "adapter.pth",
                 {"base_checkpoint": config["base_checkpoint"], "model": config["model"]}, reuse=False)

trainer.cleanup()
del trainer
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
