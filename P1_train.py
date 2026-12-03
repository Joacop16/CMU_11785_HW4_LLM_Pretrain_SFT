from pathlib import Path
import gc
import json
import os
import random
import shutil
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "hw4lib").is_dir():
    PROJECT_ROOT = PROJECT_ROOT / "IDL-26Fall-HW4"
os.chdir(PROJECT_ROOT)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hw4lib.data import GPT2Tokenizer, LMDataset
from hw4lib.data.window_sampler import EpochWindowSampler
from hw4lib.model import DecoderOnlyTransformer
from hw4lib.trainers import LMTrainer
from hw4lib.utils import create_optimizer, create_scheduler

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Project root:", PROJECT_ROOT)
print("Using device:", device)

# Path (not str) so DATA_ROOT / partition works in the submission cell
DATA_ROOT = Path("/ix1/jmendoza-arenas/jop204/CMU_Intro_Deep_Learning_HWs/HW4/hw4p1-data")

# Config

CONFIG_PATH = PROJECT_ROOT / "config_P1.yaml"
with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)

# Overwrite the data root so the config points to the right dataset location
config["data"]["root"] = str(DATA_ROOT)
seed = int(config["training"]["seed"])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

CONFIG_PATH.write_text(
    yaml.safe_dump(config, sort_keys=False),
    encoding="utf-8",
)
# print(CONFIG_PATH.read_text(encoding="utf-8"))

#Weight & Bias

# W&B logging must be enabled in the config
if not config["training"].get("use_wandb", False):
    raise RuntimeError(
        "W&B logging is required. Set training.use_wandb to True."
    )

# Import wandb, with a clear error if it isn't installed
try:
    import wandb
except ImportError as exc:
    raise RuntimeError(
        "Install the requirements before enabling W&B."
    ) from exc

# W&B API key here (from https://wandb.ai/authorize)
WANDB_API_KEY = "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"

if wandb.run is not None:
    wandb.finish()
    
# Log in directly with the key, no .netrc or prompt needed
logged_in = wandb.login(key=WANDB_API_KEY)
if not logged_in:
    raise RuntimeError("W&B login failed. Check the API key.")

# Show which W&B project runs will be logged to
print("W&B project:", config["training"]["wandb_project"])

# Tokenizer and Datasets

tokenizer = GPT2Tokenizer()
data_config = config["data"]

train_dataset = LMDataset(
    data_config["root"],
    data_config["train_partition"],
    context_length=data_config["context_length"],
    stride=data_config["stride"],
)
val_dataset = LMDataset(
    data_config["root"],
    data_config["val_partition"],
    context_length=data_config["context_length"],
)
test_dataset = LMDataset(
    data_config["root"],
    data_config["test_partition"],
    context_length=data_config["context_length"],
)

print("Vocabulary size:", tokenizer.vocab_size)
print("Train examples:", len(train_dataset))
print("Validation examples:", len(val_dataset))
print("Test examples:", len(test_dataset))

# Dataloaders

loader_options = {
    "batch_size": data_config["batch_size"],
    "num_workers": data_config["num_workers"],
    "pin_memory": device == "cuda",
}
train_sampler = EpochWindowSampler(
    train_dataset,
    max_windows=data_config.get("max_train_windows_per_epoch"),
    seed=config["training"]["seed"],
)
train_loader = DataLoader(
    train_dataset,
    sampler=train_sampler,
    **loader_options,
)
val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)

print("Training windows:", len(train_loader.dataset))
inputs, targets = next(iter(train_loader))
print("Batch shape:", inputs.shape, targets.shape)

print(f"Training windows per epoch: {len(train_sampler):,} / {len(train_dataset):,}")
print(f"Training target tokens per epoch: {len(train_sampler) * data_config['context_length']:,}")
print("Batches (train / val / test):", len(train_loader), len(val_loader), len(test_loader))

# Model
model = DecoderOnlyTransformer(
    **config["model"],
    max_len=config["data"]["context_length"],
    num_classes=tokenizer.vocab_size,
).to(device)

parameter_count = sum(parameter.numel() for parameter in model.parameters())
print(model)
print("Unique parameters:", f"{parameter_count:,}")

# Trainer

os.environ.setdefault(
    "HW4P1_OUTPUT_ROOT",
    str(PROJECT_ROOT / "expts_P1"),
)

trainer = LMTrainer(
    model=model,
    tokenizer=tokenizer,
    config=config,
    run_name=config["Name"],
    config_file=str(CONFIG_PATH),
    device=device,
)
trainer.optimizer = create_optimizer(model, config["optimizer"])
trainer.scheduler = create_scheduler(
    trainer.optimizer,
    config["scheduler"],
    train_loader,
    config["training"]["gradient_accumulation_steps"],
)

# Training

trainer.train(
    train_dataloader=train_loader,
    val_dataloader=val_loader,
    epochs=config["training"]["epochs"],
)

# Evaluate

trainer.load_checkpoint(str(trainer.best_model_path))
test_metrics, test_generated_results = trainer.evaluate(test_loader)
print("Evaluation metrics:", test_metrics)

wandb.finish()

# I commented the following code because I needed to retrain using a different context length and a Piazza post said that there was no need to retrain in such case.

# # Save the plain values the submission cell needs, so it can run later without retraining
# def _to_json(value):
#     # Tensors / numpy values -> plain lists or numbers; anything else -> string
#     if hasattr(value, "tolist"):
#         return value.tolist()
#     return str(value)

# trainer_state = {
#     "device": str(device),
#     "parameter_count": parameter_count,
#     "test_metrics": test_metrics,
#     "test_generated_results": test_generated_results,
#     "training_history": trainer.training_history,
#     "current_epoch": trainer.current_epoch,
#     "global_optimizer_step": trainer.global_optimizer_step,
#     "best_model_path": str(trainer.best_model_path),
#     "expt_root": str(trainer.expt_root),
#     "wandb": {
#         key: getattr(trainer.wandb_run, key, None)
#         for key in ("entity", "project", "id", "name", "url")
#     },
# }
# STATE_PATH = PROJECT_ROOT / "trainer_state.json"
# STATE_PATH.write_text(json.dumps(trainer_state, indent=2, default=_to_json), encoding="utf-8")
# print("Saved trainer state to:", STATE_PATH)

# # Submission

# # ======================== DO NOT MODIFY THIS CELL ========================
# from datetime import datetime, timezone
# import json
# import platform
# import shutil
# import tarfile
# from pathlib import Path

# import matplotlib.pyplot as plt
# import torch

# # Validate required evidence before writing submission files.
# if not config["training"].get("use_wandb", False):
#     raise RuntimeError("W&B logging is required for this assignment.")

# wandb_run = getattr(trainer, "wandb_run", None)
# if wandb_run is None or not all(
#     isinstance(getattr(wandb_run, key, None), str)
#     and getattr(wandb_run, key).strip()
#     for key in ("entity", "project", "id")
# ):
#     raise RuntimeError(
#         "W&B run information is missing. "
#         "Generate submission evidence before calling trainer.cleanup()."
#     )

# screenshot_source = PROJECT_ROOT / "training_screenshot.png"
# if not screenshot_source.is_file():
#     raise FileNotFoundError(
#         "Save your W&B run screenshot as training_screenshot.png in the project folder, then rerun this cell."
#     )

# with screenshot_source.open("rb") as screenshot_file:
#     if screenshot_file.read(8) != b"\x89PNG\r\n\x1a\n":
#         raise ValueError(
#             "training_screenshot.png must be a PNG image."
#         )

# EVIDENCE_SCHEMA_VERSION = 1
# EVIDENCE_DIR = PROJECT_ROOT / "submission_evidence"
# EVIDENCE_DIR.mkdir(exist_ok=True)


# def _json_ready(value):
#     if isinstance(value, dict):
#         return {str(key): _json_ready(item) for key, item in value.items()}
#     if isinstance(value, (list, tuple)):
#         return [_json_ready(item) for item in value]
#     if isinstance(value, Path):
#         return str(value)
#     if isinstance(value, torch.Tensor):
#         return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
#     if isinstance(value, (str, int, float, bool)) or value is None:
#         return value
#     if hasattr(value, "item"):
#         return value.item()
#     return str(value)


# def _write_json(filename, payload):
#     path = EVIDENCE_DIR / filename
#     path.write_text(
#         json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n",
#         encoding="utf-8",
#     )
#     return path


# selected_checkpoint = Path(trainer.best_model_path)

# screenshot_source = PROJECT_ROOT / "training_screenshot.png"
# wandb_enabled = bool(config["training"].get("use_wandb", False))
# if screenshot_source.is_file():
#     shutil.copy2(screenshot_source, EVIDENCE_DIR / "training_screenshot.png")

# history = _json_ready(trainer.training_history)
# validation_records = [
#     record for record in history
#     if isinstance(record.get("val"), dict)
#     and "ce_loss_char" in record["val"]
# ]
# selected_record = min(
#     validation_records,
#     key=lambda record: record["val"]["ce_loss_char"],
# )

# partition_manifests = {}
# for partition in sorted({
#     config["data"]["train_partition"],
#     config["data"]["val_partition"],
#     config["data"]["test_partition"],
# }):
#     manifest_path = DATA_ROOT / partition / "manifest.json"
#     partition_manifests[partition] = {
#         "path": str(manifest_path.relative_to(DATA_ROOT)),
#     }

# dataset_info_path = DATA_ROOT / "dataset_info.json"
# dataset_info = (
#     {"path": dataset_info_path.name}
#     if dataset_info_path.is_file()
#     else None
# )
# config_file = {"filename": CONFIG_PATH.name}
# generated_utc = datetime.now(timezone.utc).isoformat()

# selection_metrics_path = _write_json(
#     "selection_metrics.json",
#     {
#         "schema_version": EVIDENCE_SCHEMA_VERSION,
#         "run_name": config["Name"],
#         "selection_rule": "minimum validation ce_loss_char",
#         "selected_epoch": selected_record["epoch"],
#         "validation_metrics": selected_record["val"],
#         "checkpoint_filename": selected_checkpoint.name,
#     },
# )
# test_metrics_path = _write_json(
#     "test_metrics.json",
#     {
#         "schema_version": EVIDENCE_SCHEMA_VERSION,
#         "run_name": config["Name"],
#         "checkpoint_filename": selected_checkpoint.name,
#         "metrics": test_metrics,
#     },
# )
# generated_samples_path = _write_json(
#     "generated_samples.json",
#     {
#         "schema_version": EVIDENCE_SCHEMA_VERSION,
#         "run_name": config["Name"],
#         "checkpoint_filename": selected_checkpoint.name,
#         "samples_by_strategy": test_generated_results,
#     },
# )
# training_summary_path = _write_json(
#     "training_summary.json",
#     {
#         "schema_version": EVIDENCE_SCHEMA_VERSION,
#         "run_name": config["Name"],
#         "generated_utc": generated_utc,
#         "seed": config["training"]["seed"],
#         "epochs_completed": trainer.current_epoch,
#         "global_optimizer_steps": trainer.global_optimizer_step,
#         "unique_parameters": parameter_count,
#         "device": str(device),
#         "python_version": platform.python_version(),
#         "torch_version": torch.__version__,
#         "config_file": config_file,
#         "dataset_info": dataset_info,
#         "partition_manifests": partition_manifests,
#         "training_history": history,
#     },
# )
# checkpoint_manifest_path = _write_json(
#     "checkpoint_manifest.json",
#     {
#         "schema_version": EVIDENCE_SCHEMA_VERSION,
#         "filename": selected_checkpoint.name,
#         "selected_epoch": selected_record["epoch"],
#         "global_optimizer_steps": trainer.global_optimizer_step,
#     },
# )

# wandb_run = getattr(trainer, "wandb_run", None)
# wandb_run_path = _write_json(
#     "wandb_run.json",
#     {
#         "schema_version": EVIDENCE_SCHEMA_VERSION,
#         "enabled": bool(config["training"].get("use_wandb", False)),
#         "entity": getattr(wandb_run, "entity", None),
#         "project": getattr(wandb_run, "project", config["training"].get("wandb_project")),
#         "run_id": getattr(wandb_run, "id", None),
#         "run_name": getattr(wandb_run, "name", config["Name"]),
#         "url": getattr(wandb_run, "url", None),
#     },
# )

# evidence_plot_path = EVIDENCE_DIR / "training_curve.png"
# figure, axis = plt.subplots(figsize=(9, 5))
# for split in ("train", "val", "test"):
#     points = [
#         (record["epoch"], record[split]["perplexity_char"])
#         for record in history
#         if isinstance(record.get(split), dict)
#         and "perplexity_char" in record[split]
#     ]
#     if points:
#         axis.plot(
#             [point[0] for point in points],
#             [point[1] for point in points],
#             marker="o",
#             label=split,
#         )
# axis.set_title(
#     f"{config['Name']} | {parameter_count:,} parameters | "
#     f"{trainer.global_optimizer_step:,} optimizer steps"
# )
# axis.set_xlabel("Epoch")
# axis.set_ylabel("Character perplexity")
# axis.grid(alpha=0.3)
# axis.legend()
# figure.tight_layout()
# figure.savefig(evidence_plot_path, dpi=160)
# plt.show()
# plt.close(figure)

# shutil.copy2(CONFIG_PATH, EVIDENCE_DIR / "config_P1.yaml")
# shutil.copy2(trainer.expt_root / "model_arch.txt", EVIDENCE_DIR / "model_arch.txt")

# evidence_files = sorted(
#     path for path in EVIDENCE_DIR.iterdir()
#     if path.is_file() and path.name != "submission_manifest.json"
# )
# submission_manifest_path = _write_json(
#     "submission_manifest.json",
#     {
#         "schema_version": EVIDENCE_SCHEMA_VERSION,
#         "generated_utc": generated_utc,
#         "files": {
#             path.name: {}
#             for path in evidence_files
#         },
#     },
# )

# archive_path = PROJECT_ROOT / "handin.tar.gz"
# with tarfile.open(archive_path, "w:gz") as archive:
#     for source_dir in (PROJECT_ROOT / "mytorch", PROJECT_ROOT / "hw4lib"):
#         archive.add(
#             source_dir,
#             arcname=f"handin/{source_dir.name}",
#             filter=lambda info: None if "__pycache__" in info.name else info,
#         )
#     for artifact_path in sorted(EVIDENCE_DIR.iterdir()):
#         if artifact_path.is_file():
#             archive.add(
#                 artifact_path,
#                 arcname=f"handin/{artifact_path.name}",
#             )

# trainer.cleanup()
# print("Evidence directory:", EVIDENCE_DIR)
# print("Submission archive:", archive_path)
# print("Checkpoint weights were not added to the archive.")
# # ====================== END DO NOT MODIFY CELL ======================

# # Final submission check

# import subprocess
# import sys

# # Run the test module with the same Python interpreter as this script
# result = subprocess.run(
#     [sys.executable, "-m", "tests.test_hw4p1"],
#     cwd=".",  # Must be the project root, the folder that contains tests/
# )

# # Exit with the test's return code (0 = pass)
# sys.exit(result.returncode)