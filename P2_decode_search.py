# P2_decode_search.py: grid-search decoding settings on dev with a fixed checkpoint
# usage: python P2_decode_search.py config_P2.yaml lora
import sys, os, json, itertools, random
from pathlib import Path
import pandas as pd, torch, yaml
from hw4lib.data import GPT2Tokenizer
from hw4lib.trainers.sft_trainer import SFTTrainer
from hw4lib.utils.sft_experiment import load_selected_model
from hw4lib.utils.webnlg import load_webnlg_records, score_webnlg

CONFIG_FILE, MODE = sys.argv[1], sys.argv[2]
config = yaml.safe_load(Path(CONFIG_FILE).read_text())
config["submission"]["model"] = MODE                      # which checkpoint to decode with
expand = lambda p: str(Path(os.path.expandvars(os.path.expanduser(p))).resolve())
config["base_checkpoint"] = expand(config["base_checkpoint"])
config["output_dir"] = expand(config["output_dir"])
out = Path(config["output_dir"])
full_dir, lora_dir = out / config["runs"]["full"]["name"], out / config["runs"]["lora"]["name"]

# Fixed dev subset so every setting is scored on identical inputs
dev = load_webnlg_records(Path(config["data"]["prepared_dir"]) / "dev.jsonl")
dev = [dev[i] for i in sorted(random.Random(0).sample(range(len(dev)), min(500, len(dev))))]

# Inference-only predictor, same trick as P2_interference.py
device = "cuda" if torch.cuda.is_available() else "cpu"
predictor = object.__new__(SFTTrainer)
predictor.model = load_selected_model(config, full_dir, lora_dir).to(device)
predictor.tokenizer, predictor.config, predictor.device = GPT2Tokenizer(), config, device

# Grid: beam width x repeat penalty x length budget (1.0 repeat penalty = off)
grid = itertools.product([1, 3, 5], [1.0, 1.1], [96, 128, 160])
rows = []
for beam, rep, max_new in grid:
    config["generation"] = {"max_new_tokens": max_new, "beam_width": beam, "repeat_penalty": rep}
    preds = predictor.generate(dev)                       # generate with current settings
    refs = [r["references"] for r in dev]                    # one list of reference strings per input
    m = score_webnlg(preds, refs)                            # BLEU / ROUGE-L / Kaggle score on dev
    m = {k: v for k, v in m.items() if k != "settings"}      # drop the metric-settings dict from the table                               # BLEU / ROUGE-L / Kaggle score on dev
    rows.append({"beam": beam, "rep": rep, "max_new": max_new, **m})
    print(rows[-1], flush=True)

pd.DataFrame(rows).sort_values("kaggle_score", ascending=False).to_csv(f"decode_search_{MODE}.csv", index=False)