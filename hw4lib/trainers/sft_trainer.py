"""Response-only supervised fine-tuning for the P1 decoder."""
import json
import math
import yaml
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from .base_trainer import BaseTrainer
from ..decoding.sequence_generator import SequenceGenerator
from ..utils.webnlg import format_webnlg_prompt, score_webnlg


class SFTTrainer(BaseTrainer):
    """Train a decoder on prompt/response pairs.

    Complete the marked training, validation, and generation methods.
    Reuse your P1 model and decoding implementation.
    """
    def __init__(self, model, tokenizer, config, run_name, config_file, device=None):
        super().__init__(model, tokenizer, config, run_name, config_file, device)
        self.best_metric = -float("inf")  # Higher Kaggle score is better.
        self.amp_enabled = bool(config["training"].get("amp", True)) and torch.device(self.device).type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        # TODO (SOLVED): Use summed cross-entropy, ignoring labels equal to -100.
        # Summed CE: L = -sum_t log p(y_t | y_<t), skipping label -100 (prompt/pad).
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")  # TODO (SOLVED)

    def _init_experiment(self, run_name, config_file):
        """Provided: use a new output directory, or explicitly resume an existing run."""
        from time import time_ns
        root = (
            Path(self.config.get("output_dir", "expts"))
            .expanduser()
            .resolve()
            / run_name
        )
        resume = self.config["training"].get("resume", False)
        if resume:
            last_checkpoint = root / "checkpoints" / "last.pth"
            if not last_checkpoint.is_file():
                raise FileNotFoundError(
                    f"Cannot resume: {last_checkpoint} was not found. "
                    "If training stopped before the first checkpoint, set this run's resume flag to false and rerun."
                )
        else:
            if root.exists():
                # Preserve any experiment containing saved model weights.
                has_checkpoint = any(
                    path.is_file()
                    and path.suffix.lower() in {".pth", ".pt", ".ckpt"}
                    for path in root.rglob("*")
                )
                if has_checkpoint:
                    raise FileExistsError(
                        f"Experiment {run_name!r} already contains saved model weights. "
                        "Set resume to true to continue from last.pth, or choose a new run name."
                    )
                # Finish the notebook's previous W&B session before
                # moving its files.
                if self.use_wandb:
                    import wandb
                    if wandb.run is not None:
                        wandb.finish()
                archived_root = root.with_name(
                    f"{root.name}-before-first-checkpoint-{time_ns()}"
                )
                root.rename(archived_root)
                print(
                    "Note: The previous attempt has no saved checkpoint. "
                    f"Its files were preserved at {archived_root}. "
                    "Starting this experiment again from the P1 checkpoint."
                )
            root.mkdir(parents=True, exist_ok=False)
            (root / "config.yaml").write_text(yaml.safe_dump(self.config))
            (root / "model.txt").write_text(str(self.model) + "\n")
        checkpoint, attn, text = (root / part for part in ("checkpoints", "attn", "text"))
        for directory in (checkpoint, attn, text):
            directory.mkdir(exist_ok=True)
        if self.use_wandb:
            import wandb
            if wandb.run is not None:
                wandb.finish()
            self.wandb_run = wandb.init(
                project=self.config["training"].get("wandb_project", "hw4p2"),
                entity=self.config["training"].get("wandb_entity") or None,
                name=run_name, config=self.config,
                id=self.config["training"].get("wandb_run_id") or None,
                resume="must" if resume else None, dir=str(root))
        return root, checkpoint, attn, text, checkpoint / "best.pth", checkpoint / "last.pth"


    @staticmethod
    def _metrics(loss_sum, token_count):
        """Provided: perplexity here is response-token PPL, not character PPL."""
        if token_count <= 0:
            raise ValueError("No supervised response tokens")
        ce = loss_sum / token_count
        if not math.isfinite(ce):
            raise FloatingPointError("Non-finite response loss")
        return {"response_ce": ce, "response_ppl": math.exp(ce), "response_tokens": token_count}

    def _batch(self, batch):
        """Provided: move tensors and reject a batch without supervised targets."""
        inputs, labels = batch["input_ids"].to(self.device), batch["labels"].to(self.device)
        if inputs.ndim != 2 or inputs.shape != labels.shape:
            raise ValueError("input_ids and labels must have matching (B, T) shapes")
        count = int((labels != -100).sum())
        if count == 0:
            raise ValueError("Batch has no supervised response tokens")
        return inputs, labels, count

    def _train_epoch(self, dataloader):
        """Accumulate summed losses; normalize gradients by the cycle's token count.

        Handle a partial final accumulation cycle. Unscale before clipping.
        Advance the scheduler only when the optimizer step ran.
        """
        # Provided: keep this call when implementing the training loop.
        self._bind_model_to_active_wandb()
        # TODO (SOLVED): Implement one training epoch using the instructions above.
        # Validate that the optimizer exists and the dataloader is non-empty.
        if getattr(self, "optimizer", None) is None or len(dataloader) == 0:
            raise ValueError("Optimizer must be initialized and dataloader non-empty")
        # Read and validate the accumulation interval.
        accumulation = self.config["training"].get("gradient_accumulation_steps", 1)
        if isinstance(accumulation, bool) or not isinstance(accumulation, int) or accumulation <= 0:
            raise ValueError("gradient_accumulation_steps must be a positive integer")
        # Read and validate the gradient-clip norm.
        clip = float(self.config["training"].get("gradient_clip", 1.0))
        if not math.isfinite(clip) or clip <= 0:
            raise ValueError("gradient_clip must be finite and positive")

        scheduler = getattr(self, "scheduler", None)
        num_batches = len(dataloader)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss, total_tokens, cycle_tokens = 0.0, 0, 0  # running sums for logging / normalization

        bar = tqdm(dataloader, desc="SFT train", leave=False)
        for index, batch in enumerate(bar):
            inputs, labels, count = self._batch(batch)
            # Forward pass in mixed precision when enabled.
            with torch.autocast(device_type=torch.device(self.device).type, enabled=self.amp_enabled):
                logits, _ = self.model(inputs)  # (B, T, V)
                # Summed CE over supervised tokens: sum_t -log p(y_t).
                loss = self.criterion(logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            # Backprop the summed loss (scaled for AMP); normalized by tokens later.
            self.scaler.scale(loss).backward()
            total_loss += loss.item()
            total_tokens += count
            cycle_tokens += count

            at_boundary = (index + 1) % accumulation == 0
            at_final_batch = (index + 1) == num_batches
            if at_boundary or at_final_batch:
                # Undo AMP scaling so grads are true values before dividing/clipping.
                self.scaler.unscale_(self.optimizer)
                # Mean gradient per supervised token: g = (1/C) * sum_t grad(l_t).
                for parameter in self.model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(cycle_tokens)
                # Clip global grad norm: g <- g * min(1, clip / ||g||).
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                # Step through the scaler; a skipped step lowers the scale.
                old_scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                step_ran = self.scaler.get_scale() >= old_scale
                if step_ran:
                    self.global_optimizer_step += 1
                    if scheduler is not None:
                        scheduler.step()  # advance LR only on a real optimizer step
                self.optimizer.zero_grad(set_to_none=True)
                cycle_tokens = 0
            # Show running response CE = total NLL / total tokens.
            bar.set_postfix(response_ce=total_loss / total_tokens)
        return self._metrics(total_loss, total_tokens), {}

    @torch.inference_mode()
    def _validate_epoch(self, dataloader):
        """Compute response CE from total NLL / total supervised tokens."""
        # TODO (SOLVED): Evaluate without gradients; exclude prompt and padding targets.
        self.model.eval()
        total_loss, total_tokens = 0.0, 0  # running NLL sum and token count
        for batch in tqdm(dataloader, desc="SFT val", leave=False):
            inputs, labels, count = self._batch(batch)
            with torch.autocast(device_type=torch.device(self.device).type, enabled=self.amp_enabled):
                logits, _ = self.model(inputs)  # (B, T, V)
            # Summed CE; -100 labels (prompt/pad) are ignored by the criterion.
            loss = self.criterion(logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1))
            total_loss += loss.item()
            total_tokens += count
        # CE = total NLL / total tokens; PPL = exp(CE).
        return self._metrics(total_loss, total_tokens)

    @torch.inference_mode()
    def generate(self, records):
        """Generate from the triples alone, using your P1 greedy decoder.

        Do not append references to prompts. Decode one unpadded prompt at a time.
        Limit total context and stop at generated EOS, excluding prompt text.
        """
        # TODO (SOLVED): Use SequenceGenerator and the model's score/score_cached methods.
        self.model.eval()
        # Generation budget (new tokens), default 128.
        budget = self.config.get("generation", {}).get("max_new_tokens", 128)
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        predictions = []
        for record in tqdm(records, desc="SFT generate", leave=False):
            # Prompt comes from triples only; references are never appended.
            prompt_ids = self.tokenizer.encode(format_webnlg_prompt(record["triples"]))
            if len(prompt_ids) == 0 or len(prompt_ids) >= self.model.max_len:
                raise ValueError("Prompt is empty or does not fit in the model context")
            prompt = torch.tensor([prompt_ids], device=self.device)  # (1, L_prompt)
            # L_gen = min(L_max, L_prompt + L_new).
            max_length = min(self.model.max_len, len(prompt_ids) + budget)
            # KV cache is only used with RoPE models.
            cached_fn = self.model.score_cached if getattr(self.model, "use_rope", False) else None
            decoder = SequenceGenerator(
                score_fn=self.model.score,
                tokenizer=self.tokenizer,
                max_length=max_length,
                device=self.device,
                cache_score_fn=cached_fn,
            )
            sequences, _ = decoder.generate_greedy(prompt)
            # Cut off anything after the first generated EOS.
            sequence = decoder.post_process_sequence(sequences[0], self.tokenizer, start_index=len(prompt_ids))
            # Keep only generated tokens (drop the prompt prefix).
            generated = sequence[len(prompt_ids):]
            predictions.append(self.tokenizer.decode(generated.tolist(), skip_special_tokens=True))
        return predictions

    def evaluate(self, dataloader, records=None):
        """Provided: combine teacher-forced response loss with generated-text metrics."""
        metrics = self._validate_epoch(dataloader)
        if records is not None:
            predictions = self.generate(records)
            scores = score_webnlg(predictions, [row["references"] for row in records])
            metrics.update(bleu=scores["bleu"], rouge_l=scores["rouge_l"],
                           kaggle_score=scores["kaggle_score"], examples=len(records))
        return metrics

    def train(self, train_dataloader, val_dataloader, dev_records):
        """Run epochs and select the best generated dev Kaggle-score checkpoint.

        Save last.pth for resuming the next epoch and best.pth for prediction.
        Log token loss and generation scores as different quantities.
        """
        # TODO (SOLVED): Run training/evaluation, update best Kaggle score, log, and save checkpoints.
        if not dev_records:
            raise ValueError("dev_records must be non-empty")
        epochs = self.config["training"]["epochs"]
        # Keep a per-epoch history (also stored inside checkpoints).
        if not hasattr(self, "training_history"):
            self.training_history = []

        for epoch in range(self.current_epoch, epochs):
            # Reshuffle deterministically per epoch if the sampler supports it.
            sampler = getattr(train_dataloader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            train_metrics, _ = self._train_epoch(train_dataloader)
            dev_metrics = self.evaluate(val_dataloader, dev_records)

            # Kaggle score S_dev = (BLEU + ROUGE-L) / 2 picks the best checkpoint.
            improved = dev_metrics["kaggle_score"] > self.best_metric
            if improved:
                self.best_metric = dev_metrics["kaggle_score"]

            # Log token-level loss and generation scores as separate quantities.
            entry = {"epoch": epoch + 1, "train": train_metrics, "dev": dev_metrics,
                     "best_metric": self.best_metric, "improved": improved}
            self.training_history.append(entry)
            if self.use_wandb:
                payload = {f"train/{k}": v for k, v in train_metrics.items()}
                payload.update({f"dev/{k}": v for k, v in dev_metrics.items()})
                self.wandb_run.log(payload, step=epoch + 1)
            print(f"Epoch {epoch + 1}/{epochs} | train CE {train_metrics['response_ce']:.4f} "
                  f"| dev CE {dev_metrics['response_ce']:.4f} "
                  f"| dev Kaggle {dev_metrics['kaggle_score']:.2f}")

            # Advance the epoch counter before saving so resume starts at the next epoch.
            self.current_epoch = epoch + 1
            if improved:
                self.save_checkpoint("best.pth")
            self.save_checkpoint("last.pth")
            # Write history every epoch so it survives interruptions.
            (self.expt_root / "history.json").write_text(
                json.dumps(self.training_history, indent=2, default=str))
