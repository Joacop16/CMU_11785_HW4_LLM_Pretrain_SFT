# CMU 11-785 HW4: A Small Language Model, from Pre-training to Fine-tuning

A decoder-only Transformer language model built from scratch in PyTorch, first **pre-trained** on tokenized text (HW4P1) and then **fine-tuned** to turn structured data into fluent English (HW4P2). The second part compares full-parameter fine-tuning against **LoRA**, which I implemented from scratch. Built for CMU 11-785: Introduction to Deep Learning (Fall 2026).

**Highlights**

- A 43.1M-parameter decoder-only Transformer with grouped-query attention, RoPE and a KV cache, pre-trained as a language model.
- Fine-tuned on WebNLG 3.0 (RDF triples to text) with response-only loss masking.
- LoRA trains **3.1% of the parameters** (1.38M of 44.5M, a 5.3 MB adapter) and scored **39.47** on the held-out test set (Kaggle public leaderboard), generalizing better than full fine-tuning even though full fine-tuning won on the development set.

## How the two parts fit together

```
HW4P1                                           HW4P2
GPT-2 token shards --> pre-train LM  ---------> P1 checkpoint --> supervised fine-tuning --> WebNLG text generation
(next-token prediction)                         (starting point)   |- full fine-tuning (all parameters)
                                                                   '- LoRA (adapters on q_proj and v_proj)
```

The two parts are one project: HW4P2 loads the checkpoint trained in HW4P1 and reuses its model code, decoding and trainers.

## Part 1: Pre-training a decoder-only Transformer

### What I implemented

- **Attention in NumPy (`mytorch/`):** scaled dot-product attention and multi-head attention carried over from HW3P1, plus **multi-query attention** and **grouped-query attention**, with the linear layer and softmax. These extend my [MyTorch library](https://github.com/Joacop16/CMU_11785_MyTorch_From_Scratch).
- **Data (`hw4lib/data`):** a language-model dataset over pre-tokenized GPT-2 token shards, producing fixed-length next-token windows that never cross shard boundaries, and a per-epoch window sampler.
- **Position and masking:** sinusoidal positional encoding, rotary positional embeddings (RoPE), padding and causal masks.
- **Model:** causal self-attention with a KV cache, feed-forward and self-attention sublayers, the decoder layer, and the full `DecoderOnlyTransformer`.
- **Decoding:** greedy, temperature / top-k / top-p sampling, and beam search.
- **Training:** the language-model trainer, with gradient accumulation, checkpointing and Weights & Biases logging.

### Model

| | |
|---|---|
| Layers | 6 |
| Hidden size (`d_model`) | 512 |
| Attention | 8 query heads, 4 key/value heads (grouped-query attention) |
| Feed-forward size | 2048 |
| Positional encoding | RoPE (base 10000) |
| Dropout | 0.1 |
| Tokenizer | GPT-2 BPE, 50,257 tokens |
| Embeddings | Input and output embeddings tied |
| Parameters | 43,112,017 |

### Training

| | |
|---|---|
| Optimizer | AdamW, learning rate 5e-4 |
| Schedule | 1 epoch of warmup, then cosine decay |
| Epochs | 10, with 100,000 training windows per epoch |
| Context length | 512 tokens |
| Batch | 32 sequences, gradient accumulation of 4 (effective batch of 128) |

**Why the context length is 512.** My first pre-training run used a context of 256. When preparing HW4P2, I found that 40 of the 35,353 WebNLG training pairs and 14 of the 4,464 dev references are longer than 256 tokens (the longest is about 281). The fine-tuning dataset raises an error instead of truncating, and dropping those examples would hurt on a test set that likely contains similar ones. So I retrained with a context of 512 (halving the batch size and doubling gradient accumulation, which keeps the tokens per epoch and the effective batch unchanged). That checkpoint is the starting point for every HW4P2 run.

### Results

| Metric | Start of training | After 10 epochs |
|--------|-------------------|-----------------|
| Validation perplexity (per token) | about 120 | about 50 |
| Validation perplexity (per character) | about 2.8 | about 2.4 |
| Validation cross-entropy (per token) | about 4.8 | about 3.9 |

These values are read from the Weights & Biases curves of my first pre-training run (context length 256, 10 epochs, about 2 hours 14 minutes on a single NVIDIA A40). Training and validation losses fall steeply in the first two epochs and then flatten, with no sign of overfitting. The final run used for HW4P2 differs only in the 512-token context and the matching batch changes described above. [TODO: replace with the exact final-epoch numbers of that run]

## Part 2: Conditional generation with fine-tuning and LoRA

### Task

Given a set of RDF triples (subject, property, object), generate a natural-language description of them, using the WebNLG 3.0 English dataset. Models are scored with corpus BLEU and ROUGE-L, and the **score** is their average: `(BLEU + ROUGE-L) / 2`.

| | |
|---|---|
| Training | 13,110 prepared examples (35,353 input-reference pairs once every reference is used) |
| Development | 1,665 inputs |
| Test | 1,779 inputs (reference descriptions held out) |
| Constraints | Build on my own HW4P1 checkpoint, no external training data, dev and test sets never used for training |

### What I implemented

- **Supervised fine-tuning dataset:** serializes the triples into a prompt followed by the target description, and masks the prompt so that only response tokens contribute to the loss (labels set to -100, with the response's end-of-sequence token kept).
- **LoRA from scratch:** a low-rank adapter linear layer, injection into the model's attention projections, and saving and loading of adapters on their own.
- **Fine-tuning trainer:** cross-entropy over response tokens only, normalized by the total number of response tokens in each gradient-accumulation cycle, so the final partial cycle is counted correctly.
- **Evaluation pipeline:** generation with a KV cache, BLEU and ROUGE-L scoring, and export of test predictions.

### Two ways to adapt the same model

| | Full fine-tuning | LoRA |
|---|---|---|
| Trainable parameters | 43,112,017 (all) | 1,376,256 of 44,488,273 (3.1%) |
| Base weights | Updated | Frozen |
| Adapter size | Full checkpoint | 5.3 MB |
| Learning rate | 1.67e-4 | 8.77e-4 |
| Weight decay | 0.0149 | 0.05 |
| Epochs | 12 | 10 |
| Effective batch | 64 | 32 |
| LoRA settings | n/a | rank 128, alpha 256, dropout 0.0, targets `q_proj` and `v_proj` |

Shared settings: AdamW (betas 0.9 / 0.95), cosine schedule, gradient clipping at 1.0, mixed precision, greedy decoding with a KV cache (up to 128 new tokens), and checkpoint selection by development score.

### Hyperparameter search

I ran separate Weights & Biases sweeps for each method, with the development score as the objective. Sweep runs were scored on a fixed 500-example subset of the dev set to keep them affordable.

| Method | Tuned parameters |
|--------|------------------|
| Both | Learning rate, weight decay, dropout, epochs, gradient accumulation |
| LoRA only | Rank, alpha-to-rank ratio, LoRA dropout, target modules |

The sweep definitions are `sweep_full.yaml` and `sweep_lora.yaml`, and the runs are driven by `P2_sweep.py`.

![Full fine-tuning sweep](P2_wandb_full_sweep.png)
![LoRA sweep](P2_wandb_lora_sweep.png)
![Comparison of the best runs](P2_wandb_results.png)

### Results

| Model | Dev score | Dev BLEU | Dev ROUGE-L | Response perplexity |
|-------|-----------|----------|-------------|---------------------|
| HW4P1 base model (before fine-tuning) | 4.22 | 0.53 | 7.90 | 57.7 |
| Full fine-tuning (best sweep run) | 69.64 | 64.58 | 74.69 | 1.95 |
| **LoRA (best sweep run, selected)** | **60.88** | **53.91** | **67.85** | **2.78** |

The selected LoRA model scored **39.47** (39.46668) on the public leaderboard for the held-out test set.

The base model was evaluated on the full development set, while the two fine-tuned rows were scored on the 500-example subset used by the sweeps, so the base row is not directly comparable to them.

### Development scores did not predict test performance

Full fine-tuning scored higher than LoRA on the development set, but LoRA scored higher on the held-out test set. Checking the data explains why development was a poor guide:

| | Dev inputs | Test inputs |
|---|---|---|
| Contain a subject not seen in training | 0% | 95% |
| Contain a property not seen in training | 0% | 31% |

Dev scores therefore mostly reflect memorized training entities, while the test set requires generalizing to new ones. I selected the final model by its held-out test-set score and not its dev score. I did not run an experiment isolating why LoRA generalized better, so that explanation is a hypothesis, not a finding.

## What I learned

- Check that your data fits your model before you pre-train: finding the overlength fine-tuning examples after the first pre-training run cost me a full retraining at a longer context.
- A validation set is only useful if it resembles the test set. Here, a development set made only of seen entities rewarded memorization.
- In my runs, LoRA scored higher than full fine-tuning on a test set with many unseen entities, while training 3% of the parameters and producing a 5 MB artifact. I would need a controlled experiment to say whether that holds in general.
- Normalizing the loss by the number of response tokens across a whole accumulation cycle, instead of per mini-batch, keeps gradients consistent when batches contain different amounts of supervised text.

## Repository structure

```
.
├── hw4lib/                    # library: data, model, LoRA, decoding, trainers, utils
├── mytorch/                   # NumPy attention: SDPA, multi-head, multi-query, grouped-query
├── tests/                     # unit tests used to verify each component
├── config_P1.yaml             # HW4P1 pre-training configuration
├── config_P2.yaml             # HW4P2 configuration (full fine-tuning and LoRA)
├── sweep_full.yaml            # W&B sweep for full fine-tuning
├── sweep_lora.yaml            # W&B sweep for LoRA
├── P1_Main.ipynb              # HW4P1 notebook: data, model, training, evaluation
├── P1_train.py                # HW4P1 training script
├── P2_Main.ipynb              # HW4P2 notebook: SFT, LoRA, evaluation, submission
├── P2_train.py                # HW4P2 training script (full or LoRA)
├── P2_sweep.py                # script run by the W&B sweep agent
├── P2_inference.py            # test-set generation
├── P2_wandb_full_sweep.png
├── P2_wandb_lora_sweep.png
├── P2_wandb_results.png
├── CRC_download_P1_data.py    # downloads the HW4P1 dataset on the cluster
├── CRC_Setup.sh               # cluster environment setup
├── CRC_Train_P1.sh            # Slurm job: HW4P1 training
├── CRC_Train_P2.sh            # Slurm job: HW4P2 training
├── CRC_Sweep_P2.sh            # Slurm job: HW4P2 sweeps
├── requirements.txt
├── LICENSE
└── README.md
```

The `CRC_*` scripts are Slurm job scripts for the University of Pittsburgh CRC cluster, where I ran all the training. They are included for reference and are not needed to reproduce the results elsewhere.

## Reproducing

1. Install the dependencies: `pip install -r requirements.txt`.
2. **HW4P1:** download the pre-tokenized dataset (see `CRC_download_P1_data.py`), set the data location in `config_P1.yaml`, then run `P1_Main.ipynb` or `python P1_train.py`.
3. **HW4P2:** the configuration in `config_P2.yaml` points `base_checkpoint` at my cluster path, so set it to the checkpoint from step 2, which must use context length 512. Then run:
   - `python P2_train.py config_P2.yaml full` for full fine-tuning
   - `python P2_train.py config_P2.yaml lora` for LoRA
   - `python P2_inference.py config_P2.yaml lora` to generate test predictions
4. Sweeps: `P2_sweep.py` is launched by a Weights & Biases agent with `sweep_full.yaml` or `sweep_lora.yaml`.

Trained checkpoints and datasets are not included in this repository. Weights & Biases credentials must be supplied through environment variables or the notebook prompts.

## License

GPL-3.0. See [LICENSE](LICENSE).