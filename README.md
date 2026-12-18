# Masked Diffusion Language Model

A PyTorch / PyTorch-Lightning implementation of the **MDLM** paper (*Simple and Effective Masked Diffusion Language Models*, Sahoo et al., 2024), extended with **position-dependent** and **moving-sigmoid** noising schedules, and benchmarked against an autoregressive baseline on a conversational QA task.

---

## What is in this repository

The project is split into four layers:

1. **The neural backbone** (`models/`): a small, custom RoPE-based Transformer written from scratch that can be instantiated as an autoregressive (AR), a bidirectional encoder (BERT), or a Diffusion-Transformer (DiT) variant.
2. **The diffusion process** (`diffusion_lightning.py`, `noise/`): the MDLM training objective (weighted CE), the SUBS parameterization, the SUBS-aware reverse diffusion sampler, and three type of noising schedules: 
    - *independent*: the one proposed in the *Simple and Effective Masked Diffusion Language Models* paper
    - *position*: a position dependent noise schedule that assign a weight on each position
    - *moving sigmoid*: a position dependent noise schedule that weights noise according to the sigmoid fuction
3. **Data & training pipeline** (`data_processing/`, `main.py`, `chat.py`): tokenization, QA-style sequence chunking, Lightning training loop (resumable from the batch where it stopped), and an interactive chat session.
   A second baseline, **BlockBERT** (`block_lightning.py`), is a BERT that writes the answer `k` tokens per forward pass, left to right: between the AR baseline (`k = 1`) and a one-shot BERT (`k = T_ans`).
4. **Evaluation & analysis** (`benchmark.py`, `tests/`): intrinsic trajectory metrics, extrinsic semantic metrics, an LLM-as-a-Judge harness, and sanity tests for the corruption schedules.

---

## How to run it

```bash
# 1. install
pip install -r requirements.txt

# 2. pick or write a config file in configs/: its `mode` chooses the model (AR | DiT | BlockBERT)

# 3. train
python main.py --config_file configs/blockbert_k4.yaml        # without --config_file: configs/config.yaml

# 4. chat with a trained checkpoint for AR
python chat.py
```

### Config files

`main.py` reads the config file given with `--config_file` (also `-config_file` or `-c`; default `configs/config.yaml`). Arguments of the form `key.sub=value` after it override the file for that run, and a key that is not in the file prints a warning (it is probably misspelled). `python main.py --help` lists the options.

```bash
python main.py --config_file configs/blockbert_k4.yaml training.max_time=00:06:00:00 block.k=8
```

| File | What it runs |
|---|---|
| `configs/config.yaml` | the default config, also read by the chat (`chat/`) and `benchmark.py` |
| `configs/dit_padfill.yaml` | the DiT fine-tune (moving sigmoid, PAD filler) that made the fine-tuned sigmoid model, `checkpoints/padfill/DiT-moving_sigmoid-epoch=00-step=3600-val_loss=2.8390.ckpt` |
| `configs/blockbert_k4.yaml` | BlockBERT with blocks of 4 tokens, from the Ettin encoder, 12 hours on the same data as `dit_padfill.yaml`. Its best checkpoint, after 3 epochs: `checkpoints/blockbert_k4/BlockBERT-k4-epoch=02-step=13034-val_loss=2.2586.ckpt` |

### Resuming an interrupted run

Training writes `<training.checkpoint_dir>/last.ckpt` (default `checkpoints/last.ckpt`) every `training.last_every_n_steps` optimizer steps (default 200), when training ends, after a Python error and on Ctrl-C. To continue, run the same command (same config file and overrides) plus `training.resume=true`:

```bash
python main.py --config_file configs/blockbert_k4.yaml training.resume=true   # or training.resume=<path of a checkpoint>
```

The run continues from the batch where the checkpoint was written, with the same order of the training samples, the same random draws and the same optimizer, scheduler and step counters (`utils/callbacks.py`: `LastCheckpoint`, `TrainDataPosition`). Keep the data settings of the interrupted run (`max_conversations`, `debug_subset_size`, `validation_fraction`, `seed`, `T_ctx`, `T_ans`, `B`): a resume with another training set is refused. After a hard crash (power loss, killed process) the run continues from the last periodic write; after Ctrl-C or an error, from the batch where it stopped (the gradients of an unfinished accumulation window are dropped). A finished run continues the same way into more epochs (`training.max_epochs`). `training.max_time` counts the time of the resumed runs too. A new run (`training.resume=false`) refuses to start while `last.ckpt` exists: move it, or use another `training.checkpoint_dir`.

Every checkpoint is written to `<name>.tmp` and renamed when complete (`AtomicCheckpointIO`): a crash during a write keeps the previous file. Lightning's own writer goes through the system temp folder, which in WSL is RAM (`/tmp` is a tmpfs): available RAM fell by about 3.5 GB at every write of the 1.8 GB checkpoint (down to 0.9 GB), and a crash during its final copy left a truncated file. Once on disk, the checkpoint is also dropped from the Linux page cache. WSL's page cache is RAM taken from Windows and not given back, so without this a 1.8 GB checkpoint every 200 steps would keep it full.

### BlockBERT

```bash
python main.py --config_file configs/blockbert_k4.yaml                 # k = 4, 12 hours
python main.py --config_file configs/blockbert_k4.yaml block.k=16 training.checkpoint_dir=checkpoints/blockbert_k16
```

It starts from the Ettin encoder (`jhu-clsp/ettin-encoder-150m`, 0.6 GB, downloaded once into the Hugging Face cache) and uses the data of the DiT runs (the first 40 000 conversations, already cached in `.data/smoltalk_first40000/`). It validates every 300 optimizer steps. It runs with B = 1 and 16 accumulation steps, the DiT's 16 samples per optimizer step. That puts 6.3 GB of the 8 GB card in use, Windows' share included, at 0.32 optimizer steps/s in fp32 (5 samples/s, as fast per sample as B = 2). With B = 2 the card was full (7.7 GB). On Dec 9, three minutes into such a run, the NVIDIA driver crashed Windows (blue screen `VIDEO_TDR_FAILURE`, status "insufficient resources"). A second run needs another `training.checkpoint_dir` (or the first one's `last.ckpt` moved away), see above.

The dataset (`HuggingFaceTB/smoltalk`) is downloaded automatically into `.data/`. Trained checkpoints are saved under `checkpoints/`; fine-tuned weights live under `.weights/`. The chat script reads `configs/config.yaml` and the `checkpoint` path declared there.

---

## File structure

```
.
├── LICENSE
├── README.md
├── project.md                 # project planning notes
├── requirements.txt
├── configs/                   # one config file per experiment: main.py --config_file configs/<file>.yaml
│   ├── config.yaml            # default of main.py, the chat and benchmark.py
│   ├── dit_padfill.yaml       # DiT, moving sigmoid, PAD filler: the fine-tuned sigmoid model
│   └── blockbert_k4.yaml      # BlockBERT with k = 4, 12 hours
│
├── main.py                    # entry point: load → tokenize → train → generate
├── chat.py                    # interactive REPL for a trained checkpoint
├── diffusion_lightning.py     # ★ THE Diffusion LightningModule (training + sampling)
├── GPT_Lightning.py           # LightningModule for the AR baseline
├── block_lightning.py         # BlockBERT: a BERT writing the answer k tokens per forward pass
├── benchmark.py               # perplexity, BERTScore, FBD, LLM-judge, trajectory
│
├── data_processing/
│   ├── data_manager.py        # tokenization + QA chunking (AR & DiT pipelines)
│   └── samplers.py            # fault-tolerant PyTorch samplers
│
├── noise/
│   ├── noise_schedule.py      # loglinear / cosine / geometric σ(t) schedules
│   └── masking_schedule.py    # ★ independent / position / moving-sigmoid schedules
│
├── models/
│   ├── base_model.py          # shared layers (RoPE, MHA, FFN, Block, LastBlock)
│   ├── AR.py                  # causal baseline
│   ├── BERT.py                # bidirectional encoder variant
│   ├── DiT.py                 # ★ DiT: the MDLM denoiser (timestep-conditioned)
│   ├── mdlm.py                # original MDLM reference implementation (deprecated)
│   ├── noise_schedule.py      # duplicate of /noise/noise_schedule.py (older copy)
│   └── masking_schedule.py    # duplicate of /noise/masking_schedule.py (older copy)
│
├── scripts/
│   ├── smoke_train_mdlm.py
│   ├── smoke_train_reconstruction.py
│   └── smoke_train_toydataset.py
│
├── tests/
│   ├── test.py
│   ├── test_checkpoints.py
│   ├── test_corruption.py
│   ├── test_corruption_diffusion.py    # visual check of the diffusion corruption
│   ├── test_moving_sigmoid.py          # unit tests for the sigmoid schedule
│   ├── debug_visual.py
│   └── cude_test.py
│
├── utils/
│   ├── utils.py
│   ├── precision.py           # bf16 mixed precision policy (fp32 fallback) + fp32 regions
│   ├── callbacks.py           # GenerationMonitor (EOS rate of sampled answers); resuming: LastCheckpoint,
│   │                          # TrainDataPosition, AtomicCheckpointIO
│   ├── transfer_weights.py    # Hugging Face → custom state-dict translation
│   └── layers_checks.py       # layer-by-layer diagnostic vs. the HF reference
│
├── docs/
│   └── mdlm.md                # short mathematical note on the position schedule
│
├── checkpoints/               # Lightning checkpoints (auto-saved)
├── lightning_logs/            # TensorBoard logs
├── .weights/                  # manually-saved raw state-dicts
├── .data/                     # cached datasets & tokenized arrows
├── losses.csv
├── summary.csv
└── plots.ipynb                # visualization / exploratory notebook
```

---

## What the most important files do

### `main.py` — the experiment launcher
Single entry point that:

1. Reads the config file given with `--config_file` (default `configs/config.yaml`) and the `key.sub=value` overrides after it (`mode ∈ {AR, DiT, BlockBERT}`, batch size, layers, heads, learning rate, diffusion hyperparameters).
2. Downloads `HuggingFaceTB/smoltalk` and splits it into train / validation.
3. Builds the tokenizer from `jhu-clsp/ettin-decoder-150m`.
4. Tokenizes the conversations and groups them into `T_ctx` + `T_ans` blocks through `DataManagerQA`.
5. Optionally loads a Hugging Face checkpoint into the custom backbone through `utils/transfer_weights.py`.
6. Trains the model with PyTorch-Lightning (the 2 best checkpoints by `val_loss`, plus `last.ckpt` to resume: see *Resuming an interrupted run*) **or** runs in inference-only mode.
7. At the end, generates qualitative answers for a fixed list of test prompts using the appropriate sampler (autoregressive for `AR`, conditional reverse diffusion for `DiT`, block by block for `BlockBERT`).

### `diffusion_lightning.py` — the MDLM training & sampling logic ★
This is the heart of the project. It implements, in one LightningModule:

- **SUBS parameterization** (`_subs_parameterization`): zeroes the logit at the `[MASK]` index (`p(mask) = 0`) and forces the output for already-visible tokens to be a point mass on that token, making their CE contribution zero.
- **The forward corruption** (`q_xt`): given the per-position masking probability `p` returned by the chosen schedule, scatters the mask into the answer block of every sequence in the batch.
- **The continuous-time MDLM loss** (`_forward_pass_diffusion`): samples `t ∼ U(ε, 1)`, looks up `σ(t)` and `move_chance, loss_weight` from the masking schedule, corrupts `x`, gathers the log-probability of the clean answer tokens, and returns the negative weighted log-likelihood.
- **The unconditional reverse-diffusion sampler** (`_sample` / `_ddpm_update`).
- **The conditional QA sampler** (`generate` / `_ddpm_update_conditional`): fixes the prompt tokens, runs the reverse process *only* on the answer positions, and uses the exact MDLM formula `p_θ(x_s | x_t) = (μ_t − μ_s)/μ_t · p_θ(x_0 | x_t) + μ_s/μ_t · δ_MASK` with Gumbel-top-k sampling. The answer ends at its first stop token (EOS, or the `[PAD]` filler). An optional stop rule (`stop_rule=True`, off by default) makes a stop token drawn at a slot that still has a `[MASK]` before it only tentative: once every slot before it is revealed it is masked again (with the stop tokens after it) and drawn again with the whole text before it in view, and only a stop token drawn that way ends the answer; the loop then ends as soon as every answer in the batch is finished. On both the EOS-fill and the PAD-fill checkpoints it removed many early stops but more answers ended mid-sentence than with the plain sampler (on the PAD-fill model, on 186 prompts, 55% of the answers end on punctuation against 74%), so it is off by default.

The loss / metrics are tracked through custom `NLL` / `BPD` / `Perplexity` aggregators that accumulate over the union of all masked positions.

### `noise/masking_schedule.py` — the schedule dispatcher
A single `Masking` class that exposes three pluggable schedules, each returning `(move_chance, loss_weight)` for a batch of timesteps:

- **`vanilla_masking`** — the MDLM baseline: every position is masked with the same probability `1 − e^{−σ(t)}`.
- **`position_dependent_masking`** — uses weights `ρ_i = 1 + γ (l_i − ½)` so that the right half of the answer block is masked more aggressively, while the average mask rate stays equal to the vanilla schedule.
- **`moving_sigmoid_masking`** — masks according to `σ(k(l − c_t))`, with the front `c_t` solved analytically so that the *average* mask rate matches `1 − α_t`. This is the "moving front" schedule described in the LaTeX notes.

### `models/DiT.py` — the denoising network ★
The MDLM denoiser. A RoPE-based Transformer that:

- Embeds tokens with a tied input/output embedding.
- Encodes the diffusion time `t` through `TimestepEmbedder` (sinusoidal → MLP) and injects it via **adaptive layer norm (ALN)** in every block (Peebles & Xie, "Scalable Diffusion Models with Transformers").
- Stores `last_hidden` and `logits` on the module so the trajectory evaluator in `benchmark.py` can read them without recomputing the forward pass.

`models/AR.py` and `models/BERT.py` are the same architecture with `is_causal=True` / `False` respectively, used as a baseline and as the encoder weight donor.

The DiT and BlockBERT start from the Ettin encoder weights (`utils/transfer_weights.py`). Our layers attend to the whole sequence, while Ettin uses a 128-token sliding window in 2 of every 3 layers (`local_attention: 128`, `global_attn_every_n_layers: 3` in its config). So the transferred model reproduces Ettin exactly only on short inputs: the logits are identical at 16 tokens and differ at 120 and 214. Fine-tuning adapts it to global attention.

### `data_processing/data_manager.py` — QA chunking
`DataManagerQA` converts the smoltalk conversations into `[BOS] context [answer][EOS][PAD...] [PAD...]` blocks of size `T_ctx + T_ans` and records the answer-start index per sample. It exposes two grouping strategies (`group_texts_ar` and `group_texts_dit`); the diffusion model uses the latter, which keeps the question frozen and reserves `T_ans` slots for the answer. The answer block is always `T_ans` slots long, exactly as at generation time (where the model does not know the answer length): the answer ends with one EOS ("the answer ends here") and the free slots after it hold a trained, visible filler, `[PAD]` ("the answer is already over"), so the model learns where the answer ends. Only the PADs after the block are hidden and out of the loss: the two uses of `[PAD]` are kept apart by the explicit `attention_mask` and labels, never by the token id. `diffusion.answer_fill: eos` fills the block with EOS instead (LLaDA's recipe); EOS then means both "ends here" and "already over", and sampled answers stop too early (see Rainbow Padding, arXiv 2510.03680, and VoidPadding, arXiv 2606.17999). Measured on 150 validation prompts (64 steps, temperature 0.8): one epoch of fine-tuning with the PAD filler, from the EOS-fill checkpoint, cut the answers that stop before half the reference length from 27% to 15%, with the same share of answers ending on punctuation (74% against 76%).

### `GPT_Lightning.py` — the AR baseline
Standard autoregressive LightningModule: shift-based next-token CE loss, top-k/top-p `generate_stream` for the chat demo, and the same AdamW + warmup scheduler used by the diffusion side so the two are directly comparable.

### `block_lightning.py` — BlockBERT, the block-autoregressive baseline
A BERT that predicts the next `k` tokens: the answer is split into blocks of `k` slots, and one forward pass of the encoder over `[context | answer so far | k × [MASK]]` predicts the whole next block, each slot sampled independently; the next block follows until a block holds the end of the answer. So `p(answer) = Π_b Π_{i ∈ b} p(x_i | context, blocks < b)`, with `T_ans / k` forward passes at most (16 for `T_ans = 256`, `k = 16`): `k = 1` is an autoregressive model, `k = T_ans` a one-shot BERT.

Training follows **Block Diffusion** (BD3-LM, Arriola et al., *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models*, ICLR 2025) with every slot of a block masked (`t = 1`, one denoising step per block), which makes it the semi-autoregressive decoder of **SAT** (Wang et al., *Semi-Autoregressive Neural Machine Translation*, EMNLP 2018) with `[MASK]` placeholders as inputs. All the blocks of a sample are trained in one forward pass over `[context | answer, all [MASK] | padding] + [clean copy of blocks 0..n−2]`, with BD3-LM's attention mask: a `[MASK]` block sees the context, the clean copy of the blocks before it, and itself; the clean copy is block-causal and keeps the rotary positions of the answer slots. Each block is predicted from exactly what generation shows the model, so training and generation give the same log-probabilities (checked in a test). The data layout, PAD filler and metrics are those of the DiT (`train/*`, `val/*`, `val/content_nll`, `val_loss`): for BlockBERT `val/content_nll` is the exact NLL of the answers under the model, for the DiT it is its diffusion loss (ELBO terms), not an exact likelihood. The backbone is `models/BERT.py`, the same Ettin encoder the DiT starts from, without time conditioning; only the answer slots go through the 50k-word output layer, so with `k = 16` and `B = 2` a worst-case training step (768 context tokens, 1264 tokens in total) peaks at 5.0 GiB on the RTX 2070, and a whole `main.py` run (with validation and the generation monitor) at 5.6 GiB (the DiT: 7.2 GiB at 1024 tokens).

Related models not implemented here: Blockwise Parallel Decoding (Stern et al., 2018), Multi-Token Prediction (Gloeckle et al., 2024) and Medusa (Cai et al., 2024) add `k` output heads to an autoregressive model; LLaDA (Nie et al., 2025) samples a masked diffusion model block by block only at inference.

### `benchmark.py` — evaluation suite
A collection of evaluators, not all of which are wired into a single runner:

- `Perplexity` — exact next-token NLL for AR; ELBO-based NLL for the DDM.
- `ChatStructureEvaluator` — length distribution, missing-EOS rate, user-token hallucinations.
- `DiversityEvaluator` — N-gram type/token ratio and Self-BLEU with smoothing for short responses.
- `SemanticEvaluator` — BERTScore (micro) and Fréchet BERT Distance on joint `[Prompt ⊕ Response]` embeddings (macro).
- `LLMJudgeEvaluator` — pairwise A/B judging with a randomized position-swap to neutralize position bias; calls any OpenAI-compatible endpoint (also works with local Ollama / vLLM).
- `DiffusionTrajectoryEvaluator` — records, for every reverse-diffusion step, the **masked-token Shannon entropy**, the **step-perplexity against the ground truth**, and the **cosine similarity of the mean-pooled hidden state to the final state** (semantic convergence). It is the tool that produced the "Trajectory Analysis" plots in the LaTeX write-up.
- `BenchmarkOrchestrator` — high-level runner that ties generation + evaluation + plotting together (most evaluators are scaffolded but the orchestration is left as a starting point).

### `configs/` — one config file per experiment
Everything that varies between experiments lives in a config file (see *Config files*): `mode` (AR, DiT or BlockBERT), `block.k` (BlockBERT's block size), the resume settings (`training.resume`, `training.checkpoint_dir`, `training.last_every_n_steps`), `corruption_type` (`independent` / `position` / `moving_sigmoid`), `position_gamma`, `sigmoid_k`, `calibrated_sigmoid`, noise schedule, batch size, sequence lengths, learning rate, `precision` (`auto` = bf16 mixed precision on GPUs with native bf16, float32 elsewhere; see `utils/precision.py`), `max_conversations` (stream only a subset of smoltalk), etc. Any key can be overridden from the command line, e.g. `python main.py --config_file configs/dit_padfill.yaml training.max_time=00:03:00:00`.

---

## Other useful descriptions

- **`models/base_model.py`** — every shared building block: `Rotary` (cached RoPE), `EmbeddingLayer`, `LayerNorm` (parametric scale, no bias), `MultiHeadAttention` (SDPA path on CPU/MPS, FlashAttention path on Ampere+), `FeedForward` (SwiGLU-style gating), `Block`, `LastBlock`, and `BaseModel` (a thin `nn.Module` with `save` / `load` helpers).
- **`utils/transfer_weights.py` + `utils/layers_checks.py`** — port the official `jhu-clsp/ettin-encoder-150m` / `ettin-decoder-150m` weights into the custom architecture and run a layer-by-layer numerical check (used in development to make sure the RoPE, attention, MLP and LayerNorm are correct before any training).
- **`scripts/`** — small smoke-train scripts on tiny datasets (tiny-shakespeare, toy reconstruction) used to iterate on the corruption schedules without paying the cost of the full smoltalk pipeline.
- **`tests/test_moving_sigmoid.py`** — eight focused unit tests covering the analytical `c_{t,k}` formula, the calibrated mean, the right-bias, and the effect of `k`. These are the tests that validate the schedule derivations from the LaTeX notes.
- **`tests/test_corruption_diffusion.py`** — a visual sanity check that prints how a real smoltalk conversation looks at `t = 0.01, 0.5, 0.99` under every corruption mode.
- **`docs/mdlm.md`** — short mathematical note introducing the position-dependent weights `w_t = 1 + γ(p_l − ½)` and `α_{t,l} = (1 − t)^{w_l}`.
- **`noise/noise_schedule.py`** vs **`models/noise_schedule.py`** — both define the same `Noise` class hierarchy (`LogLinearNoise`, `CosineNoise`, `CosineSqrNoise`, `Linear`, `Geometric`); the one under `noise/` is the live one used by `main.py`, the one under `models/` is kept for backward compatibility with the older `mdlm.py` reference implementation.
- **Lightning logs** under `lightning_logs/` (TensorBoard) and raw `losses.csv` / `summary.csv` track every run; `plots.ipynb` is the notebook used to render the figures that go into the report.

---

## Citation

```
@inproceedings{sahoo2024simple,
  title={Simple and Effective Masked Diffusion Language Models},
  author={Sahoo, Subham and Arriaga, Marianne and Gloeckle, Christophe and Vahdat, Aaron},
  booktitle={NeurIPS},
  year={2024}
}
```
