import argparse
import gc
import glob
import itertools
import os

import lightning as L
import torch
import datasets
import textwrap

from omegaconf import OmegaConf

from data_processing.data_manager import DataManagerQA
import utils.utils
from models.AR import AR
from models.BERT import BERT
from models.DiT import DiT

from GPT_Lightning import GPT
from diffusion_lightning import Diffusion
from block_lightning import BlockBERT

import noise.noise_schedule as noise_schedule
import noise.masking_schedule as masking_schedule

import data_processing.samplers as samplers
from utils.transfer_weights import *
import utils.precision as precision
from utils.callbacks import (GenerationMonitor, LastCheckpoint, TrainDataPosition,
                             AtomicCheckpointIO)
import tests.test as test

from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
)

from lightning.pytorch.callbacks import ModelCheckpoint


# ╭───────────────────────────────────────────────────────────────────────────╮
# │                          Model Loading                                    │
# ╰───────────────────────────────────────────────────────────────────────────╯


def load_ModernBERT():
    print("Downloading ModernBERT weights...")
    hf_model = AutoModelForMaskedLM.from_pretrained(
        "jhu-clsp/ettin-encoder-150m"
        )
    return hf_model

def load_ModernBERTDecoder():
    print("Downloading load_ModernBERTDecoder weights...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        "jhu-clsp/ettin-decoder-150m"
        )
    return hf_model


# ╭───────────────────────────────────────────────────────────────────────────╮
# │                        Dataset Loading                                    │
# ╰───────────────────────────────────────────────────────────────────────────╯

def load_shakespeare(caching_directory,
                     print_first_lines=False):
    dataset = datasets.load_dataset("Trelis/tiny-shakespeare",
                                    cache_dir=caching_directory)
    dataset = dataset.rename_column("Text", "text")

    if print_first_lines == True:
        print('\nFirst 150 element')
        print(repr(dataset['train'][0]['text'][:150]))

    return dataset

def load_smoltalk(max_conversations=None, subset_dir=None, cache_dir=".data", split="train"):
    """
    max_conversations=None: loads `split` (default: full "train" split, ~1M
        conversations; ~2 GB of parquet downloaded once into `cache_dir`).
    max_conversations=N: the train split is STREAMED and only its first N
        conversations are downloaded (~1.8 MB per 1000) and saved in
        `subset_dir`; later runs load them from there. The parquet shards are
        shuffled (every 1000-row group mixes all the smoltalk sources), so the
        first rows are a representative sample.
    """
    if not max_conversations:
        return datasets.load_dataset("HuggingFaceTB/smoltalk",
                                     "all",
                                     split=split,
                                     cache_dir=cache_dir
                                    )

    if os.path.isdir(subset_dir):
        return datasets.load_from_disk(subset_dir)

    print(f"Streaming the first {max_conversations} smoltalk conversations...")
    stream = datasets.load_dataset("HuggingFaceTB/smoltalk",
                                   "all",
                                   split="train",
                                   streaming=True)
    rows = list(itertools.islice(stream, max_conversations))
    datasets.Dataset.from_list(rows).save_to_disk(subset_dir)
    del rows
    return datasets.load_from_disk(subset_dir)

def load_smoltal_test():
    ds = datasets.load_dataset("HuggingFaceTB/smoltalk",
                               "all",
                               split="test[:10%]",                             # TODO: change it back to 'train'
                               cache_dir=".data"
                              )
    print(ds.cache_files)
    print(len(ds))
    return ds

# ╭───────────────────────────────────────────────────────────────────────────╮
# │                    Dataset diagnostics                                    │
# ╰───────────────────────────────────────────────────────────────────────────╯

def check_ar_targets(dataset,
                     split_name):
    empty_chunks = 0
    total_valid_targets = 0
    min_valid_targets = None
    max_valid_targets = 0

    for example in dataset:
        targets = example["output_ids"]

        valid_targets = sum(
            token != -100
            for token in targets
        )

        total_valid_targets += valid_targets

        if valid_targets == 0:
            empty_chunks += 1

        if min_valid_targets is None:
            min_valid_targets = valid_targets
        else:
            min_valid_targets = min(
                min_valid_targets,
                valid_targets,
            )

        max_valid_targets = max(
            max_valid_targets,
            valid_targets,
        )

    print(f"\n[{split_name} TARGET CHECK]")
    print("Chunks:", len(dataset))
    print("Empty chunks:", empty_chunks)
    print("Minimum valid targets:", min_valid_targets)
    print("Maximum valid targets:", max_valid_targets)
    print("Total valid targets:", total_valid_targets)

def print_token_examples(process_tokens, tokenizer,
                         keys = ['input_ids']):
    print('\nexample of the tokenized dataset (encoded and decoded): \n')
    i = -7
    for key in keys:
        print(f"first ids: {process_tokens[i][key][:20]}")
        print(f"last  ids: {process_tokens[i][key][-20:]}")
        print(f"len:       {process_tokens[i][key].shape}")
        print("Detokenized token: ")
        print(repr(tokenizer.decode(process_tokens[key][i])))

        print()
        print(f"len process_tokens: {len(process_tokens['input_ids'])}\n\n")



def count_pad(process_tokens,
              tokenizer):
    n_pad, tot = 0, 0
    pad_str = tokenizer.pad_token
    pad = torch.tensor(tokenizer.encode(pad_str, add_special_tokens=False))

    for ids in process_tokens['input_ids']:
        are_pad = ids == pad
        n_pad += are_pad.sum()
        tot += len(ids)
    
    print("PAD analysis:")
    print(f"n_pad: {n_pad}")
    print(f"tot:   {tot}")
    print(f"p:     {n_pad/tot*100: .2f}% \n")


# ╭───────────────────────────────────────────────────────────────────────────╮
# │                          Configuration                                    │
# ╰───────────────────────────────────────────────────────────────────────────╯

DEFAULT_CONFIG = os.path.join("configs", "config.yaml")

def load_config(argv=None):
    """
    (config file, config): the YAML file chosen with --config_file (its `mode`
    picks the model), with the key.sub=value arguments applied on top of it:

        python main.py --config_file configs/blockbert_k4.yaml
        python main.py --config_file configs/blockbert_k4.yaml training.resume=true
    """
    parser = argparse.ArgumentParser(
        description="Train and test the model a config file describes "
                    "(its mode: AR | DiT | BlockBERT).",
        epilog="key.sub=value arguments override the config file, "
               "e.g. training.max_epochs=2 block.k=8")
    parser.add_argument("-c", "--config_file", "-config_file", default=DEFAULT_CONFIG,
                        metavar="FILE", help="YAML config file (default: %(default)s)")
    accum_group = parser.add_mutually_exclusive_group()
    accum_group.add_argument("--grad_accum", "--grad-accum", dest="use_grad_accum",
                             action="store_true", default=None,
                             help="Enable gradient accumulation (uses training.accumulate_grad_batches)")
    accum_group.add_argument("--no_grad_accum", "--no-grad-accum", dest="use_grad_accum",
                             action="store_false",
                             help="Disable gradient accumulation (forces accumulate_grad_batches=1)")
    parser.add_argument("--accumulate_grad_batches", "--accumulate-grad-batches",
                        type=int, default=None, metavar="N",
                        help="Number of micro-batches per optimizer step (1 disables accumulation)")
    args, overrides = parser.parse_known_args(argv)

    not_overrides = [arg for arg in overrides if "=" not in arg]
    if not_overrides:
        parser.error(f"unrecognized arguments: {' '.join(not_overrides)} "
                     "(config overrides are written key.sub=value)")
    if not os.path.isfile(args.config_file):
        available = ", ".join(sorted(glob.glob(os.path.join("configs", "*.yaml"))))
        parser.error(f"no config file at {args.config_file} (available: {available})")

    config = OmegaConf.load(args.config_file)
    absent = object()
    for override in overrides:                                                  # a typo would add a new key that
        key = override.split("=", 1)[0]                                         # nothing reads
        if OmegaConf.select(config, key, default=absent) is absent:
            print(f"WARNING: {key} is not in {args.config_file}: check its spelling")

    merged = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
    if args.use_grad_accum is not None:
        merged.training.use_grad_accum = args.use_grad_accum
    if args.accumulate_grad_batches is not None:
        merged.training.accumulate_grad_batches = args.accumulate_grad_batches
        if args.use_grad_accum is None:
            merged.training.use_grad_accum = args.accumulate_grad_batches > 1

    return args.config_file, merged


def resolve_accumulate_grad_batches(training_cfg):
    """Return effective accumulate_grad_batches >= 1 from config.training.

    training.use_grad_accum:
      false -> always 1 (gradient accumulation disabled, e.g. on A100/H100)
      true (or omitted, for backwards compatibility with older configs) ->
        max(1, int(training.accumulate_grad_batches)) if set, else 1.
    """
    use_grad_accum = training_cfg.get("use_grad_accum", True)
    raw = training_cfg.get("accumulate_grad_batches", 1)
    if not use_grad_accum or raw in (None, False):
        return 1
    accum = int(raw)
    return accum if accum > 1 else 1


# ╭───────────────────────────────────────────────────────────────────────────╮
# │                          Resuming a run                                   │
# ╰───────────────────────────────────────────────────────────────────────────╯

def find_resume_checkpoint(resume, checkpoint_dir, config_file=DEFAULT_CONFIG):
    """
    The checkpoint training continues from, None for a new run.

    training.resume
      false   new run. Refused if <checkpoint_dir>/last.ckpt exists: that file
              is the resume point of an earlier run, and the new run would
              overwrite it
      true    continue the run saved in <checkpoint_dir>/last.ckpt
      <path>  continue the run saved in that checkpoint
    """
    last_ckpt = os.path.join(checkpoint_dir, "last.ckpt")
    if resume is True:
        path = last_ckpt
    elif resume:
        path = str(resume)
    elif os.path.exists(last_ckpt):
        raise FileExistsError(textwrap.dedent(f"""
            {last_ckpt} exists: an earlier run can be resumed from it, and a
            new run would overwrite it.
              - to continue that run: python main.py --config_file {config_file} training.resume=true
              - to start a new run:   move or delete {last_ckpt}, or write the
                                      new run elsewhere: training.checkpoint_dir=<folder>"""))
    else:
        return None

    if not os.path.isfile(path):
        raise FileNotFoundError(f"training.resume: there is no checkpoint at {path}")
    return path


# ╭───────────────────────────────────────────────────────────────────────────╮
# │                                   Main                                    │
# ╰───────────────────────────────────────────────────────────────────────────╯

TEST_PROMPTS = [
    "Can a dog fly?",
    "What is the capital of France?",
    "Explain gravity to a ten-year-old.",
    "Write a Python function that computes the Fibonacci sequence.",
    "Why is the sky blue?",
    "What should someone consider before changing jobs?",
    ]


def main(): 
    print('Main online\n')
    """
    Main training and evaluation pipeline.

    Steps
    -----
    1. Load configuration
    2. Load dataset
    3. Tokenize and preprocess
    4. Build dataloaders
    5. Initialize backbone (AR, BERT or DiT)
    6. Load pretrained weights or checkpoint
    7. Train (optional)
    8. Run qualitative generation examples
    """
    torch.set_float32_matmul_precision("high") # for CUDA

    # -------------------------------------------------------------------------
    # Configuration and runtime setup
    # -------------------------------------------------------------------------
    config_file, config = load_config()                                         # --config_file FILE key.sub=value ...
    mode = config.mode
    if mode not in ['AR', 'DiT', 'BlockBERT']:                                  # check if the mode is supported
        raise ValueError("ERROR: supported modes are 'AR', 'DiT' and 'BlockBERT', " + \
                         f"but '{mode}' was found.")

    inference_only = config.get("inference_only", False)                        # train only if set in the config
    checkpoint_dir = config.training.get("checkpoint_dir", "checkpoints")
    resume_path    = None if inference_only else find_resume_checkpoint(        # checked before the slow data
        config.training.get("resume", False), checkpoint_dir, config_file)      # loading
    accumulate_grad_batches = resolve_accumulate_grad_batches(config.training)
    eff_batch = config.backbone.B * accumulate_grad_batches
    accum_status = "enabled" if accumulate_grad_batches > 1 else "disabled"

    print(textwrap.dedent(f"""
    ======================================================
    Experiment
    ======================================================

    Config file        : {config_file}
    Mode               : {mode}
    Checkpoint         : {config.checkpoint}

    Context length     : {config.backbone.T}
    Embedding dim      : {config.backbone.C}
    Layers             : {config.backbone.N}
    Heads              : {config.backbone.H}

    Learning rate      : {config.training.learning_rate}
    Warmup             : {config.training.warmup_steps}
    Epochs             : {config.training.max_epochs}
    Batch size         : {config.backbone.B}
    Gradient accum.    : {accumulate_grad_batches} ({accum_status}, effective batch = {eff_batch})

    ======================================================
    """)
    )

    BACKBONES = {"AR": AR,  "BERT": BERT,      "DiT": DiT,       "BlockBERT": BERT}
    MODELS    = {"AR": GPT, "BERT": Diffusion, "DiT": Diffusion, "BlockBERT": BlockBERT}

    load_fn   = {"AR":        load_ModernBERTDecoder,
                 "BERT":      load_ModernBERT,
                 "DiT":       load_ModernBERT,
                 "BlockBERT": load_ModernBERT}

    cfg_workers = config.training.get("num_workers", None)
    n_processes = min(4, os.cpu_count() or 1) if cfg_workers is None else int(cfg_workers)
    device      = utils.utils.getDevice()
    caching_directory = config.caching_directory

    requested_precision = config.training.get("precision", "auto")
    precision_mode = precision.resolve_precision(device, requested_precision)   # bf16-mixed where native, else fp32
    print(f"Device: {device} | precision: {precision_mode} "
          f"(requested: {requested_precision})\n")

    tokenizer = AutoTokenizer.from_pretrained(
        "jhu-clsp/ettin-decoder-150m",
    )

    print(f"mask id: {tokenizer.mask_token_id}") # 50284
    print(f"eos  id: {tokenizer.eos_token_id}")  # 50282
    print(f"pad  id: {tokenizer.pad_token_id}")  # 50283

    # -------------------------------------------------------------------------
    # Dataset loading and train/validation split
    # -------------------------------------------------------------------------

    max_conversations = config.training.get("max_conversations", None)
    dataset_split_name = config.training.get("dataset_split", "train")
    raw_cache_root = caching_directory
    if max_conversations:                                                       # each subset has its own cache folder:
        caching_directory = os.path.join(                                       # the tokenized/grouped caches have
            caching_directory, f"smoltalk_first{max_conversations}/")           # fixed names, they must not be reused
    elif dataset_split_name == "train":                                         # across different subsets
        caching_directory = os.path.join(caching_directory, "smoltalk_full/")
    dataset = load_smoltalk(max_conversations,
                            os.path.join(caching_directory, "raw"),
                            cache_dir=raw_cache_root,
                            split=dataset_split_name)

    print("\n[DATASET SIZE]")
    print("Original conversations:", len(dataset))

    dataset_split = dataset.train_test_split(
        test_size=config.training.validation_fraction,
        seed=config.training.seed,
        shuffle=True,
    )

    train_dataset = dataset_split["train"]
    val_dataset = dataset_split["test"]

    print("Training conversations:", len(train_dataset))
    print("Validation conversations:", len(val_dataset))

    # -------------------------------------------------------------------------
    # Tokenization and sequence grouping
    # -------------------------------------------------------------------------

    answer_fill = OmegaConf.select(config, "diffusion.answer_fill", default="pad")
    data_manager = DataManagerQA(
        caching_directory,
        tokenizer,
        config.mode,
        n_processes,
        answer_fill=answer_fill,                                                # DiT: filler after the answer's EOS
    )

    tokenized = {}

    dict_names = {"train": train_dataset, "validation": val_dataset}
    for split_name, split in dict_names.items():
        tokenized[split_name] = data_manager.tokenize(
            split,
            split_name=split_name,
        )

    train_tokens = tokenized["train"]
    val_tokens   = tokenized["validation"]

    train_process_tokens = data_manager.group_texts(
            dataset = train_tokens,
            T       = config.backbone.T,
            T_ctx   = config.backbone.T_ctx,
            T_ans   = config.backbone.T_ans,
            split_name="train",
        )
    
    val_process_tokens = data_manager.group_texts(
            dataset = val_tokens,
            T       = config.backbone.T,
            T_ctx   = config.backbone.T_ctx,
            T_ans   = config.backbone.T_ans,
            split_name="validation",                                            # was "train": same cache file name as
        )                                                                       # the training set, so the train cache
                                                                                # was loaded back as validation data

    # -------------------------------------------------------------------------
    # Optional dataset subsets for debugging
    # -------------------------------------------------------------------------

    debug_subset_size = config.training.get(
        "debug_subset_size",
        None,
    )

    if debug_subset_size is not None:
        train_subset_size = min(
            debug_subset_size,
            len(train_process_tokens),
        )

        train_process_tokens = train_process_tokens.select(
            range(train_subset_size)
        )

    validation_subset_size = config.training.get(
        "validation_subset_size",
        None,
    )

    if validation_subset_size is not None:
        validation_subset_size = min(
            validation_subset_size,
            len(val_process_tokens),
        )

        val_process_tokens = val_process_tokens.select(
            range(validation_subset_size)
        )

    # -------------------------------------------------------------------------
    # Dataset integrity checks - for AR
    # -------------------------------------------------------------------------

    if mode == "AR":
        check_ar_targets(
            train_process_tokens,
            "TRAIN",
        )

        check_ar_targets(
            val_process_tokens,
            "VALIDATION",
        )

    train_process_tokens = train_process_tokens.with_format("torch")
    val_process_tokens = val_process_tokens.with_format("torch")

    # -------------------------------------------------------------------------
    # DataLoaders
    # -------------------------------------------------------------------------

    sampler_cls = samplers.RandomFaultTolerantSampler

    train_loader = data_manager.getTrainloader(
        train_process_tokens,
        config.backbone.B,
        sampler_cls,
    )

    val_loader = torch.utils.data.DataLoader(
        val_process_tokens,
        batch_size=config.backbone.B,
        num_workers=n_processes,
        pin_memory=True,
        shuffle=False,
        persistent_workers=n_processes > 0,
    )

    test.test_train_loader(train_loader)
    # test.print_example_train_loader(train_loader, tokenizer)

    # -------------------------------------------------------------------------
    # Defining backbone (the actual NN)
    # -------------------------------------------------------------------------

    backbone = BACKBONES[mode](
        V=len(data_manager.tokenizer),
        C=config.backbone.C,
        H=config.backbone.H,
        N=config.backbone.N,
    )

    translate_weights_dict = {
        "AR": translate_weights_decoder,
        "BERT": translate_weights_encoder,
        "DiT": translate_weights_encoder,
        "BlockBERT": translate_weights_encoder,
    }

    # test.test_model(backbone, tokenizer, mode)
    
    # -------------------------------------------------------------------------
    # Defining lightning model and loading weights
    # -------------------------------------------------------------------------
        
    print(f"\n{mode} parameters: {utils.utils.numberOfparameters(backbone)}")

    model_kwargs = {'backbone':      backbone,
                    'tokenizer':     data_manager.tokenizer,
                    'learning_rate': config.training.learning_rate,
                    'warmup_steps':  config.training.warmup_steps,
                    'precision':     precision_mode,
                    }

    if mode in ["BERT", "DiT"]:                                                 # Diffusion-specific configuration
        noise_name = config.diffusion.get("noise_schedule", "loglinear")        # for now wel is supported onlt loglinear
        noise = noise_schedule.get_noise(noise_name)

        corruption_type = config.diffusion.get("corruption_type","independent") # independent | position | moving_sigmoid
        pos_weighting = config.diffusion.get("position_loss_weighting", False)
        masking = masking_schedule.Masking(                                     # define the masking strategy
            T_ans                  =config.backbone.T_ans,
            noise                  =noise,
            corruption_type        =corruption_type,
            position_loss_weighting=pos_weighting,
            gamma                  =config.diffusion.get("position_gamma", None),
            k                      =config.diffusion.get("sigmoid_k", None)
        )

        model_kwargs.update({'masking_schedule': masking,
                             'T_ans':            config.backbone.T_ans})

    if mode == "BlockBERT":                                                     # BERT writing k answer tokens
        model_kwargs.update({'T_ans':      config.backbone.T_ans,               # per forward pass
                             'block_size': config.block.k})

    if resume_path:                                                             # weights, optimizer, counters and data
        model = MODELS[mode](**model_kwargs).to(device)                         # position come from resume_path in
                                                                                # trainer.fit (config.checkpoint unused)
    elif not config.checkpoint:
        hf_model = load_fn[mode]()                                              # load the hugging face model weights

        trasfer_weights(
            backbone,
            hf_model,
            translate_weights_dict[mode],
            run_validation=True,
            show_layers=False,
        )
        del hf_model                                                            # 0.6 GB of RAM otherwise held
        gc.collect()                                                            # for the whole run

        model = MODELS[mode](**model_kwargs).to(device)
    else:
        model = MODELS[mode].load_from_checkpoint(
            config.checkpoint,
            strict=False,
            **model_kwargs
        ).to(device)

    # -------------------------------------------------------------------------
    # Checkpoint configuration
    # -------------------------------------------------------------------------

    if resume_path:
        print(f"Resuming the run saved in: {resume_path}")
    elif config.checkpoint is not None:
        print(f"Loaded checkpoint from: {config.checkpoint}")

    print("\n\n")
    if hasattr(model, "noise"):
        print(
            f"Model noise device: "
            f"{model.noise.sigma_max.device}"
        )

    if mode in ["BERT", "DiT"]:
        corr = config.diffusion.corruption_type
        if corr == "moving_sigmoid" and config.diffusion.get("sigmoid_k") is not None:
            checkpoint_prefix = f"{mode}-{corr}-k{config.diffusion.sigmoid_k}"
        elif corr == "position" and config.diffusion.get("position_gamma") is not None:
            checkpoint_prefix = f"{mode}-{corr}-g{config.diffusion.position_gamma}"
        else:
            checkpoint_prefix = f"{mode}-{corr}"
    elif mode == "BlockBERT":
        checkpoint_prefix = f"{mode}-k{config.block.k}"
    else:
        checkpoint_prefix = mode

    checkpoint_callback = ModelCheckpoint(                                      # the 2 best by val_loss
        dirpath=checkpoint_dir,
        filename=(
            checkpoint_prefix
            + "-{epoch:02d}-{step}-{val_loss:.4f}"                              # several validations per epoch
        ),
        monitor="val_loss",
        save_top_k=2,
        mode="min",
    )

    last_ckpt = os.path.join(checkpoint_dir, "last.ckpt")
    resume_callback = LastCheckpoint(                                           # last.ckpt: the resume point
        dirpath=checkpoint_dir,                                                 # (training.resume=true), rewritten
        every_n_train_steps=config.training.get("last_every_n_steps", 200),    # every n optimizer steps, at the end,
    )                                                                           # after an error and on Ctrl-C

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------

    if not inference_only:
        print("\ntraining:")

        callbacks = [checkpoint_callback,
                     resume_callback,
                     TrainDataPosition(train_loader)]                           # sampler position + RNG in checkpoints
        if mode in ["BERT", "DiT", "BlockBERT"] and config.training.get("generation_monitor", True):
            callbacks.append(GenerationMonitor(                                 # EOS rate of sampled answers,
                tokenizer  =data_manager.tokenizer,                             # after every validation run
                prompts    =TEST_PROMPTS,
                val_dataset=val_process_tokens,
            ))

        val_check_interval = config.training.get("val_check_interval", None)
        limit_train_batches = config.training.limit_train_batches
        if isinstance(val_check_interval, int):
            total_batches = len(train_loader)
            if isinstance(limit_train_batches, int):
                eff_batches = min(total_batches, limit_train_batches)
            else:
                eff_batches = int(total_batches * float(limit_train_batches))
            if val_check_interval > eff_batches:
                print(f"WARNING: val_check_interval ({val_check_interval}) > training batches per epoch "
                      f"({eff_batches}); validating once per epoch instead.")
                val_check_interval = None

        trainer = L.Trainer(
            default_root_dir        =config.training.get("log_dir", None) or ".",
            max_epochs              =config.training.max_epochs,
            max_time                =config.training.get("max_time", None),    # "DD:HH:MM:SS", stops cleanly
            accelerator             =device,
            devices                 =1,
            precision               =precision_mode,
            enable_progress_bar     =True,
            limit_train_batches     =limit_train_batches,
            log_every_n_steps       =config.training.log_every_n_steps,
            accumulate_grad_batches =accumulate_grad_batches,
            callbacks               =callbacks,
            val_check_interval      =val_check_interval,
            limit_val_batches       =config.training.get(
                                        "limit_val_batches",
                                        1.0,
                                    ),
            gradient_clip_val       =1.0,
            gradient_clip_algorithm ="norm",
            plugins                 =[AtomicCheckpointIO()],                    # checkpoints written atomically,
        )                                                                       # without passing through RAM

        model.train()

        trainer.fit(
            model=model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=resume_path,                                              # None: a new run
        )

        if os.path.isfile(last_ckpt):                                           # written by resume_callback inside
            print(f"Final state in {last_ckpt}: python main.py --config_file "  # the loop (a save after fit() would
                  f"{config_file} training.resume=true continues from it "      # not resume into more epochs)
                  f"(e.g. with a larger training.max_time or max_epochs)")
        if device == "cuda":
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    # -------------------------------------------------------------------------
    # Qualitative generation test
    # -------------------------------------------------------------------------

    model.to(device)
    model.eval()
    print('\nModel testing:')

    for question in TEST_PROMPTS:
        text1 = f"User: {question}"
        text2 = "Assistant: "

        input1 = tokenizer(
            text1,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"]

        input2 = tokenizer(
            text2,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"]

        bos = torch.tensor([[tokenizer.bos_token_id]])
        eos = torch.tensor([[tokenizer.eos_token_id]])

        inputs = torch.cat([bos, input1, eos, input2], dim=-1).to(device)

        if mode == "AR":
            generated = model.generate(
                inputs,
                n_tokens=config.backbone.get("T_ans", 256),
                temperature=0.6,
            )

        else:  # DiT, BlockBERT (num_steps unused: T_ans / k forward passes)
            generated = model.generate(
                ids=inputs,
                ans_start_idx=None,                                             # It will assume that all input is a question
                num_steps=10,
                temperature=0.8,
            )

        answer = generated[0, inputs.shape[1]:]                                 # generated part only
        eos_positions = torch.argwhere(answer == tokenizer.eos_token_id).flatten()
        if len(eos_positions) > 0:
            answer = answer[:eos_positions[0]]                                  # the answer ends at the first EOS

        print("\nQUESTION:", question)
        print("\n")
        print(tokenizer.decode(
            answer,
            skip_special_tokens=True,
        ))

        print(f"\ngenerated shape: {generated[0].shape}")
        print(f"first EOS of the answer: "
              f"{eos_positions[0].item() if len(eos_positions) > 0 else 'none'} "
              f"(#EOS = {len(eos_positions)})")
        print("-"*80)


if __name__ == '__main__':
    main()

