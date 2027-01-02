import os
import time
import warnings

import lightning as L
import torch
from lightning.pytorch.callbacks import Checkpoint
from lightning.pytorch.plugins import TorchCheckpointIO


# ╭───────────────────────────────────────────────────────────────────────────╮
# │                        Generation monitor (DiT)                           │
# ╰───────────────────────────────────────────────────────────────────────────╯

class GenerationMonitor(L.Callback):
    """
    After every validation run, sample answers with the model's generate()
    (reverse diffusion for the DiT, block by block for BlockBERT) and measure
    whether they terminate with EOS.

    Two prompt sets are used:
      • the fixed test questions of main.py
      • validation contexts, split by their reference answer:
          - "fit":  the reference fits in the T_ans block (it HAS an EOS)
                    → the model should produce an EOS too
          - "long": the reference was truncated at T_ans (it has NO EOS)

    Logged metrics (CSV / TensorBoard logger):
        gen/eos_rate_prompts, gen/eos_rate_fit, gen/eos_rate_long,
        gen/len_fit, gen/ref_len_fit     (answer lengths up to the first EOS)
        gen/early_fit                    (stopped before half the reference)
    The decoded answers are appended to `generations.log` in the log dir.
    """

    def __init__(self, tokenizer, prompts, val_dataset, n_fit=6, n_long=3,
                 num_steps=64, temperature=0.8, max_chars=300):
        super().__init__()
        self.tokenizer   = tokenizer
        self.eos         = tokenizer.eos_token_id
        self.num_steps   = num_steps
        self.temperature = temperature
        self.max_chars   = max_chars

        self.prompts = [(q, self._prompt_ids(q)) for q in prompts]
        self.val_fit, self.val_long = self._select_val(val_dataset, n_fit, n_long)


    def _prompt_ids(self, question):
        tok = self.tokenizer
        q = tok(f"User: {question}", add_special_tokens=False)["input_ids"]
        a = tok("Assistant: ", add_special_tokens=False)["input_ids"]
        return torch.tensor([tok.bos_token_id] + q + [self.eos] + a)


    def _select_val(self, val_dataset, n_fit, n_long):
        fit, long = [], []
        for i in range(len(val_dataset)):
            if len(fit) >= n_fit and len(long) >= n_long:
                break
            sample = val_dataset[i]
            start  = int(sample["ans_start_idx"])
            labels = torch.as_tensor(sample["output_ids"])[start:]
            eos    = torch.nonzero(labels == self.eos).flatten()
            ctx    = torch.as_tensor(sample["input_ids"])[:start]
            if len(eos) > 0 and len(fit) < n_fit:
                fit.append((ctx, int(eos[0])))                                  # (context, reference length)
            elif len(eos) == 0 and len(long) < n_long:
                long.append((ctx, None))
        return fit, long


    @torch.no_grad()
    def _answer(self, pl_module, ids):
        """Generate one answer; returns (answer ids up to the first EOS, has_eos)."""
        ids = ids[None].to(pl_module.device)
        out = pl_module.generate(ids=ids, num_steps=self.num_steps,
                                 temperature=self.temperature)
        ans = out[0, ids.shape[1]:]
        eos = torch.nonzero(ans == self.eos).flatten()
        if len(eos) > 0:
            return ans[:eos[0]].cpu(), True
        return ans.cpu(), False


    def on_validation_epoch_end(self, trainer, pl_module):
        start_time = time.time()
        try:
            lines, metrics = self._run(trainer, pl_module)
        except Exception as e:                                                  # never kill a long run for a monitor
            lines, metrics = [f"[GenerationMonitor] failed: {type(e).__name__}: {e}"], {}
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        tag = "sanity check (before training)" if trainer.sanity_checking \
              else f"step {trainer.global_step}"
        header = (f"\n{'=' * 80}\n{time.strftime('%Y-%m-%d %H:%M:%S')}  {tag}  "
                  f"({time.time() - start_time:.0f}s)\n"
                  + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
        print(header)
        log_dir = trainer.log_dir or "."
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "generations.log"), "a") as f:
            f.write(header + "\n" + "\n".join(lines) + "\n")

        if not trainer.sanity_checking:
            for k, v in metrics.items():
                pl_module.log(k, v, on_step=False, on_epoch=True)


    def _run(self, trainer, pl_module):
        decode = lambda ids: self.tokenizer.decode(ids, skip_special_tokens=True)
        lines, metrics = [], {}

        hits = 0
        for question, ids in self.prompts:
            ans, has_eos = self._answer(pl_module, ids)
            hits += has_eos
            lines.append(f"[prompt | EOS={has_eos} | len={len(ans)}] {question}\n"
                         f"    → {decode(ans)[:self.max_chars]!r}")
        metrics["gen/eos_rate_prompts"] = hits / max(len(self.prompts), 1)

        hits, gen_len, ref_len, early = 0, 0, 0, 0
        for ctx, ref in self.val_fit:
            ans, has_eos = self._answer(pl_module, ctx)
            hits, gen_len, ref_len = hits + has_eos, gen_len + len(ans), ref_len + ref
            early += has_eos and len(ans) < ref / 2
            lines.append(f"[val-fit | EOS={has_eos} | len={len(ans)} ref_len={ref}] "
                         f"...{decode(ctx[-40:])!r}\n    → {decode(ans)[:self.max_chars]!r}")
        n = max(len(self.val_fit), 1)
        metrics["gen/eos_rate_fit"] = hits / n
        metrics["gen/len_fit"]      = gen_len / n
        metrics["gen/ref_len_fit"]  = ref_len / n
        metrics["gen/early_fit"]    = early / n

        hits = 0
        for ctx, _ in self.val_long:
            ans, has_eos = self._answer(pl_module, ctx)
            hits += has_eos
            lines.append(f"[val-long | EOS={has_eos} | len={len(ans)}] "
                         f"...{decode(ctx[-40:])!r}\n    → {decode(ans)[:self.max_chars]!r}")
        metrics["gen/eos_rate_long"] = hits / max(len(self.val_long), 1)
        return lines, metrics



# ╭───────────────────────────────────────────────────────────────────────────╮
# │                 Resuming inside an epoch (train data)                     │
# ╰───────────────────────────────────────────────────────────────────────────╯

class AtomicCheckpointIO(TorchCheckpointIO):
    """
    Checkpoint writer of the Trainer (plugins=[AtomicCheckpointIO()]), used by
    every checkpoint (top-k and last.ckpt): the checkpoint is streamed to
    <path>.tmp, in the same folder, and renamed to <path> once it is complete
    and on disk. A crash, Ctrl-C or a full disk during the write leaves the
    previous <path> intact.

    Lightning's own writer serializes the whole checkpoint in RAM, writes it to
    a temporary file of the system temp folder and moves it to <path>. In WSL
    the temp folder /tmp is a tmpfs (RAM): the move is then a copy, so a crash
    during it leaves a truncated checkpoint, and the 1.8 GB DiT checkpoint
    went through RAM several times (available RAM fell by about 3.5 GB at
    every write, down to 0.9 GB).

    Once on disk, the file is also dropped from the page cache: in WSL the
    cache of the Linux VM is RAM taken from Windows (it is not given back), and
    1.8 GB every 200 steps would keep it full for the whole run.
    """

    def save_checkpoint(self, checkpoint, path, storage_options=None):
        path = str(path)
        if "://" in path:                                                       # remote file system (s3:// ...):
            return super().save_checkpoint(checkpoint, path, storage_options)   # Lightning's writer
        if storage_options is not None:
            raise TypeError("AtomicCheckpointIO does not support storage_options")

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                torch.save(checkpoint, f)                                       # streamed, tensor by tensor
                f.flush()
                try:
                    os.fsync(f.fileno())                                        # on disk before the rename
                except OSError:
                    pass                                                        # some FUSE mounts (e.g. Drive) skip fsync
                if hasattr(os, "posix_fadvise"):                                # its pages are clean now: free
                    try:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)  # them (Linux, macOS has none)
                    except OSError:
                        pass                                                    # unsupported on some FUSE mounts (Colab Drive)
            os.replace(tmp, path)                                               # atomic (same file system)
        except BaseException:                                                   # also Ctrl-C during the write
            if os.path.exists(tmp):
                os.remove(tmp)
            raise



class LastCheckpoint(Checkpoint):
    """
    Writes <dirpath>/last.ckpt, the point training.resume=true continues from:
      - every n optimizer steps
      - when training ends: last batch of the last epoch, max_time
        (trainer.should_stop), max_steps
      - after a Python error and on Ctrl-C (Lightning calls on_exception
        before it exits)
    Each write replaces the previous file; with AtomicCheckpointIO as the
    Trainer's checkpoint writer the replacement is atomic (a crash while
    writing keeps the previous file).
    As a Checkpoint subclass, Lightning runs it after the other callbacks
    (the max_time Timer sets should_stop before it looks).

    Every write happens inside the training loop, where Lightning's progress
    counters resume correctly: a checkpoint written after fit() has returned
    does not resume into more epochs (Lightning counts the new epoch as
    already done). A write that falls on a batch followed by a validation run
    waits for the end of that validation: a run resumed from a checkpoint
    written at the end of such a batch skips the validation (Lightning counts
    it as done), losing its val_loss and its random draws.
    """

    def __init__(self, dirpath, every_n_train_steps, save_on_exception=True):
        super().__init__()
        self.path              = os.path.join(dirpath, "last.ckpt")
        self.every             = every_n_train_steps
        self.save_on_exception = save_on_exception
        self.saved_step        = None                                           # global_step of the last write
        self.after_validation  = False                                          # a write waits for the validation


    def on_train_start(self, trainer, pl_module):
        self.saved_step = trainer.global_step                                   # no write at step 0, nor again
                                                                                # right after a resume

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == self.saved_step:                                             # micro-batches of the same step
            return
        if step % self.every != 0 and not self._training_ends(trainer):
            return
        if self._validation_follows(trainer):
            self.after_validation = True
        else:
            self._save(trainer)


    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or self.saved_step is None:
            return
        if self.after_validation or (trainer.should_stop                        # a stop decided during validation
                                     and trainer.global_step != self.saved_step):  # (e.g. early stopping)
            self._save(trainer)


    def on_exception(self, trainer, pl_module, exception):
        if (self.save_on_exception and self.saved_step is not None
                and not trainer.sanity_checking and trainer.global_step != self.saved_step):
            self._save(trainer)
            print(f"\n{type(exception).__name__} during training: state saved to {self.path}, "
                  f"continue with training.resume=true")


    def _save(self, trainer):
        trainer.save_checkpoint(self.path)
        self.saved_step       = trainer.global_step
        self.after_validation = False


    @staticmethod
    def _training_ends(trainer):
        last_epoch = (trainer.max_epochs not in (None, -1)
                      and trainer.current_epoch + 1 >= trainer.max_epochs
                      and trainer.fit_loop.epoch_loop.batch_progress.is_last_batch)
        max_steps  = trainer.max_steps != -1 and trainer.global_step >= trainer.max_steps
        return trainer.should_stop or last_epoch or max_steps


    @staticmethod
    def _validation_follows(trainer):
        try:                                                                    # private Lightning API (2.6): if it
            loop = trainer.fit_loop                                             # changes, the write stays at the
            return bool(loop.epoch_loop._should_check_val_fx(loop._data_fetcher))  # batch end
        except Exception:
            return False



class TrainDataPosition(L.Callback):
    """
    Lets trainer.fit(ckpt_path=...) continue an interrupted epoch with the
    samples it had not used yet, and with the same random numbers.

    Lightning restores the weights, the optimizer, the LR scheduler and the
    step/batch counters, then runs only the batches left in the epoch. It does
    not know the order of the samples, though: it starts a new iterator over
    the train loader, so without this callback the remaining batches would
    come from the start of a new random order (some samples twice, others
    never).

    Saved in every checkpoint, under checkpoint["train_data_position"]:
      random_state  sampler RNG state at the start of the epoch (the epoch's
                    permutation is drawn again from it)
      counter       samples the training loop has used in this epoch =
                    batches processed x batch size. Not the sampler's own
                    counter: the DataLoader workers prefetch, it runs ahead.
      num_samples,  checked on resume: another data subset or batch size
      batch_size    would make the position meaningless
      torch_rng,    global RNG states (noise levels, masked positions),
      cuda_rng      which Lightning does not save. A checkpoint written in
                    the middle of a batch (error, Ctrl-C) has the states of
                    the batch's start: the batch is redone with its own noise
    A checkpoint written at the end of an epoch's last batch points to the
    start of the next epoch (its RNG state, counter 0).

    The sampler is restored in on_load_checkpoint, which Lightning calls
    before it iterates the train loader. The RNG states are restored at the
    first training batch: Lightning's resume steps draw random numbers in
    between (a new validation iterator draws its seed).
    """

    KEY = "train_data_position"

    def __init__(self, train_loader):
        super().__init__()
        self.sampler    = train_loader.sampler
        self.batch_size = train_loader.batch_size
        self.batch_start_rng = None                                             # RNG at the start of the current batch
        self.resume_rng      = None                                             # RNG to set at the first resumed batch
        if not hasattr(self.sampler, "load_state_dict"):
            raise TypeError(f"{type(self.sampler).__name__} cannot restore its position: "
                            "use data_processing.samplers.RandomFaultTolerantSampler")


    @staticmethod
    def _rng_states():
        return {"torch_rng": torch.get_rng_state(),
                "cuda_rng":  torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self.resume_rng is not None:                                         # first batch after a resume
            torch_rng = self.resume_rng["torch_rng"]
            if torch_rng is not None:
                torch.set_rng_state(torch_rng.cpu().to(torch.uint8))
            cuda_rng = self.resume_rng["cuda_rng"]
            if cuda_rng and torch.cuda.is_available() and len(cuda_rng) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in cuda_rng])
            self.resume_rng = None
        self.batch_start_rng = self._rng_states()                               # a few KB, no GPU sync


    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        progress = trainer.fit_loop.epoch_loop.batch_progress.current
        if (progress.processed >= trainer.num_training_batches                  # written at the end of the epoch's
                and progress.completed < progress.processed):                   # last batch: the resumed run starts
            random_state, counter = self.sampler.generator.get_state(), 0       # the next epoch on its first iterator
        else:                                                                   # (the permutation already moved the
            random_state = self.sampler.state_dict()["random_state"]           # RNG to that epoch's start)
            counter      = progress.processed * self.batch_size                 # other saves at an epoch's end (after
                                                                                # its validation, after fit): Lightning
                                                                                # first iterates the finished epoch
                                                                                # (nothing left), then a new one

        rng = self._rng_states()
        if progress.ready > progress.processed and self.batch_start_rng:        # saved during a batch: it will be
            rng = self.batch_start_rng                                          # redone, from its start

        checkpoint[self.KEY] = {
            "random_state": random_state,
            "counter":      counter,
            "num_samples":  len(self.sampler.data_source),
            "batch_size":   self.batch_size,
            **rng,
        }


    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        state = checkpoint.get(self.KEY)
        if state is None:
            warnings.warn("The checkpoint has no train data position (it was written before "
                          "TrainDataPosition existed): the rest of the epoch uses a new random order.")
            return

        num_samples = len(self.sampler.data_source)
        if (state["num_samples"], state["batch_size"]) != (num_samples, self.batch_size):
            raise ValueError(
                f"The checkpoint was trained on {state['num_samples']} samples in batches of "
                f"{state['batch_size']}, this run has {num_samples} in batches of {self.batch_size}. "
                "Resume with the data settings of the interrupted run (max_conversations, "
                "debug_subset_size, validation_fraction, seed, T, T_ctx, T_ans, B).")

        self.sampler.load_state_dict({"random_state": state["random_state"],
                                      "counter":      state["counter"]})
        self.resume_rng = {"torch_rng": state["torch_rng"], "cuda_rng": state["cuda_rng"]}

        warnings.filterwarnings("ignore",                                       # Lightning cannot see that the loader
            message="You're resuming from a checkpoint that ended before the epoch ended")  # is resumable now
        print(f"[resume] step {checkpoint['global_step']}, epoch {checkpoint['epoch']}: "
              f"{state['counter']} of the {num_samples} training samples of this epoch "
              f"already used, the next batches continue the same order")
