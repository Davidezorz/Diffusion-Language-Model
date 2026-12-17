import lightning as L
import torch
import torch.nn.functional as F
import torchmetrics
import transformers

import utils.precision as precision
from diffusion_lightning import BPD, NLL, Loss, Perplexity, _sample_categorical


"""
╭ CONVENTIONS ───────────────────────────────────────────────────────────────────╮
│ ├─• B        ▶ batch size                                                      │
│ ├─• L        ▶ length of a sample: context window T_ctx + answer block T_ans   │
│ ├─• T_ans    ▶ number of answer slots                                          │
│ ├─• k        ▶ block size: answer tokens written by one forward pass           │
│ ├─• n        ▶ number of blocks of an answer, T_ans / k                        │
│ ├─• C        ▶ embedding dimension of each token                               │
│ ╰─• V        ▶ vocabulary size                                                 │
╰────────────────────────────────────────────────────────────────────────────────╯
"""

CTX, CLEAN, MASKED, HIDDEN = 0, 1, 2, 3                                         # token kinds of block_causal_mask


def block_causal_mask(kind, block):
    """
    Attention mask (B 1 T T bool, True = the query of row i may attend to the
    key of column j) of a sequence whose tokens (kind: B T) are
        CTX     the context (prompt): sees the context only, in both directions
        CLEAN   a known answer token of block c: sees the context and the
                CLEAN tokens of blocks <= c
        MASKED  a [MASK] slot of block b: sees the context, the CLEAN tokens of
                blocks < b and the MASKED slots of block b
        HIDDEN  padding, slots not written yet: seen by no token
    block (B T) is the answer block of the CLEAN and MASKED tokens. Every token
    also sees itself, so no row is empty. Among the answer tokens this is the
    mask of BD3-LM (Arriola et al., 2025): block diagonal among the [MASK]
    blocks, offset block causal from them to the clean blocks, block causal
    among the clean blocks.
    """
    B, T = kind.shape
    never = T                                                                   # above every block index
    seen_from = torch.where(kind == CTX, -1,                                    # as a key: the lowest query level
                torch.where(kind == CLEAN, block, never))                       # that sees it
    level = torch.where(kind == CTX, -1,                                        # as a query: it sees the keys
            torch.where(kind == CLEAN, block,                                   # with seen_from <= level
            torch.where(kind == MASKED, block - 1, -2)))
    mask = seen_from[:, None, :] <= level[:, :, None]                           # B T T

    masked = kind == MASKED
    same_block = block[:, :, None] == block[:, None, :]
    mask |= masked[:, :, None] & masked[:, None, :] & same_block                # the slots of its own block
    mask |= torch.eye(T, dtype=torch.bool, device=kind.device)                  # itself
    return mask[:, None]                                                        # B 1 T T



# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬
# ╭──────────────────────────────────────────────────────────────────────────────╮
# │                                  BlockBERT                                   │
# ╰──────────────────────────────────────────────────────────────────────────────╯
# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬

class BlockBERT(L.LightningModule):
    """
    A BERT that writes the answer k tokens at a time, left to right (block
    autoregressive, "a BERT that predicts the next k tokens"):

        p(answer | context) = Π_b Π_{i in block b} p(x_i | context, blocks < b)

    Generation: the next k answer slots are [MASK]; one forward pass of the
    encoder over [context | answer so far | k x MASK] predicts all of them,
    every slot is sampled on its own, and the next block follows, until a
    block holds the end of the answer (EOS, or the PAD filler): T_ans / k
    forward passes at most. k = 1 is an autoregressive model, k = T_ans a
    BERT that writes the whole answer in one pass.

    Training follows Block Diffusion (BD3-LM, Arriola et al., ICLR 2025) with
    every slot of a block masked (t = 1: one denoising step per block), which
    is the semi-autoregressive decoder of SAT (Wang et al., EMNLP 2018) with
    [MASK] inputs. All the blocks of a sample are trained in one forward pass:

        [ context | answer, every slot [MASK] | padding ] [ answer, blocks 0..n-2 ]

    with the attention mask of `block_causal_mask`: the [MASK] slots of block b
    see the context, the clean copy of the blocks < b and their own block; the
    clean copy keeps the (rotary) positions of the answer slots. Every block is
    predicted from exactly what generation shows the model at that block: the
    log-probabilities of training and generation are the same. The loss covers
    every answer slot (the answer, its EOS and the PAD filler after it), as for
    the DiT; val/content_nll (answer tokens up to the first EOS) is the exact
    NLL of the answers under this model.

    The backbone is models.BERT (the encoder the DiT starts from, without time
    conditioning); only the [MASK] slots go through its output layer.
    """

    def __init__(self,
                 backbone,
                 tokenizer:     transformers.PreTrainedTokenizer,
                 T_ans:         int,
                 block_size:    int   = 16,                                     # k
                 learning_rate: float = 5e-5,
                 warmup_steps:  int   = 1000,
                 precision:     str   = "32-true",                              # Lightning precision string, also
                ):                                                              # used for sampling
        super().__init__()
        if T_ans % block_size != 0:
            raise ValueError(f"T_ans ({T_ans}) must be a multiple of the block "
                             f"size k ({block_size})")
        self.backbone           = backbone
        self.tokenizer          = tokenizer
        self.T_ans              = T_ans
        self.k                  = block_size
        self.n_blocks           = T_ans // block_size
        self.mask_index         = tokenizer.mask_token_id
        self.eos_index          = tokenizer.eos_token_id
        self.pad_index          = tokenizer.pad_token_id
        self.lr                 = learning_rate
        self.warmup_steps       = warmup_steps
        self.autocast_precision = precision

        self.IGNORE_IDX   = -100
        self.neg_infinity = -1000000.0

        metrics = torchmetrics.MetricCollection({                               # ◀┬ the metrics of Diffusion
            'nll': NLL(),                                                       #  │
            'bpd': BPD(),                                                       #  │
            'ppl': Perplexity(),                                                #  │
        })                                                                      #  │
        metrics.set_dtype(torch.float32)                                        #  │
        self.train_metrics = metrics.clone(prefix='train/')                     #  │
        self.valid_metrics = metrics.clone(prefix='val/')                       #  ╯

        self.valid_content_nll = NLL()                                          # ◀┬ NLL on the answer tokens only
        self.valid_content_nll.set_dtype(torch.float32)                         #  ╰ (up to the first EOS, no filler)


    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(                                          # as Diffusion
            self.backbone.parameters(),
            lr    = self.lr,
            betas =(0.9, 0.999),
            eps   = 1e-8,
            weight_decay = 0)

        scheduler = transformers.get_constant_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=self.warmup_steps
        )

        scheduler_dict = {
            'scheduler': scheduler,
            'interval': 'step',
            'monitor': 'val/loss',
            'name': 'trainer/lr',
        }
        return [optimizer], [scheduler_dict]


    def training_step(self, batch, batch_idx):
        losses, _ = self._loss(batch)

        self.train_metrics.update(losses.nlls, losses.token_mask)
        self.log_dict(self.train_metrics, on_step=False, on_epoch=True,
                      sync_dist=True)
        self.log("trainer/loss", losses.loss.item(), on_step=True,
                 on_epoch=False, sync_dist=True)
        return losses.loss


    def validation_step(self, batch, batch_idx):
        losses, targets = self._loss(batch)

        self.valid_metrics.update(losses.nlls, losses.token_mask)
        self.log_dict(self.valid_metrics, on_step=False, on_epoch=True,
                      sync_dist=True)

        content_mask = self._content_mask(targets, losses.token_mask)
        self.valid_content_nll.update(losses.nlls, content_mask)
        self.log("val/content_nll", self.valid_content_nll, on_step=False,
                 on_epoch=True, sync_dist=True)

        self.log("val_loss", losses.loss, on_step=False, on_epoch=True,
                 prog_bar=True, logger=True, sync_dist=True)
        return losses.loss


    def _loss(self, batch):
        """Cross entropy of every answer slot; (Loss, targets), both B T_ans."""
        input_ids, output_ids = batch["input_ids"], batch["output_ids"]
        attention_mask = batch.get("attention_mask")
        ans_start_idx  = self._answer_start(batch.get("ans_start_idx"), input_ids)

        cols      = self._answer_columns(ans_start_idx)                         # B T_ans
        targets   = output_ids.gather(1, cols)                                  # answer, EOS, filler
        loss_mask = targets != self.IGNORE_IDX
        if attention_mask is not None:
            loss_mask = loss_mask & attention_mask.gather(1, cols).bool()

        logits = self.answer_logits(input_ids, ans_start_idx, attention_mask)   # B T_ans V
        with precision.fp32_region(logits.device.type):
            nll = F.cross_entropy(logits.flatten(0, 1),
                                  targets.clamp_min(0).flatten(),              # IGNORE -> any id, masked below
                                  reduction='none').view_as(targets)

        nlls = nll * loss_mask
        loss = nlls.sum() / loss_mask.sum().clamp_min(1)
        return Loss(loss=loss, nlls=nlls, token_mask=loss_mask), targets


    def _content_mask(self, targets, loss_mask):
        """Answer slots up to and including the first EOS: the loss slots
        without the filler after it (as Diffusion._content_mask)."""
        is_eos = (targets == self.eos_index) & loss_mask
        after_first_eos = (is_eos.cumsum(dim=-1) - is_eos.long()) > 0
        return loss_mask & ~after_first_eos


    def answer_logits(self, input_ids, ans_start_idx, attention_mask=None):
        """
        Logits (B T_ans V, fp32, [MASK] excluded) of every answer slot given
        the context and the answer blocks before its block, for all the blocks
        in one forward pass (layout in the class docstring).
        """
        B = input_ids.shape[0]
        k, T_ans, device = self.k, self.T_ans, input_ids.device
        slot = torch.arange(T_ans, device=device)
        cols = ans_start_idx[:, None] + slot                                    # B T_ans, answer columns

        L = int(cols[:, -1].max()) + 1                                          # the columns after every answer
        ids = input_ids[:, :L]                                                  # are padding: dropped
        answer = ids.gather(1, cols)                                            # B T_ans, clean answer
        n_clean = T_ans - k                                                     # the last block is never seen
        x = torch.cat([ids.scatter(1, cols, self.mask_index),                   # answer slots -> [MASK]
                       answer[:, :n_clean]], dim=1)                             # + clean copy, B (L + n_clean)

        column = torch.arange(L, device=device).expand(B, -1)                   # B L
        rel = column - ans_start_idx[:, None]                                   # answer slot (< 0: context)
        kind = torch.where(rel < 0, CTX, torch.where(rel < T_ans, MASKED, HIDDEN))
        if attention_mask is not None:
            kind = torch.where(attention_mask[:, :L].bool(), kind, HIDDEN)
        kind  = torch.cat([kind, torch.full((B, n_clean), CLEAN, device=device)], dim=1)
        block = torch.cat([rel.clamp_min(0) // k,
                           (slot[:n_clean] // k).expand(B, -1)], dim=1)
        positions = torch.cat([column, cols[:, :n_clean]], dim=1)               # the copy keeps its positions

        h = self._hidden(x, positions, block_causal_mask(kind, block))          # B (L + n_clean) C
        h = h.gather(1, cols[..., None].expand(-1, -1, h.shape[-1]))            # the [MASK] slots, B T_ans C
        return self._head(h)


    def _hidden(self, x, positions, attn_mask):
        with precision.autocast(x.device.type, self.autocast_precision):         # low precision backbone; during fit
            return self.backbone.last_hidden(x, positions=positions,             # Lightning already opened the same
                                             attn_mask=attn_mask)                # region, this one covers sampling


    def _head(self, h):
        """Output layer on the hidden states h (B S C): logits (B S V) in fp32,
        with p([MASK]) = 0."""
        device_type = h.device.type
        with precision.autocast(device_type, self.autocast_precision):
            logits = self.backbone.output(h)
        with precision.fp32_region(device_type):
            logits = logits.float()
            logits[..., self.mask_index] += self.neg_infinity
        return logits


    def _answer_start(self, ans_start_idx, input_ids):
        if ans_start_idx is None:                                               # the answer block ends the sample
            B, L = input_ids.shape
            return torch.full((B,), L - self.T_ans, dtype=torch.long,
                              device=input_ids.device)
        return ans_start_idx.long()


    def _answer_columns(self, ans_start_idx):
        return ans_start_idx[:, None] + torch.arange(self.T_ans,                # B T_ans
                                                     device=ans_start_idx.device)


    # ╭ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ╮
    # ╰ ─ sampling  ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ╯
    @torch.no_grad()
    def generate(self, ids, ans_start_idx=None, num_steps=None, temperature=1.0,
                 yield_step=False, **unused):
        """
        Write the answers to the prompts ids (B T_prompt), block by block.

        Same interface as Diffusion.generate (GenerationMonitor, main.py, the
        chat): num_steps and the diffusion-only arguments (eps, stop_rule,
        evaluation_elements) are ignored, the number of forward passes is
        T_ans / k at most. temperature <= 0: greedy (argmax).

        Returns (B, T_prompt + T_ans): the prompt and the answer, which ends at
        its first EOS (a PAD filler token ends it too, and becomes the EOS);
        the answer slots after it are PAD. yield_step=True: an iterator over
        the sequence after every block (the slots not written yet are
        [MASK]), then the final one.
        """
        steps = self._generate_blocks(ids, ans_start_idx, temperature)
        if yield_step:
            return steps

        x = None                                                                # no `yield` here: the function
        for x in steps:                                                         # must return a tensor
            pass
        return x


    @torch.no_grad()
    def _generate_blocks(self, ids, ans_start_idx, temperature):
        B, T_prompt = ids.shape
        k, device = self.k, ids.device
        if ans_start_idx is None:
            ans_start_idx = torch.full((B,), T_prompt, dtype=torch.long, device=device)
        cols = self._answer_columns(ans_start_idx)                              # B T_ans

        x = torch.full((B, T_prompt + self.T_ans), self.pad_index,
                       dtype=torch.long, device=device)
        x[:, :T_prompt] = ids
        x.scatter_(1, cols, self.mask_index)                                    # every answer slot [MASK]
        ended = torch.zeros(B, dtype=torch.bool, device=device)

        for b in range(self.n_blocks):
            block_cols = cols[:, b * k:(b + 1) * k]                             # B k, the slots of block b
            logits = self._block_logits(x, ans_start_idx, b)                    # B k V
            tokens = self._sample(logits, temperature)
            x.scatter_(1, block_cols, tokens)

            ended |= ((tokens == self.eos_index) | (tokens == self.pad_index)).any(dim=-1)
            yield x.clone()
            if ended.all():                                                     # every answer has its end
                break

        yield self._close_answers(x, cols)


    def _block_logits(self, x, ans_start_idx, b):
        """
        Logits (B k V, fp32, [MASK] excluded) of the slots of block b, in one
        forward pass over x (B T): the context, then the answer from
        ans_start_idx, written up to block b. The slots of block b are fed as
        [MASK]; the later slots are not seen (whatever they hold).
        """
        B = x.shape[0]
        k = self.k
        end = int(ans_start_idx.max()) + (b + 1) * k                            # the later columns: left out
        rel = torch.arange(end, device=x.device)[None, :] \
              - ans_start_idx[:, None]                                          # B end, answer slot (< 0: context)
        kind = torch.where(rel < 0, CTX,
               torch.where(rel < b * k, CLEAN,
               torch.where(rel < (b + 1) * k, MASKED, HIDDEN)))

        block_cols = ans_start_idx[:, None] + b * k \
                     + torch.arange(k, device=x.device)                         # B k
        x = x[:, :end].scatter(1, block_cols, self.mask_index)
        h = self._hidden(x, None,                                               # positions = columns
                         block_causal_mask(kind, rel.clamp_min(0) // k))
        h = h.gather(1, block_cols[..., None].expand(-1, -1, h.shape[-1]))      # B k C
        return self._head(h)


    def _sample(self, logits, temperature):
        if temperature <= 0:
            return logits.argmax(dim=-1)
        probs = torch.softmax(logits / temperature, dim=-1)
        return _sample_categorical(probs, probs.device)


    def _close_answers(self, x, cols):
        """The answer ends at its first stop token: EOS, or PAD (the filler,
        "the answer is already over"), which becomes the EOS. The slots after
        it become PAD, with the [MASK] slots of the blocks not written."""
        ans  = x.gather(1, cols)
        stop = (ans == self.eos_index) | (ans == self.pad_index) | (ans == self.mask_index)
        after = (stop.long().cumsum(dim=-1) - stop.long()) > 0                  # a stop token before it
        ans = torch.where(after, self.pad_index,
              torch.where(stop, self.eos_index, ans))
        return x.scatter(1, cols, ans)
