import torch
import functools
import os

import datasets



# ╭───────────────────────────────────────────────────────────────────────────╮
# │                      Preprocessing for pretraining                        │
# ╰───────────────────────────────────────────────────────────────────────────╯


class DataManagerPreTrain():
    def __init__(self, caching_directory, tokenizer, n_processes: int = 1):
        n_processes = max(0, int(n_processes))
        if n_processes <= 1:
            print(f'using {n_processes} dataloader workers (map num_proc={max(1, n_processes)})')

        self.caching_directory = caching_directory
        self.tokenizer = tokenizer
        self.EOS = self.tokenizer.encode(self.tokenizer.eos_token, 
                                         add_special_tokens=False)[0]
        self.BOS = self.tokenizer.encode(self.tokenizer.bos_token, 
                                         add_special_tokens=False)[0]
        self.n_processes = n_processes
        self.map_proc = max(1, n_processes)

        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({'pad_token': '<PAD>'})

        if self.tokenizer.mask_token is None:
            self.tokenizer.add_special_tokens({'mask_token': '<MASK>'})
            
        self.vocab_size = len(self.tokenizer)


    def _tokenize(self, dataset):
        tokens = self.tokenizer(
            dataset["text"],
            add_special_tokens=False,
            padding=False,                                                      # leave unpadded; pad in DataLoader later
            truncation=False,                                                   # truncation will happen in grouping
            return_attention_mask=False,
            return_token_type_ids=False
        )        
        return tokens
    

    def tokenize(self, dataset):
        cache_file = os.path.join(self.caching_directory + 'tokenized/', 
                                  "tokenized_data.arrow")

        tokenized_dataset = dataset.map(
            self._tokenize,
            batched=True,
            num_proc=self.map_proc,
            remove_columns=["text"],
            desc="Tokenizing",
            load_from_cache_file=False,
            cache_file_name=cache_file 
        )
        return tokenized_dataset


    def _group_texts(self, dataset, T):
        input_blocks  = []
        attn_masks    = []
        output_blocks = []

        for ids in dataset['input_ids']:
            ids = [self.BOS] + ids + [self.EOS]                                 # concatenate 'start' and 'end' tokens
            total_length = ((len(ids)-1)// T) * T                               # Compute the number of tokens in batch
            
            for i in range(0, total_length, T):                                 # Split into blocks of size T
                input_blocks.append( ids[i   :i+T])
                output_blocks.append(ids[i+1 :i+T+1])
                attn_masks.append(torch.ones(T))

            length = len(ids[total_length:])                                    # manage the last incompelte block
            if length > 0:
                PADs = [self.tokenizer.pad_token_id] * (T-length) 
                in_block  = ids[total_length:  ] + PADs
                out_block = ids[total_length+1:] + PADs + \
                            [self.tokenizer.pad_token_id]
                mask = torch.zeros(T)
                mask[:length] = 1

                input_blocks.append(in_block)
                attn_masks.append(mask)
                output_blocks.append(out_block)

        return {'input_ids':        input_blocks, 
                'attention_mask':   attn_masks,
                'output_ids':       output_blocks}


    def group_texts(self, dataset, T):
        group_texts = functools.partial(self._group_texts, T=T) 

        cache_file = os.path.join(self.caching_directory + 'grouped/',
                                  f"grouped_data_T{T}.arrow")

        chunked_dataset = dataset.map(
            group_texts,
            batched=True,
            num_proc=self.map_proc,
            load_from_cache_file=False,
            cache_file_name=cache_file, 
            desc='Grouping'
        )
        return chunked_dataset
    

    def getTrainloader(self, data, B, sampler_cls=None):
        shuffle = True if sampler_cls is None else False
        sampler = None if sampler_cls is None else sampler_cls(data) 

        train_loader = torch.utils.data.DataLoader(
            data,
            batch_size=B,
            num_workers=self.n_processes,
            pin_memory=True,
            shuffle=shuffle,
            sampler=sampler,
            persistent_workers=self.n_processes > 0)
        
        train_loader.tokenizer = self.tokenizer
        return train_loader





# ╭───────────────────────────────────────────────────────────────────────────╮
# │                  Preprocessing for question answer task                   │
# ╰───────────────────────────────────────────────────────────────────────────╯

import torch
import functools
import os

class DataManagerQA(DataManagerPreTrain):

    def __init__(self, caching_directory, tokenizer, 
                 mode: str ='AR', n_processes: int = 1, answer_fill: str = 'pad'):
        super().__init__(caching_directory, tokenizer, n_processes)
        if answer_fill not in ('pad', 'eos'):
            raise ValueError(f"answer_fill must be 'pad' or 'eos', got {answer_fill!r}")
        self.answer_fill = answer_fill                                          # DiT: filler after the answer's EOS
        group_fn_dict = {'AR':        self.group_texts_ar,
                         'BERT':      self.group_texts_dit,
                         'DiT':       self.group_texts_dit,
                         'BlockBERT': self.group_texts_dit,                     # same layout (and cache files)
}
        self.group_texts = group_fn_dict[mode]


    def _tokenize(self, dataset):
        """ Tokenize the conversion, in question and answer split """
        tokenizer = self.tokenizer
        conversations = []

        answer_prefix = tokenizer("Assistant: ",                                # Pre-compute the prefix to know exactly 
                                   add_special_tokens=False)["input_ids"]       # how many tokens to mask

        for messages in dataset["messages"]:
            turns = []
            current_q_parts = []                                                # Use a list to accumulate system + user text
            
            for msg in messages:
                role, content = msg["role"], msg["content"]
                
                if role == "system" or role == "user":
                    current_q_parts.append(content)
                elif role == "assistant" and current_q_parts:
                    joined_q = "\n".join(current_q_parts)                     # Combine accumulated system/user messages
                    
                    q_tok = tokenizer(f"User: {joined_q}", 
                                      add_special_tokens=False,
                                      truncation=False)["input_ids"]
                    q_tok = q_tok + [self.EOS] + answer_prefix
                    
                    a_tok = tokenizer(content, 
                                      add_special_tokens=False,
                                      truncation=False)["input_ids"]
                    a_tok = a_tok + [self.EOS]
                    
                    turns.append({"q": q_tok, "a": a_tok})
                    current_q_parts = []                                        # Reset for the next turn
                    
            conversations.append(turns)

        return {"conversations": conversations}


    def tokenize(self, dataset, split_name="train"):
        cache_file = os.path.join(
        self.caching_directory + "tokenized/",
        f"qa_tokens_{split_name}.arrow",
        )
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)

        return dataset.map(
            self._tokenize,
            batched=True,
            num_proc=self.map_proc,
            remove_columns=dataset.column_names,                                # Clean slate
            desc="Tokenizing QA strings",
            load_from_cache_file=True,
            cache_file_name=cache_file 
        )


    # =========================================================================
    # AUTOREGRESSIVE (AR) PIPELINE
    # =========================================================================

    def _group_ar(self, dataset, T):
        """ Chunk the text base on the context window (T) given """
        in_blocks, out_blocks, mask_blocks = [], [], []
        IGNORE = -100

        for turns in dataset['conversations']:
            ids, lbls = [], []                                                  # Initialize
            
            for turn in turns:
                ids.extend(turn["q"] + turn["a"])
                lbls.extend([IGNORE] * len(turn["q"]) + turn["a"])              # Mask out user prompts
                
            i = 0
            while i < len(ids) - 1:                                             # Chunk loop
                chunk_in  = ids[i : i+T]
                chunk_lbl = lbls[i+1 : i+T+1]                                   # Target is shifted right by 1
                
                chunk_in  = [self.BOS] + chunk_in[:-1]                          # Chunk to start with [BOS]
                chunk_lbl = [IGNORE]   + chunk_lbl[:-1]                         # Mask out the [BOS] target
                    
                if all(token == IGNORE for token in chunk_lbl):                 # Skip chunks with no valid target tokens
                    i += T
                    continue
                
                pad_len_in  = T - len(chunk_in)
                pad_len_lbl = T - len(chunk_lbl)
                
                in_pad   = chunk_in  + [self.tokenizer.pad_token_id] * pad_len_in
                lbl_pad  = chunk_lbl + [IGNORE] * pad_len_lbl
                mask     = [1] * len(chunk_lbl) + [0] * pad_len_lbl
                
                in_blocks.append(in_pad)
                out_blocks.append(lbl_pad)                                      # AR gets pure output_ids (targets)
                mask_blocks.append(mask)
                
                i += T                                                          # Advance directly by T
                
        return {'input_ids': in_blocks, 
                'output_ids': out_blocks, 
                'attention_mask': mask_blocks}


    def group_texts_ar(self, dataset, T=None, T_ctx=None, 
                       T_ans=None, split_name="train"):
        if T is None: raise ValueError("ERROR: T not defined")
        group_fn = functools.partial(self._group_ar, T=T)
        cache_file = os.path.join(
            self.caching_directory + "grouped/",
            f"qa_ar_{split_name}_T{T}.arrow",
            )
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)

        return dataset.map(group_fn, 
                           batched=True, 
                           num_proc=self.map_proc, 
                           remove_columns=dataset.column_names,   # <--- ADD THIS
                           load_from_cache_file=True, 
                           cache_file_name=cache_file, 
                           desc='Grouping AR')


    # =========================================================================
    # MASKED DIFFUSION (DiT) PIPELINE
    # =========================================================================
    def _group_dit(self, dataset, T_ctx, T_ans):
        """ Chunk the text base on the context window (T_ctx+T_ans) given 
            T_ctx: is the maximum length for the context token containing
                   the pevious questions and answers
            T_ans: is the context for the answer

            Layout of every sample (length T_ctx + T_ans), answer_fill='pad':
                [BOS] context | answer [EOS] [PAD] ... [PAD] | [PAD] ...
                              ╰──────── T_ans slots ───────╯  hidden
            The answer block is ALWAYS T_ans slots long, exactly like at
            generation time, where the model denoises T_ans [MASK] slots
            without knowing the answer length. The answer ends with ONE EOS
            ("the answer ends here"); the free slots after it hold the filler
            ("the answer is already over"), which is part of the loss and
            visible to attention, so the model learns from the content where
            the answer ends. Only the PADs after the block are excluded
            (attention_mask = 0, label = IGNORE). [PAD] thus has two roles,
            kept apart by the explicit attention_mask and labels: never build
            an attention or loss mask from the PAD token id.

            answer_fill='eos' fills the free slots with EOS (LLaDA's SFT
            recipe): EOS then means both "ends here" and "already over", and
            sampled answers stop too early (Rainbow Padding, arXiv 2510.03680;
            VoidPadding, arXiv 2606.17999).

            Before the fill, the slots after the answer were PAD with IGNORE
            labels and hidden by the attention mask (seqlens): the model saw
            the answer length through the attention window and learned
            "EOS = last attended slot". generate() attends to all T_ans
            slots, a window that in training only occurred for truncated
            answers (no EOS), so the model never produced EOS. """
        in_blocks, label_blocks, attn_masks, ans_start_idxs = [], [], [], []
        IGNORE = -100
        PAD = self.tokenizer.pad_token_id
        EOS = self.EOS
        FILL = EOS if self.answer_fill == 'eos' else PAD                        # target_a already ends with EOS

        for turns in dataset["conversations"]:
            for target_idx in range(len(turns)):                                # Unroll: every answer becomes a target once
                target_q = turns[target_idx]["q"]
                target_a = turns[target_idx]["a"]
                
                if len(target_a) > T_ans:
                    target_a = target_a[:T_ans]                                 # Slicing answer to fit maximum allowed window
                    
                ctx_ids = []
                if len(target_q) >= T_ctx - 1:                                  # TODO: we should add "User :" at the beginning
                    ctx_ids = target_q[-(T_ctx - 1):]                           # Question is massive, take only the end 
                else:
                    ctx_ids = target_q
                    hist_idx = target_idx - 1
                    
                    while hist_idx >= 0:                                        # Reverse Assemble History safely using while
                        hist_q = turns[hist_idx]["q"]
                        hist_a = turns[hist_idx]["a"]
                        turn_len = len(hist_q) + len(hist_a)
                        
                        if len(ctx_ids) + turn_len <= T_ctx - 1:
                            ctx_ids = hist_q + hist_a + ctx_ids                 # Prepend entire old turn
                            hist_idx -= 1
                        else:
                            break                                               # Stop if it doesn't fit cleanly
                            
                ctx_ids = [self.BOS] + ctx_ids                                  # Cap the context with [BOS]/[CLS]
                fill = [FILL] * (T_ans - len(target_a))                         # Free answer slots -> filler (trained)
                answer_block = target_a + fill                                  # Always T_ans tokens
                pads = T_ctx - len(ctx_ids)                                     # Padding after the answer block
                
                # Assemble contiguous arrays
                in_ids  = ctx_ids + answer_block + [PAD] * pads
                lbl_ids = [IGNORE] * len(ctx_ids) + answer_block + [IGNORE] * pads
                a_mask  = [1] * (len(ctx_ids) + T_ans) + [0] * pads
                
                in_blocks.append(in_ids)
                label_blocks.append(lbl_ids)
                attn_masks.append(a_mask)
                ans_start_idxs.append(len(ctx_ids))                             # Pass the exact boundary index!

        return {
            'input_ids':      in_blocks, 
            'output_ids':     label_blocks, 
            'attention_mask': attn_masks, 
            'ans_start_idx':  ans_start_idxs
        }


    def group_texts_dit(self, dataset, T=None, T_ctx=None, 
                       T_ans=None, split_name="train"):
        if T_ctx is None: raise ValueError("ERROR: T_ctx not defined") 
        if T_ans is None: raise ValueError("ERROR: T_ans not defined") 

        group_fn = functools.partial(self._group_dit, T_ctx=T_ctx, T_ans=T_ans)
        cache_file = os.path.join(                                              # "_padfill" / "_eosfill": one cache
            self.caching_directory + "grouped/",                                # per layout, never reuse another one
            f"qa_dit_{split_name}_C{T_ctx}_A{T_ans}_{self.answer_fill}fill.arrow",
        )
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)

        features = datasets.Features({                                          # compact on disk (~2.7x smaller
            'input_ids':      datasets.Sequence(datasets.Value('int32')),       # than int64); the torch format
            'output_ids':     datasets.Sequence(datasets.Value('int32')),       # still returns int64 tensors
            'attention_mask': datasets.Sequence(datasets.Value('int8')),
            'ans_start_idx':  datasets.Value('int32'),
        })

        return dataset.map(group_fn, 
                           batched=True, 
                           num_proc=self.map_proc, 
                           remove_columns=dataset.column_names,
                           load_from_cache_file=True, 
                           cache_file_name=cache_file, 
                           features=features,
                           desc='Grouping DiT')




"""
[CLS]User:    [SEP]Assistant: 
[CLS]User: ...[SEP]Assistant: ...[SEP]User: ...[SEP]Assistant: ...[SEP]


[CONTEXT] [ASNWER] [<PAD>, <PAD>, <PAD>, ...]

input_ids 
out_ids

IGNORE_INDEX = -100
"""