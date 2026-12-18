import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

import warnings

from utils.precision import fp32_region

try:
    import flash_attn
    import flash_attn.layers.rotary
    flash_attn_imported = True
except ImportError:
    flash_attn_imported = False


"""
╭ CONVENTIONS ────────────────────────────────────────────────────────────────╮
│ ├─• B     ▶ batch size                                                      │
│ ├─• T     ▶ number of tokens in a batch -> length of a sequence/sentence    │
│ ├─• C     ▶ embedding dimension of each token                               │
│ │                                                                           │
│ ├─• H     ▶ number of heads                                                 │
│ ╰─• V     ▶ vocabulary size                                                 │
╰─────────────────────────────────────────────────────────────────────────────╯
"""




# ╭───────────────────────────────────────────────────────────────────────────╮
# │                                Rotary  PE                                 │
# ╰───────────────────────────────────────────────────────────────────────────╯

class Rotary(torch.nn.Module):
    def __init__(self, c, base=10_000):
        super().__init__()
        dtype = torch.get_default_dtype()
        inv_freq = 1. / (base ** (torch.arange(0, c, 2, dtype=dtype) / c))
        self.register_buffer('inv_freq', inv_freq)
        
        self.T_cached = -1                                                      # we will store the cos and sin values for the max T yet
        self.register_buffer("cos", None, persistent=False)
        self.register_buffer("sin", None, persistent=False)
        

    def forward(self, x, positions=None):
        """cos, sin: 1 T 3 1 c for the positions 0..T-1 of x, or B T 3 1 c for
        the given positions (B T: the position of every token, e.g. a token
        placed after the sequence that keeps the position it has in it)."""
        T = x.shape[1] if positions is None else int(positions.max()) + 1
        dtype = self.inv_freq.dtype

        if self.T_cached < T:
            t = torch.arange(T, dtype=dtype, device=x.device)                   # T
            freqs = torch.einsum("i,j->ij", t, self.inv_freq.clone())           # T c//2, first row is t[0]*inv_freq
            emb = torch.cat((freqs, freqs), dim=-1)                             # T c

            self.cos = repeat(emb.cos(), 'T c -> 1 T 3 1 c').contiguous()       # 1 T 3 1 c
            self.sin = repeat(emb.sin(), 'T c -> 1 T 3 1 c').contiguous()       # 1 T 3 1 c
            
            self.cos[:,:,2,:,:].fill_(1.)                                       # ◀─┬ This makes the transformation 
            self.sin[:,:,2,:,:].fill_(0.)                                       # ◀─╯ on values an identity
            
            self.T_cached = T                                                   # update T_cached

        if positions is not None:                                               # ◀── one row per token
            return self.cos[0, positions], self.sin[0, positions]               #     B T 3 1 c

        cos = self.cos[:, :T, :, :, :]                                          # ◀─┬ cut based on the
        sin = self.sin[:, :T, :, :, :]                                          # ◀─╯ token length

        return cos, sin



def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)





# ╭───────────────────────────────────────────────────────────────────────────╮
# │                             Embedding Layers                              │
# ╰───────────────────────────────────────────────────────────────────────────╯

class EmbeddingLayer(nn.Module):
    def __init__(self, C, V):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((V, C)))
        torch.nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x):                                                       # B T                                              
        return self.embedding[x]                                                # B T C





# ╭───────────────────────────────────────────────────────────────────────────╮
# │                                Layer Norm                                 │
# ╰───────────────────────────────────────────────────────────────────────────╯

class LayerNorm(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.scale = nn.Parameter(torch.ones([C]))
        # self.bias  = nn.Parameter(torch.zeros([C]))
        self.C     = C
    
    
    def forward(self, x):
        with fp32_region(x.device.type):                                        # ◀ always fp32, also under autocast
            x = F.layer_norm(x.float(), [self.C])                               #   (as in MDLM)
            return x * self.scale[None, None, :] #+ self.bias[None, None, :]





# ╭───────────────────────────────────────────────────────────────────────────╮
# │                           Multi Head Attention                            │
# ╰───────────────────────────────────────────────────────────────────────────╯

class MultiHeadAttention(nn.Module):
    def __init__(self, 
                 C:         int  = 256, 
                 H:         int   = 8, 
                 p_dropout: float = 0.1, 
                 is_causal: bool  = True):
        super().__init__()
        assert C % H == 0, "embedding dimension C must be divisible by the number of heads H"
        
        self.C, self.H = C, H
        self.c         = int(C // H)
        
        self.W_qkv     = nn.Linear(C, 3 * C, bias=False)
        self.W_o       = nn.Linear(C,     C, bias=False) 
        self.dropout   = nn.Dropout(p_dropout)

        # attention function choice
        self.attention = self._attention_sdpa

        cuda_available = torch.cuda.is_available()
        if cuda_available and torch.cuda.get_device_capability()[0] >= 8 \
            and flash_attn_imported:
            self.attention = self._attention_flash_lib

        self.register_buffer("mask", None)
        self.is_causal = is_causal
        

    def forward(self, x, rotary_cos_sin, seqlens, attn_mask=None):
        """
        x:              B, T C, tensor input
        rotary_cos_sin: cosine and sine tensor from Rotary class
        seqlens:        B T, how long is each sequence
        attn_mask:      B 1 T T bool, optional: True where the query (row) may
                        attend to the key (column), for patterns other than
                        bidirectional / causal (e.g. block causal). Every row
                        needs at least one True
        """
        qkv = self.W_qkv(x)                                                     # B T (three C)

        per_token_positions = rotary_cos_sin is not None and \
                              rotary_cos_sin[0].shape[0] > 1                    # B T 3 1 c (Rotary positions)
        attention = self.attention                                              #  ╭ flash_attn needs a cuda device
        if x.device.type != 'cuda' or \
           qkv.dtype not in (torch.float16, torch.bfloat16) or \
           attn_mask is not None or per_token_positions:                        #  │ and half precision inputs, it has
            attention = self._attention_sdpa                                    # ◀╯ no custom mask, shared positions

        qkv = rearrange(qkv, 'B T (three H c) -> B T three H c',                # B T three H c
                        three=3, H=self.H)

        x = attention(qkv, rotary_cos_sin, seqlens, attn_mask)                  # B T C
        x = self.dropout(self.W_o(x))                                           # B T C

        return x


    def _attention_sdpa(self, qkv, rotary_cos_sin, seqlens, attn_mask=None):
        B, T, _, H, c = qkv.shape 
        is_causal = self.is_causal

        if rotary_cos_sin is not None:
            cos, sin = rotary_cos_sin                                           #  ╭ rotary positional embedding,
            with fp32_region(qkv.device.type):                                  #  │ computed in fp32 (as in MDLM);
                qkv = qkv.float()                                               #  │ SDPA casts back to the autocast
                qkv = qkv * cos + rotate_half(qkv) * sin                        # ◀╯ dtype. B T three H c

        qkv = rearrange(qkv, 'B T three H c -> three B H T c')
        q, k, v = qkv.unbind(dim=0)                                             # B three H S c -> 3 * B H T c
        
        mask = None

        if seqlens is not None:
            mask_seqlen = self._create_seqlens_mask(seqlens, T, q.device)

            if is_causal:
                causal_mask = self._create_causal_mask(T, q.device)
                mask = ~(causal_mask | mask_seqlen).unsqueeze(1)
            else:
                mask = ~mask_seqlen.unsqueeze(1)

            mask = mask.bool()
            is_causal = False

        if attn_mask is not None:                                               # custom pattern, combined with
            if is_causal:                                                       # the causal and seqlens masks
                attn_mask = attn_mask & ~self._create_causal_mask(T, q.device)
            mask = attn_mask if mask is None else mask & attn_mask
            is_causal = False

        x = F.scaled_dot_product_attention(
            q, k, v, 
            attn_mask=mask, 
            dropout_p=0., 
            is_causal=is_causal
        )
        return rearrange(x, 'B H T c -> B T (H c)')                             # B T C


    def _attention_flash_lib(self, qkv, rotary_cos_sin, seqlens, attn_mask=None):
        # attn_mask is always None here: forward uses SDPA for custom masks
        B, T, _, H, c = qkv.shape
        device        = qkv.device

        if rotary_cos_sin is not None:
            cos, sin = rotary_cos_sin                                           #   ╭ rotary positional embedding  
            cos = cos[0, :, 0, 0, :cos.shape[-1]//2].to(qkv.dtype)              # ◀─┤  T c//2
            sin = sin[0, :, 0, 0, :sin.shape[-1]//2].to(qkv.dtype)              # ◀─┤  T c//2
            with fp32_region(qkv.device.type):                                  #   │  autocast off, as in MDLM
                qkv = flash_attn.layers.rotary.apply_rotary_emb_qkv_(           # ◀─╯  B T 3 H c
                    qkv, cos, sin)
        
        qkv = rearrange(qkv, 'B T ... -> (B T) ...')                            # (B T) 3 H c
        
        available = seqlens is not None
        flash_fn = self._flash_attn_seqlens if available else self._flash_attn
        x = flash_fn(qkv, seqlens, B, T, device)
        

        return rearrange(x, '(B T) H c -> B T (H c)', B=B)                      # B T C


    def _flash_attn(self, qkv, seqlens, B, T, device):
        int32 = torch.int32
        cu_seqlens = torch.arange(0, (B+1)*T, T, dtype=int32, device=device)

        x = flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func(   #   ╭ compute attention
            qkv, cu_seqlens, T, 0., causal=self.is_causal)                      # ◀─╯ (B T) 3 H c
        
        return x
    

    def _flash_attn_seqlens(self, qkv, seqlens, B, T, device):
        seqlens = seqlens.to(dtype=torch.int32)

        zero = torch.tensor([0], dtype=torch.int32, device=device)              #   ╭ compute the
        cu_seqlens = torch.cat((zero, seqlens.cumsum(0)))                       # ◀─╯ cu_seqlens
        max_seqlen = seqlens.max().item()

        valid_mask = ~self._compute_mask_row(seqlens, T, device).flatten()      # ◀── qvk packing
        qkv_packed = qkv[valid_mask]

        x_p = flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func( #   ╭ compute attention
            qkv_packed, cu_seqlens, max_seqlen, 0., causal=self.is_causal)      # ◀─╯ (B T) 3 H c

        x = torch.zeros((B*T, self.H, self.c), device=device, dtype=x_p.dtype)  #   ╭ qvk unpacking  
        x[valid_mask] = x_p                                                     # ◀─╯

        return x
        

    def _create_causal_mask(self, T, device):
        mask = torch.triu(torch.ones(T, T, device=device), diagonal=1)          # Create causal mask for 
        return mask.bool()                                                      # autoregressive attention
    

    def _compute_mask_row(self, seqlens, T, device):
        indices = torch.arange(T, dtype=torch.int32, device=device)
        mask_row = indices.unsqueeze(0) >= seqlens.unsqueeze(1)
        return mask_row                                                         # B T


    def _create_seqlens_mask(self, seqlens, T, device):
        mask_row = self._compute_mask_row(seqlens, T, device)                   # B T
        mask = mask_row.unsqueeze(1).expand(-1, T, -1)                          # B T T
        return mask.bool()





# ╭───────────────────────────────────────────────────────────────────────────╮
# │                           Feed Forward Network                            │
# ╰───────────────────────────────────────────────────────────────────────────╯

class FeedForward(nn.Module):
    def __init__(self, C: int = 64, factor: int = 1.5):
        super().__init__()
        self.Wi  = nn.Linear(C, 2 * int(factor * C), bias=False) 
        self.Wo  = nn.Linear(int(factor * C),     C, bias=False)
        self.act = nn.GELU(approximate='none')
    
    def forward(self, x):                                                                                                  
        x = self.Wi(x)                                                          # Pass through first layer
        x1, x2 = x.chunk(2, dim=-1)                                             # Split the tensor in half along the last dimension
        return self.Wo(self.act(x1) * x2)                                       # Multiply the activated half by the linear half (the "Gate")





# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
# ┃                                  Blocks                                   ┃
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

class Block(nn.Module):                                               
    def __init__(self, C, H, p_dropout=0.1, FFN_ratio=4, is_causal=True):      
        super().__init__()                                               
        self.H         = H

        self.norm1     = LayerNorm(C)
        self.attention = MultiHeadAttention(C, H, 
                                            p_dropout=p_dropout,
                                            is_causal=is_causal)
        self.dropout1  = nn.Dropout(p_dropout)

        self.norm2     = LayerNorm(C)
        self.FFN       = FeedForward(C, FFN_ratio)
        self.dropout2  = nn.Dropout(p_dropout)


    def forward(self, x, rotary_cos_sin, seqlens=None, attn_mask=None):
        x = x + self.dropout1(self.attention(self.norm1(x),
                              rotary_cos_sin, seqlens, attn_mask))              # ◀─ add the computed attention of x_as to the original x
        x = x + self.dropout2(self.FFN(self.norm2(x)))                          # ◀─ Add the computed FFN of x_as to the previous x

        return x
    


class LastBlock(nn.Module):
    def __init__(self, C, V):
        super().__init__()
        self.dense = nn.Linear(C, C, bias=False)
        self.act   = nn.GELU(approximate='none')
        self.norm  = LayerNorm(C)
        
        self.linear = nn.Linear(C, V, bias=True)

    def forward(self, x):
        x = self.norm(self.act(self.dense(x)))
        logits = self.linear(x)
        return logits


# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬
# ╭───────────────────────────────────────────────────────────────────────────╮
# │                                 BaseModel                                 │
# ╰───────────────────────────────────────────────────────────────────────────╯
# ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬

class BaseModel(nn.Module):
    def __init__(self, 
                name: str = 'base_transformer'
                ):
        super().__init__()
        self.name = name


    def save(self, folder='.weights/', name=None):                              # ◀┬─ save model 
        name = self.name + '.pth' if name is None else name                     #  │  weights
        file = folder + name                                                    #  │
        torch.save(self.state_dict(), file)                                     #  ╯


    def load(self, folder='.weights/', name=None):                              # ◀┬─ load model
        name = self.name + '.pth' if name is None else name                     #  │  weights
        file = folder + name                                                    #  │ 
        try:                                                                    #  │ 
            self.load_state_dict(torch.load(file, weights_only=True))           #  │
            print('model loaded')                                               #  │
        except Exception as e:                                                  #  │
            warnings.warn(f"Model weights not avaiable. \n Error: \n {e}\n")    #  ╯
             
 
    def forward(self, indices, seqlens=None):
        raise NotImplementedError