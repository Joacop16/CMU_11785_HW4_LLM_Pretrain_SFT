import torch.nn as nn
import torch 
from typing import Tuple, Optional
from .causal_self_attention import CausalSelfAttention, KVCache

'''
TODO (SOLVED): Implement these Modules.

The file contains two sublayers used in transformer decoders:
1. SelfAttentionLayer: For masked self-attention
2. FeedForwardLayer: For position-wise feed-forward processing

Each layer follows a Pre-LN (Layer Normalization) architecture where:
- Normalization is applied before the main operation
- A residual connection wraps around the operation
'''

class SelfAttentionLayer(nn.Module):
    '''
    Pre-LN Decoder Sub-Layer 1.
    This layer is responsible for the causally-masked self-attention mechanism.
    
    Steps to implement:
    1. Initialize the multi-head attention with proper parameters
    2. Initialize layer normalization for d_model dimensionality
    3. Initialize dropout with specified rate
    4. In forward pass:
       a. Store residual connection
       b. Apply pre-normalization
       c. Apply self-attention with masking
       d. Apply residual connection with dropout
       e. Return the output tensor and attention weights    
    ''' 
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, *, use_rope: bool = False, max_len: int = 2048, num_kv_heads: Optional[int] = None, rope_base: float = 10_000.0):
        '''
        Initialize the SelfAttentionLayer. 
        Args:
            d_model   (int): The dimension of the model.
            num_heads (int): The number of attention heads.
            dropout (float): The dropout rate.
            use_rope (bool): Whether to use rotary causal attention.
            max_len (int): The maximum context length for rotary attention.
            num_kv_heads (Optional[int]): The number of key/value heads.
            rope_base (float): The frequency base for rotary positions.
        '''
        super().__init__()

        # DO NOT MODIFY
        # Only the rotary path has key/value groups
        self.use_rope = use_rope
        if not use_rope and num_kv_heads not in (None, num_heads):
            raise ValueError("num_kv_heads requires use_rope=True")

        if use_rope:
            # TODO (SOLVED): Initialize your rotary causal self-attention
            # GQA + RoPE attention; num_kv_heads=None falls back to MHA inside the module
            self.mha = CausalSelfAttention(
                d_model      = d_model,
                num_heads    = num_heads,
                num_kv_heads = num_kv_heads,
                max_len      = max_len,
                dropout      = dropout,
                rope_base    = rope_base,
            )
        else:
            # DO NOT MODIFY
            # This is the additive-positional path used by HW4P2 and is not
            # part of the HW4P1 exercise
            self.mha = nn.MultiheadAttention(
                embed_dim   = d_model,
                num_heads   = num_heads,
                dropout     = dropout,
                batch_first = True
            )

        # TODO (SOLVED): LayerNorm over the feature dim: LN(x) = (x - mu) / sqrt(var + eps) * gamma + beta
        self.norm = nn.LayerNorm(d_model)
        # TODO (SOLVED): Dropout applied to the attention output before the residual add
        self.dropout = nn.Dropout(dropout)


    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None, attn_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        '''
        Forward pass for the SelfAttentionLayer.
        Args:
            x (torch.Tensor): Input tensor, shape (batch_size, seq_len, d_model)   
            key_padding_mask (Optional[torch.Tensor]): Padding mask, shape (batch_size, seq_len)
            attn_mask (Optional[torch.Tensor]): Attention mask, shape (seq_len, seq_len)

        Returns:
            x (torch.Tensor): Output tensor, shape (batch_size, seq_len, d_model)
            mha_attn_weights (torch.Tensor): Attention weights, shape (batch_size, seq_len, seq_len)   
        '''
        # Save the input for the skip connection
        residual = x
        # Pre-LN: normalize before attention, x_norm = LN(x)
        x = self.norm(x)

        if self.use_rope:
            # Rotary attention returns three values, not two: the output, the
            # averaged attention weights, and a key/value cache. This path does
            # not cache, so the third value is discarded here.
            # TODO (SOLVED): Rotary self-attention, out = softmax(RoPE(Q) RoPE(K)^T / sqrt(d_k)) V
            x, mha_attn_weights, _ = self.mha(
                x,
                key_padding_mask = key_padding_mask,
                attn_mask        = attn_mask,
            )
        else:
            # DO NOT MODIFY
            # This is the additive-positional path used by HW4P2 and is not
            # part of the HW4P1 exercise
            x, mha_attn_weights = self.mha(
                query                = x,
                key                  = x,
                value                = x,
                key_padding_mask     = key_padding_mask,
                need_weights         = True,
                attn_mask            = attn_mask,
                average_attn_weights = True,
            )

        # TODO (SOLVED): Residual connection, y = x + Dropout(MHA(LN(x)))
        x = residual + self.dropout(x)
        return x, mha_attn_weights
    
    def forward_cached(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, KVCache]:
        '''
        TODO (SOLVED): Apply Pre-LN rotary self-attention while extending a compact
        key/value cache.

        CausalSelfAttention in the student tree intentionally has no separate
        forward_cached method. Call its existing forward method with
        past_kv=... and use_cache=True, then apply the same residual/dropout
        ordering used by forward().

        Args:
            x (torch.Tensor): New hidden states. Shape:
                (batch_size, sequence_length, d_model).
            past_kv (Optional[KVCache]): Earlier compact keys and values.
                Each tensor has shape
                (batch_size, num_kv_heads, past_length, head_dim).

        Returns:
            Updated states, averaged attention weights, and the progressively
            extended compact cache.
        '''
        # DO NOT MODIFY: KV caching is available only on the rotary path.
        if not self.use_rope:
            raise ValueError("KV caching requires use_rope=True")

        # TODO (SOLVED): Save the residual and apply pre-normalization.
        # Skip-connection input, then x_norm = LN(x)
        residual = x
        normalized = self.norm(x)

        # TODO (SOLVED): Call self.mha through forward(..., past_kv=...,
        # use_cache=True). Do not call a nonexistent forward_cached method.
        # Attend over cached + new keys; returns the cache extended with the new K, V
        attention_output, mha_attn_weights, present_kv = self.mha(
            normalized,
            past_kv   = past_kv,
            use_cache = True,
        )

        # TODO (SOLVED): Apply dropout and the residual connection.
        # y = x + Dropout(MHA(LN(x)))
        x = residual + self.dropout(attention_output)

        # DO NOT MODIFY: a cached attention call must return cache state.
        if present_kv is None:
            raise RuntimeError("Cached attention did not return a key/value cache")

        # TODO (SOLVED): Return x, mha_attn_weights, and present_kv.
        return x, mha_attn_weights, present_kv
    
## -------------------------------------------------------------------------------------------------  
class FeedForwardLayer(nn.Module):
    '''
    Pre-LN Decoder Sub-Layer 3.
    This layer is responsible for the position-wise feed-forward network.

    Steps to implement:
    1. Initialize the feed-forward network according to ffn_type:
       For 'gelu', a Sequential with:
       a. First linear layer: d_model -> d_ff
       b. GELU activation
       c. Dropout
       d. Second linear layer: d_ff -> d_model
       For 'swiglu', the SwiGLU module above
    2. Initialize normalization for d_model dimensionality using create_norm
    3. Initialize dropout with specified rate
    4. In forward pass:
       a. Store residual connection
       b. Apply pre-normalization
       c. Apply feed-forward network with dropout
       d. Add residual connection
       e. Return the output tensor
    '''
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0,
                 norm_type: str = 'rmsnorm', ffn_type: str = 'swiglu'):
        '''
        Initialize the FeedForwardLayer.
        Args:
            d_model (int): The dimension of the model.
            d_ff (int): The dimension of the feedforward network.
            dropout (float): The dropout rate.
            norm_type (str): The normalization to use, 'rmsnorm' or 'layernorm'.
            ffn_type  (str): The feed-forward network to use, 'swiglu' or 'gelu'.
        '''
        super().__init__()
        if ffn_type not in ['swiglu', 'gelu']:
            raise ValueError("ffn_type must be 'swiglu' or 'gelu'")

        if ffn_type == 'gelu': 
            self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        else: 
            # self.ffn = SwiGLU(d_model, d_ff) # 'swiglu'
            self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

        # self.norm = create_norm(norm_type, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Forward pass for the FeedForwardLayer.
        Args:
            x (torch.Tensor): Input tensor, shape (batch_size, seq_len, d_model)

        Returns:
            x (torch.Tensor): Output tensor, shape (batch_size, seq_len, d_model)
        '''
        residual = x
        x = self.norm(x)
        x = self.dropout(self.ffn(x))
        return residual + x

