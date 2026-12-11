"""Our own Qwen3 forward pass, with a KV cache.

We reuse Hugging Face's weights and its simple layers (Linear, RMSNorm, MLP).
We write ATTENTION ourselves, because that's where the KV cache lives.

What is the KV cache?
In every layer, attention turns each token into three vectors:
    q (query)  "what am I looking for?"
    k (key)    "what do I contain?"
    v (value)  "what do I pass on if you pick me?"
A token's k and v depend only on that token and the tokens BEFORE it, so they never change.
Lesson 1 recomputed them for the whole sequence at every step. Now we compute them once,
store them, and reuse them.

    cache.k[layer]:  [ t0 | t1 | t2 | ... | t(n-1) |  empty slots ...  ]   (max_len slots)
                                                   ^ cache.length = n
    each decode step writes ONE new slot and reads slots 0..n
"""
import torch
import torch.nn.functional as F


class KVCache:
    """One contiguous block of memory per layer, big enough for max_len tokens."""

    def __init__(self, model, max_len):
        c = model.config
        shape = (c.num_hidden_layers, max_len, c.num_key_value_heads, c.head_dim)
        self.k = torch.zeros(shape, dtype=model.dtype, device=model.device)
        self.v = torch.zeros(shape, dtype=model.dtype, device=model.device)
        self.length = 0          # how many tokens are stored so far

    def size_mb(self):
        return (self.k.numel() + self.v.numel()) * self.k.element_size() / 2**20


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def attention(attn, x, cos, sin, cache, layer_idx):
    """x: [1, T, hidden]. T = prompt length during prefill, T = 1 during decode."""
    T = x.shape[1]
    head_dim = attn.head_dim

    # 1) project to q, k, v (only for the T NEW tokens)
    q = attn.q_proj(x).view(1, T, -1, head_dim)            # [1, T, 16 heads, 128]
    k = attn.k_proj(x).view(1, T, -1, head_dim)            # [1, T,  8 heads, 128]
    v = attn.v_proj(x).view(1, T, -1, head_dim)
    q, k = attn.q_norm(q), attn.k_norm(k)                  # Qwen3 normalizes q and k per head

    # 2) rotary position embedding: rotate q and k by an angle that depends on the position
    cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)          # broadcast over heads
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin

    # 3) WRITE the new k, v into the cache, then READ everything stored so far
    start = cache.length
    cache.k[layer_idx, start:start + T] = k[0]
    cache.v[layer_idx, start:start + T] = v[0]
    keys = cache.k[layer_idx, :start + T]                  # [start+T, 8, 128]
    values = cache.v[layer_idx, :start + T]

    # 4) attention: each new query looks at all keys up to its own position.
    #    Prefill (T > 1): a causal mask stops token i from seeing tokens after it.
    #    Decode  (T = 1): the single new token may see everything, so no mask is needed.
    #    enable_gqa: 16 query heads share 8 key/value heads (2 query heads per kv head).
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), keys.unsqueeze(0).transpose(1, 2), values.unsqueeze(0).transpose(1, 2),
        is_causal=(T > 1), enable_gqa=True)
    out = out.transpose(1, 2).reshape(1, T, -1)
    return attn.o_proj(out)


@torch.inference_mode()
def forward(model, input_ids, cache):
    """Run the T new tokens in input_ids through the model. Returns logits for the LAST token only."""
    T = input_ids.shape[1]
    positions = torch.arange(cache.length, cache.length + T, device=input_ids.device).unsqueeze(0)

    h = model.model.embed_tokens(input_ids)
    cos, sin = model.model.rotary_emb(h, positions)

    for i, layer in enumerate(model.model.layers):
        h = h + attention(layer.self_attn, layer.input_layernorm(h), cos, sin, cache, i)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    cache.length += T

    # Only the last position predicts the next token, so only compute logits for it.
    # (Lesson 1 built a [seq_len x 151,936] logits matrix and threw away all but one row.)
    h = model.model.norm(h[:, -1:, :])
    return model.lm_head(h)[:, -1, :]                      # [1, vocab]
