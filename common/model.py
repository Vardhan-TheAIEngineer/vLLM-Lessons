"""Load the model + tokenizer from Hugging Face.

We use HF Transformers ONLY for weights and the tokenizer (and, in early lessons, its
forward pass as a black box). Everything an inference engine adds on top — caching,
memory management, batching, scheduling — we write ourselves, lesson by lesson.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def load_model(name: str = DEFAULT_MODEL, device: torch.device | None = None,
               dtype: torch.dtype | None = None):
    from common.device import default_dtype, pick_device

    device = device or pick_device()
    dtype = dtype or default_dtype(device)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    model.eval()  # disables dropout etc. Inference never needs training-mode behaviour.
    return model, tokenizer


def model_facts(model) -> dict:
    """The numbers we'll keep coming back to (KV cache size depends on exactly these)."""
    c = model.config
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "params_m": round(n_params / 1e6, 1),
        "num_layers": c.num_hidden_layers,
        "hidden_size": c.hidden_size,
        "num_attention_heads": c.num_attention_heads,
        "num_kv_heads": c.num_key_value_heads,
        "head_dim": getattr(c, "head_dim", c.hidden_size // c.num_attention_heads),
        "vocab_size": c.vocab_size,
        "max_position_embeddings": c.max_position_embeddings,
        "dtype": str(next(model.parameters()).dtype),
        "weight_bytes_gb": round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9, 2),
    }
