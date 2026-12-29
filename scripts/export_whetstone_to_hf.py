"""Export a Whetstone checkpoint to a standard HuggingFace LlamaForCausalLM directory.

Permutes Q/K projection rows from Whetstone's interleaved adjacent RoPE layout
``(2i, 2i+1)`` into HuggingFace Llama's half-split layout ``(i, i + head_dim // 2)``
so exported models load directly in ``transformers``, vLLM, and ``verl``.

Usage::

    python scripts/export_whetstone_to_hf.py \
        --checkpoint results/pretrain_v3/pretrain_final.pth \
        --tokenizer tokenizer/v1_32k \
        --out_dir results/hf_whetstone_645m \
        --dtype bfloat16
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import LLMConfig
from model import Whetstone
from train_utils import config_sidecar_path, load_weights, resolve_model_config, save_final_weights


def permute_for_hf_rope(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Convert adjacent-pair RoPE rows ``(2i, 2i+1)`` to half-split ``(i, i+d/2)``."""
    return (
        w.view(n_heads, head_dim // 2, 2, -1)
        .transpose(1, 2)
        .reshape(n_heads * head_dim, -1)
        .contiguous()
    )


def convert_state_dict(w_state: dict[str, torch.Tensor], cfg: LLMConfig) -> dict[str, torch.Tensor]:
    head_dim = cfg.dim // cfg.n_heads
    n_kv_heads = cfg.n_heads if cfg.n_kv_heads is None else cfg.n_kv_heads
    hf: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": w_state["tok_embeddings.weight"].contiguous(),
        "model.norm.weight": w_state["norm.weight"].contiguous(),
    }
    for i in range(cfg.n_layers):
        p = f"layers.{i}"
        q = f"model.layers.{i}"
        hf[f"{q}.input_layernorm.weight"] = w_state[f"{p}.attention_norm.weight"].contiguous()
        hf[f"{q}.post_attention_layernorm.weight"] = w_state[f"{p}.ffn_norm.weight"].contiguous()
        hf[f"{q}.self_attn.q_proj.weight"] = permute_for_hf_rope(
            w_state[f"{p}.attention.wq.weight"], cfg.n_heads, head_dim
        )
        hf[f"{q}.self_attn.k_proj.weight"] = permute_for_hf_rope(
            w_state[f"{p}.attention.wk.weight"], n_kv_heads, head_dim
        )
        hf[f"{q}.self_attn.v_proj.weight"] = w_state[f"{p}.attention.wv.weight"].contiguous()
        hf[f"{q}.self_attn.o_proj.weight"] = w_state[f"{p}.attention.wo.weight"].contiguous()
        hf[f"{q}.mlp.gate_proj.weight"] = w_state[f"{p}.feed_forward.w1.weight"].contiguous()
        hf[f"{q}.mlp.up_proj.weight"] = w_state[f"{p}.feed_forward.w3.weight"].contiguous()
        hf[f"{q}.mlp.down_proj.weight"] = w_state[f"{p}.feed_forward.w2.weight"].contiguous()
    # Tied LM head matches Whetstone's `self.tok_embeddings.weight = self.output.weight`.
    hf["lm_head.weight"] = hf["model.embed_tokens.weight"]
    return hf


def build_llama_config(cfg: LLMConfig, tokenizer) -> LlamaConfig:
    hidden_dim = cfg.hidden_dim
    if hidden_dim is None:
        hidden_dim = int(2 * (4 * cfg.dim) / 3)
        hidden_dim = cfg.multiple_of * ((hidden_dim + cfg.multiple_of - 1) // cfg.multiple_of)
    n_kv_heads = cfg.n_heads if cfg.n_kv_heads is None else cfg.n_kv_heads
    return LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.dim,
        intermediate_size=hidden_dim,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=n_kv_heads,
        hidden_act="silu",
        max_position_embeddings=cfg.max_seq_len,
        rms_norm_eps=cfg.norm_eps,
        rope_theta=float(cfg.rope_theta),
        tie_word_embeddings=True,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        attention_bias=False,
        mlp_bias=False,
    )


def export_model(model: Whetstone, cfg: LLMConfig, tokenizer, out_dir: Path | str, dtype: str = "bfloat16") -> LlamaForCausalLM:
    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(dtype_map)}")
    target_dtype = dtype_map[dtype]
    hf_cfg = build_llama_config(cfg, tokenizer)
    hf_model = LlamaForCausalLM(hf_cfg)
    hf_state = convert_state_dict(model.state_dict(), cfg)
    missing, unexpected = hf_model.load_state_dict(hf_state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"HF export mismatch: missing={missing} unexpected={unexpected}")
    hf_model.tie_weights()
    hf_model = hf_model.to(dtype=target_dtype)
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        hf_model.save_pretrained(out_path, safe_serialization=True)
        tokenizer.save_pretrained(out_path)
    return hf_model


def infer_max_seq_len(checkpoint_path: str, override: int | None = None) -> int:
    if override is not None:
        return int(override)
    obj = torch.load(checkpoint_path, map_location="meta", weights_only=False)
    if isinstance(obj, dict) and isinstance(obj.get("config"), dict):
        seq = obj["config"].get("max_seq_len")
        if isinstance(seq, int) and seq > 0:
            return seq
    sidecar = Path(config_sidecar_path(checkpoint_path))
    if sidecar.is_file():
        import json
        saved = json.loads(sidecar.read_text("utf-8"))
        seq = saved.get("max_seq_len")
        if isinstance(seq, int) and seq > 0:
            return seq
    return 2049


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--tokenizer", default="tokenizer/v1_32k", type=str)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--max_seq_len", default=None, type=int)
    parser.add_argument("--bare_weights_out", default=None, type=str,
                        help="optional path to also dump bare Whetstone state_dict + .config.json sidecar")
    args = parser.parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    max_seq_len = infer_max_seq_len(args.checkpoint, args.max_seq_len)
    ns = argparse.Namespace(
        tokenizer_path=args.tokenizer, dim=None, n_layers=None, n_heads=None,
        n_kv_heads=None, hidden_dim=None, multiple_of=None, norm_eps=None,
        rope_theta=None, dropout=None, max_seq_len=max_seq_len,
    )
    cfg = resolve_model_config(ns, tokenizer.vocab_size, checkpoint_path=args.checkpoint, max_seq_len=max_seq_len)
    model = Whetstone(cfg)
    load_weights(args.checkpoint, model, device="cpu", strict=True)
    model.eval()
    if args.bare_weights_out:
        save_final_weights(args.bare_weights_out, model, cfg)
        print(f"Saved bare Whetstone weights to {args.bare_weights_out}")
    export_model(model, cfg, tokenizer, args.out_dir, dtype=args.dtype)
    print(f"Exported LlamaForCausalLM ({args.dtype}, seq={cfg.max_seq_len}) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
