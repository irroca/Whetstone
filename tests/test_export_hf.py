"""Verify lossless Whetstone -> HuggingFace LlamaForCausalLM weight & RoPE export."""
from __future__ import annotations

import torch
from transformers import AutoTokenizer, LlamaForCausalLM

from config import LLMConfig
from model import Whetstone
from scripts.export_whetstone_to_hf import export_model, main as export_cli_main
from train_utils import save_final_weights


def test_export_whetstone_to_hf_matches_logits_and_kv_cache(tmp_path):
    torch.manual_seed(123)
    tok = AutoTokenizer.from_pretrained("tokenizer/zh_6400", local_files_only=True)
    cfg = LLMConfig(
        vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        hidden_dim=128, max_seq_len=64, dropout=0.0, rope_theta=1e6,
    )
    model = Whetstone(cfg).eval()
    out_dir = tmp_path / "hf_whetstone"
    export_model(model, cfg, tok, out_dir, dtype="float32")
    hf = LlamaForCausalLM.from_pretrained(out_dir, local_files_only=True).eval()

    ids = torch.randint(0, tok.vocab_size, (2, 11))
    with torch.no_grad():
        w_out = model(ids, use_cache=True)
        hf_out = hf(ids, use_cache=True)
    torch.testing.assert_close(hf_out.logits, w_out.logits, atol=1e-5, rtol=1e-4)

    nxt = torch.randint(0, tok.vocab_size, (2, 1))
    with torch.no_grad():
        w_next = model(nxt, past_key_values=w_out.past_key_values, use_cache=True, start_pos=11)
        hf_next = hf(nxt, past_key_values=hf_out.past_key_values, use_cache=True)
    torch.testing.assert_close(hf_next.logits, w_next.logits, atol=1e-5, rtol=1e-4)


def test_export_cli_infers_max_seq_len_and_saves_bare_weights(tmp_path):
    torch.manual_seed(7)
    tok = AutoTokenizer.from_pretrained("tokenizer/zh_6400", local_files_only=True)
    cfg = LLMConfig(
        vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        hidden_dim=128, max_seq_len=96, dropout=0.0, rope_theta=1e6,
    )
    model = Whetstone(cfg).eval()
    ckpt_path = tmp_path / "train_ckpt.pth"
    torch.save({"model_state_dict": model.state_dict(), "config": cfg.__dict__}, ckpt_path)

    bare_out = tmp_path / "bare" / "trunk.pth"
    hf_out = tmp_path / "hf_cli"
    rc = export_cli_main([
        "--checkpoint", str(ckpt_path),
        "--tokenizer", "tokenizer/zh_6400",
        "--out_dir", str(hf_out),
        "--dtype", "float32",
        "--bare_weights_out", str(bare_out),
    ])
    assert rc == 0
    assert bare_out.is_file()
    hf = LlamaForCausalLM.from_pretrained(hf_out, local_files_only=True).eval()
    assert hf.config.max_position_embeddings == 96
    ids = torch.randint(0, tok.vocab_size, (1, 9))
    with torch.no_grad():
        torch.testing.assert_close(hf(ids).logits, model(ids).logits, atol=1e-5, rtol=1e-4)
