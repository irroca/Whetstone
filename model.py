import math
import struct
import inspect
import time
from contextlib import nullcontext

from config import LLMConfig
from typing import Any, Optional, Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

# RMSNorm层：实现均方根归一化
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps  # 防止除零的小常数
        self.weight = nn.Parameter(torch.ones(dim))  # 学习参数，初始全1

    def forward(self, x):
        # 优先走 PyTorch 原生融合 RMSNorm；权重与激活同 dtype，避免残差流被隐式升回 fp32
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (x.size(-1),), w, self.eps)
        return self.weight * (x.float() * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)

# 预先计算旋转位置编码（RoPE）的 e^{iθ}，形状 (end, dim // 2, 2)，最后一维是 (cos θ, sin θ)。
# 不存成复数张量：Inductor 不为复数算子生成 kernel，编译后的 RoPE 会拆成一串 eager 算子
def precompute_pos_cis(dim: int, end: int = int(32 * 1024), theta: float = 1e6):
    # 计算频率因子
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    # 生成时间步长向量
    t = torch.arange(end, device=freqs.device)  # type: ignore
    # 计算外积，得到每个时间步对应的角度
    freqs = torch.outer(t, freqs).float()  # type: ignore
    return torch.stack((freqs.cos(), freqs.sin()), dim=-1)

# 应用旋转位置编码到查询和键（xq, xk）：相邻两维 (x[2i], x[2i+1]) 当作一个复数乘以 e^{iθ}，按实部虚部展开
def apply_rotary_emb(xq, xk, pos_cis):
    # pos_cis 的形状必须是 (序列长度, head维度 // 2, 2)
    assert pos_cis.shape == (xq.shape[1], xq.shape[-1] // 2, 2)
    cos, sin = pos_cis[None, :, None, :, 0], pos_cis[None, :, None, :, 1]

    def rotate(x):
        pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        real, imag = pairs[..., 0], pairs[..., 1]
        return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(3).type_as(x)

    return rotate(xq), rotate(xk)

# 重复键和值，类似于torch.repeat_interleave实现，用于复制KV头
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )

# 注意力机制模块
class Attention(nn.Module):
     # False 时走显式构造 score 矩阵的参考实现：单测用它逐位置对照 SDPA，MPS 上一律走它
     use_sdpa = True
     # 不带 mask 的 SDPA 依次尝试的后端，由 set_attention_backend 设置；None 时由 PyTorch 选
     sdpa_backends = None

     def __init__(self, args: LLMConfig):
        super().__init__()
        # 如果未指定KV头数，则默认与heads数相同
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        # 确保heads数量能被KV头数整除
        assert args.n_heads % self.n_kv_heads == 0
        self.n_heads = args.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads  # 每个KV头复制的次数
        self.head_dim = args.dim // args.n_heads  # 每个头的维度
        # 定义查询、键、值线性变换
        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        # 输出投影
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)
        # 注意力和残差的dropout
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
     
     def forward(self,
                x: torch.Tensor,
                pos_cis: torch.Tensor,
                past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                use_cache=False,
                attention_mask: Optional[torch.Tensor] = None):
        bsz, seq_len, _ = x.shape
        # 计算查询、键和值
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        # 调整形状以适应多头计算
        xq = xq.view(bsz, seq_len, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        # 应用旋转位置编码（仅对当前 chunk；cache 中的 K 已带位置）
        xq, xk = apply_rotary_emb(xq, xk, pos_cis)
        # 如果提供了历史KV缓存，则拼接当前KV
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None

        q_len = seq_len
        kv_len = xk.shape[1]
        offset = kv_len - q_len
        key_mask = self._key_mask(attention_mask, bsz, q_len, kv_len, past_key_value is not None)
        xq = xq.transpose(1, 2)
        dropout_p = self.attn_dropout.p if self.training else 0.0
        # MPS 上 SDPA 训练时仍然物化 score 矩阵（seq 2048 只省 15% 显存），而且比显式路径慢 8%
        use_sdpa = self.use_sdpa and x.device.type != "mps"
        if use_sdpa and key_mask is None and (offset == 0 or q_len == 1):
            # 不带缓存的整段前向（q_len == kv_len，is_causal 的左上角对齐恰好正确）和单 token 解码
            # （能看全部 key）都不需要显式 mask，SDPA 才能选不物化 score 矩阵的 kernel；
            # 这些 kernel 直接读 n_kv_heads 个头（enable_gqa），不用 repeat_kv 复制出 n_heads 份。
            # 后端顺序必须在这里设：torch.compile 不理会被编译函数外面的 sdpa_kernel 和全局开关
            backends = self.sdpa_backends
            with sdpa_kernel(list(backends), set_priority=True) if backends else nullcontext():
                output = F.scaled_dot_product_attention(
                    xq, xk.transpose(1, 2), xv.transpose(1, 2),
                    dropout_p=dropout_p, is_causal=q_len > 1, enable_gqa=self.n_rep > 1,
                )
        else:
            # 对于键和值，需重复复制n_rep次
            xk, xv = repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2)
            # 因果掩码：query 行 i 对应绝对位置 offset+i，只能看 key<=offset+i
            # 形状必须是 (q_len, kv_len)，修复 cache 续写时误用 q_len x q_len 的经典 bug
            mask = torch.ones(q_len, kv_len, device=x.device, dtype=torch.bool).tril(diagonal=offset)
            mask = mask.view(1, 1, q_len, kv_len)
            if key_mask is not None:
                mask = mask & key_mask[:, None, None, :]
            if use_sdpa:
                output = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=mask, dropout_p=dropout_p)
            else:
                scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
                scores = scores.masked_fill(~mask, float("-inf"))
                scores = F.softmax(scores.float(), dim=-1).type_as(xq)
                output = self.attn_dropout(scores) @ xv

        # 恢复输出形状并进行输出投影及残差dropout
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.wo(output))
        return output, past_kv

     @staticmethod
     def _key_mask(attention_mask, bsz, q_len, kv_len, has_cache):
        """Padding mask over keys as (batch, kv_len) bool, True = attend; None if not given."""
        if attention_mask is None:
            return None
        if attention_mask.dim() != 2:
            raise ValueError(f"attention_mask must be (batch, length), got shape {tuple(attention_mask.shape)}")
        key_mask = attention_mask
        if has_cache and key_mask.shape[-1] == q_len:
            # mask only covers the new chunk; cached past positions are all attendable,
            # so left-pad with ones (NOT right-pad, which would misalign the mask onto
            # the start of the cached prefix instead of the new chunk).
            past_ones = torch.ones(bsz, kv_len - q_len, device=key_mask.device, dtype=key_mask.dtype)
            key_mask = torch.cat([past_ones, key_mask], dim=-1)
        elif key_mask.shape[-1] != kv_len:
            raise ValueError(
                f"attention_mask last dim ({key_mask.shape[-1]}) must equal kv_len "
                f"({kv_len}), or q_len ({q_len}) when a KV cache is present; "
                f"got attention_mask.shape={tuple(attention_mask.shape)}"
            )
        return key_mask != 0


# PyTorch 自己的顺序是 flash 优先，cuDNN 排在 math 之后，不指定永远选不到。H800 PCIe 上
# (16, 12, 2047, 64) 的因果 bf16 前向加反向：cuDNN 1.70 ms，flash 2.63 ms
ATTENTION_BACKENDS = {
    "default": None,
    "cudnn": (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
              SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH),
}


def set_attention_backend(name: str) -> None:
    """Backend order of every model's unmasked attention; a backend that rejects the inputs is skipped."""
    Attention.sdpa_backends = ATTENTION_BACKENDS[name]

# 前馈神经网络模块
class FeedForward(nn.Module):
     def __init__(self, config: LLMConfig):
        super().__init__()
        # 如果hidden_dim未指定，则根据输入维度计算默认值
        if config.hidden_dim is None:
            hidden_dim = 4 * config.dim
            hidden_dim = int(2 * hidden_dim / 3)
            config.hidden_dim = config.multiple_of * ((hidden_dim + config.multiple_of - 1) // config.multiple_of)
        # 两个线性变换以及一个辅助的线性变换
        self.w1 = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.w2 = nn.Linear(config.hidden_dim, config.dim, bias=False)
        self.w3 = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)
     
     def forward(self, x):
        # 使用SiLU激活函数，并结合w1、w3进行非线性变换后经过w2，还加上dropout
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))
     
# Transformer层：包含注意力和前馈网络（这里称为WhetstoneBlock）
class WhetstoneBlock(nn.Module):
     def __init__(self, layer_id: int, config: LLMConfig):
          super().__init__()
          self.n_heads = config.n_heads
          self.dim = config.dim
          self.head_dim = config.dim // config.n_heads
          # 注意力子层
          self.attention = Attention(config)
          self.layer_id = layer_id
          # 两个归一化层：一个用于注意力前，一个用于前馈网络前
          self.attention_norm = RMSNorm(config.dim, eps=config.norm_eps)
          self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
          # 前馈网络
          self.feed_forward = FeedForward(config)
     
     def forward(self, x, pos_cis, past_key_value=None, use_cache=False, attention_mask=None):
          # 先经过归一化和注意力计算
          h_attn, past_kv = self.attention(
            self.attention_norm(x),
            pos_cis,
            past_key_value=past_key_value,
            use_cache=use_cache,
            attention_mask=attention_mask,
          )
          # 残差连接
          h = x + h_attn
          # 再经过前馈网络及归一化后加上残差连接
          out = h + self.feed_forward(self.ffn_norm(h))
          return out, past_kv

# 主模型类，继承自PreTrainedModel
class Whetstone(PreTrainedModel):
     config_class = LLMConfig

     def __init__(self, params: LLMConfig = None):
          self.params = params or LLMConfig()
          super().__init__(params)
          # 初始化词表大小和层数
          self.vocab_size, self.n_layers = params.vocab_size, params.n_layers
          # 词嵌入层
          self.tok_embeddings = nn.Embedding(self.vocab_size, params.dim)
          self.dropout = nn.Dropout(params.dropout)
          # 多层Transformer结构
          self.layers = nn.ModuleList([WhetstoneBlock(l, params) for l in range(self.n_layers)])
          self.norm = RMSNorm(params.dim, eps=params.norm_eps)
          # 输出线性层
          self.output = nn.Linear(params.dim, params.vocab_size, bias=False)
          # 权重共享：将词嵌入层权重和输出层权重绑定
          self.tok_embeddings.weight = self.output.weight
          # 预先计算位置编码，存储为buffer，不参与训练
          self.register_buffer("pos_cis",
                             precompute_pos_cis(dim=params.dim // params.n_heads, end=params.max_seq_len, theta=params.rope_theta),
                             persistent=False)
          self._compiled_loss_fn = None

     def forward_hidden(
         self,
         input_ids: torch.Tensor,
         past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
         use_cache: bool = False,
         attention_mask: Optional[torch.Tensor] = None,
         start_pos: int = 0,
     ):
          past_key_values = past_key_values or [None] * len(self.layers)
          h = self.dropout(self.tok_embeddings(input_ids))
          # F.embedding 不受 autocast 自动降精影响；显式对齐 autocast dtype 可消除 49 次 fp32<->bf16 拷贝
          if torch.is_autocast_enabled(h.device.type):
              h = h.to(torch.get_autocast_dtype(h.device.type))

          seq_len = input_ids.size(1)
          if start_pos + seq_len > self.pos_cis.shape[0]:
              raise ValueError(
                  f"Sequence exceeds RoPE cache: start_pos={start_pos}, seq_len={seq_len}, "
                  f"max_seq_len={self.pos_cis.shape[0]}"
              )
          pos_cis = self.pos_cis[start_pos:start_pos + seq_len]
          past_kvs = []
          for l, layer in enumerate(self.layers):
               h, past_kv = layer(
                    h, pos_cis,
                    past_key_value=past_key_values[l],
                    use_cache=use_cache,
                    attention_mask=attention_mask,
               )
               past_kvs.append(past_kv)
          return self.norm(h), past_kvs

     def compute_loss(
         self,
         input_ids: torch.Tensor,
         targets: torch.Tensor,
         loss_mask: Optional[torch.Tensor] = None,
         ce_chunk_size: int = 2048,
     ) -> torch.Tensor:
          from losses import chunked_cross_entropy

          h, _ = self.forward_hidden(input_ids)
          return chunked_cross_entropy(h, self.output.weight, targets, loss_mask, chunk_size=ce_chunk_size)

     def enable_compiled_loss(self, ce_chunk_size: int = 2048) -> None:
          self._compiled_loss_fn = torch.compile(
              lambda x, y, m: self.compute_loss(x, y, m, ce_chunk_size=ce_chunk_size)
          )

     def forward(self,
                 input_ids: Optional[torch.Tensor] = None,
                 past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                 use_cache: bool = False,
                 attention_mask: Optional[torch.Tensor] = None,
                 targets: Optional[torch.Tensor] = None,
                 loss_mask: Optional[torch.Tensor] = None,
                 ce_chunk_size: int = 2048,
                 **kwargs
                 ):
          if targets is not None:
              if self._compiled_loss_fn is not None:
                  return self._compiled_loss_fn(input_ids, targets, loss_mask)
              return self.compute_loss(input_ids, targets, loss_mask, ce_chunk_size=ce_chunk_size)

          h, past_kvs = self.forward_hidden(
              input_ids,
              past_key_values=past_key_values,
              use_cache=use_cache,
              attention_mask=attention_mask,
              start_pos=kwargs.get('start_pos', 0),
          )
          logits = self.output(h)
          return CausalLMOutputWithPast(
              logits=logits,
              past_key_values=past_kvs
          )
     
     @torch.inference_mode()
     # 生成函数：支持流式生成与一次性生成
     def generate(self, input_ids, eos_token_id=2, max_new_tokens=1024, temperature=0.75, top_p=0.90,
                 stream=False, repetition_penalty=1., use_cache=True, pad_token_id=0, **kwargs):
          if stream:
              return self._stream_generate(input_ids, eos_token_id, max_new_tokens, temperature, top_p, 
                                         repetition_penalty, use_cache, pad_token_id=pad_token_id, **kwargs)
          else:
              # 一次性生成所有token
              result = []
              for token in self._stream_generate(input_ids, eos_token_id, max_new_tokens, temperature, top_p,
                                               repetition_penalty, use_cache, pad_token_id=pad_token_id, **kwargs):
                  result.append(token)
              return result[-1] if result else input_ids
     
     # 内部流式生成函数
     def _stream_generate(self, input_ids, eos_token_id, max_new_tokens, temperature, top_p, 
                         repetition_penalty, use_cache, pad_token_id=0, **kwargs):
        start_len = input_ids.shape[1]
        total_len = start_len
        past_key_values = None
        first_seq = True
        bsz = input_ids.shape[0]
        # 每行是否已经生成过结束符（批量安全：不能对多元素张量调用.item()）
        finished = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)
        
        # 修正循环条件：生成不超过max_new_tokens个新token
        for _ in range(max_new_tokens):
            # 首次调用或未使用缓存时，传入整个序列
            if first_seq or not use_cache:
                out = self(input_ids, past_key_values=past_key_values, use_cache=use_cache, **kwargs)
                first_seq = False
            else:
                # 仅传入最后一个token，同时更新start_pos
                out = self(input_ids[:, -1:], past_key_values=past_key_values, use_cache=use_cache,
                          start_pos=total_len-1, **kwargs)
            
            # 取出最后一步的logits及更新后的KV缓存
            logits = out.logits[:, -1, :]
            past_key_values = out.past_key_values
            
            # 重复惩罚：序列里出现过的token，正logit除以系数、负logit乘以系数（与HF一致）；
            # 负logit也做除法反而会把它抬高
            if repetition_penalty != 1.0:
                seen = torch.gather(logits, 1, input_ids)
                seen = torch.where(seen < 0, seen * repetition_penalty, seen / repetition_penalty)
                logits = logits.scatter(1, input_ids, seen)
            
            # 温度缩放
            if temperature > 0:
                logits = logits / temperature
                # 如果设置了top_p采样，则进行核采样处理
                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    
                    # 移除累积概率超过top_p的token
                    sorted_indices_to_remove = cumulative_probs > top_p
                    # 保留第一个超过阈值的token
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = False
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float('Inf')
                
                # 根据采样后的概率分布选取下一个token
                probs = F.softmax(logits, dim=-1)
                input_ids_next = torch.multinomial(probs, num_samples=1)
            else:
                # 贪婪解码
                input_ids_next = torch.argmax(logits, dim=-1, keepdim=True)
            
            # 已经结束的行，本步强制输出pad_token_id，未结束的行保留采样结果
            # （对刚刚命中结束符的行，本步仍输出真实的结束符token，从下一步才开始pad）
            if finished.any():
                pad_fill = torch.full_like(input_ids_next, pad_token_id)
                input_ids_next = torch.where(finished.unsqueeze(-1), pad_fill, input_ids_next)

            # 将新token拼接到已有序列上
            input_ids = torch.cat((input_ids, input_ids_next), dim=1)
            total_len += 1
            
            # 生成器返回新生成部分
            yield input_ids[:, start_len:]
            
            # 更新每行的结束状态（批量安全：逐元素比较，不对多元素张量调用.item()）
            finished = finished | (input_ids_next.squeeze(-1) == eos_token_id)
            
            # 所有行都已结束，则停止生成
            if finished.all():
                break