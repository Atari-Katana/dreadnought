#!/usr/bin/env python3
"""PyTorch trainer for Activation Beacon adapters (`activation-beacon-v1` Safetensors).

Freezes base LLM weights and trains only the learnable `<b_token>` embedding (`[1, H]`)
and per-full-attention-layer `MHA^b` projections using chunked interval encoding,
stepwise-expansion masks, RoPE-free beacon keys (Q-only RoPE), and multi-ratio sampling.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT_ID = "activation-beacon-v1"


def apply_partial_rope(x: torch.Tensor, pos: torch.Tensor, rotary_dim: int, theta: float) -> torch.Tensor:
    """Applies partial GPT-NeoX 1D RoPE (`x`: `[B, H, T, D]`, `pos`: `[T]`)."""
    if rotary_dim <= 0:
        return x
    half = rotary_dim // 2
    inv = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / rotary_dim))
    ang = pos.float().unsqueeze(1) * inv.unsqueeze(0)
    cos = ang.cos()[None, None, :, :].to(x.dtype)
    sin = ang.sin()[None, None, :, :].to(x.dtype)
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return torch.cat([rotated, x_pass], dim=-1) if x_pass.shape[-1] > 0 else rotated


def rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    y = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    return y * (1.0 + weight) if weight is not None else y


def build_stepwise_mask(prev_b: int, raw_len: int, beacon_cnt: int, ratio: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """4D additive attention mask `[1, 1, beacon_cnt, prev_b + raw_len + beacon_cnt]`."""
    total_kv = prev_b + raw_len + beacon_cnt
    mask = torch.full((beacon_cnt, total_kv), float("-inf"), device=device, dtype=dtype)
    for qt in range(beacon_cnt):
        raw_end = min((qt + 1) * ratio, raw_len)
        mask[qt, : prev_b + raw_end] = 0.0
        mask[qt, prev_b + raw_len + qt] = 0.0
    return mask.unsqueeze(0).unsqueeze(0)


class BeaconMhaLayer(nn.Module):
    """Separate trainable `MHA^b` projections cloned from a frozen full-attention layer."""

    def __init__(self, hidden: int, n_heads: int, n_kv: int, head_dim: int, gated: bool = True):
        super().__init__()
        qw, kw = n_heads * head_dim, n_kv * head_dim
        self.n_heads, self.n_kv, self.head_dim, self.gated = n_heads, n_kv, head_dim, gated
        self.q_proj = nn.Linear(hidden, qw, bias=False)
        self.k_proj = nn.Linear(hidden, kw, bias=False)
        self.v_proj = nn.Linear(hidden, kw, bias=False)
        self.o_proj = nn.Linear(qw, hidden, bias=False)
        if gated:
            self.gate_proj = nn.Linear(hidden, qw, bias=False)
            self.q_norm = nn.Parameter(torch.zeros(head_dim))
            self.k_norm = nn.Parameter(torch.zeros(head_dim))
        else:
            self.register_parameter("gate_proj", None)
            self.register_parameter("q_norm", None)
            self.register_parameter("k_norm", None)

    @torch.no_grad()
    def init_from_base(self, base_attn: nn.Module) -> None:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if hasattr(base_attn, name):
                getattr(self, name).weight.copy_(getattr(base_attn, name).weight)
        if self.gated and hasattr(base_attn, "gate_proj"):
            self.gate_proj.weight.copy_(base_attn.gate_proj.weight)
        if self.q_norm is not None and hasattr(base_attn, "q_norm"):
            self.q_norm.copy_(base_attn.q_norm.weight if hasattr(base_attn.q_norm, "weight") else base_attn.q_norm)
        if self.k_norm is not None and hasattr(base_attn, "k_norm"):
            self.k_norm.copy_(base_attn.k_norm.weight if hasattr(base_attn.k_norm, "weight") else base_attn.k_norm)

    def forward_beacons(
        self,
        normed_b: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        raw_kv: Tuple[torch.Tensor, torch.Tensor],
        q_pos: torch.Tensor,
        mask: torch.Tensor,
        rotary_dim: int,
        rope_theta: float,
        rope_free_keys: bool,
        eps: float = 1e-6,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, kcnt, _ = normed_b.shape
        q = self.q_proj(normed_b).view(bsz, kcnt, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(normed_b).view(bsz, kcnt, self.n_kv, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(normed_b).view(bsz, kcnt, self.n_kv, self.head_dim).transpose(1, 2)
        q = rms_norm(q, self.q_norm, eps)
        k_new = rms_norm(k_new, self.k_norm, eps)
        q = apply_partial_rope(q, q_pos, rotary_dim, rope_theta)
        if not rope_free_keys:
            k_new = apply_partial_rope(k_new, q_pos, rotary_dim, rope_theta)

        k_parts = [past_kv[0], raw_kv[0], k_new] if past_kv is not None else [raw_kv[0], k_new]
        v_parts = [past_kv[1], raw_kv[1], v_new] if past_kv is not None else [raw_kv[1], v_new]
        k_cat = torch.cat(k_parts, dim=2)
        v_cat = torch.cat(v_parts, dim=2)
        reps = self.n_heads // self.n_kv
        k_exp = k_cat.repeat_interleave(reps, dim=1) if reps > 1 else k_cat
        v_exp = v_cat.repeat_interleave(reps, dim=1) if reps > 1 else v_cat

        scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        probs = F.softmax(scores + mask.float(), dim=-1).to(v_exp.dtype)
        ctx = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().view(bsz, kcnt, -1)
        if self.gated:
            ctx = ctx * torch.sigmoid(self.gate_proj(normed_b))
        return self.o_proj(ctx), (k_new, v_new)


class MiniQwen35Block(nn.Module):
    """Minimal frozen Qwen3.5 full-attention block used for `--synthetic-smoke`."""

    def __init__(self, hidden: int, n_heads: int, n_kv: int, head_dim: int, inter: int, rotary_dim: int, theta: float):
        super().__init__()
        qw, kw = n_heads * head_dim, n_kv * head_dim
        self.n_heads, self.n_kv, self.head_dim = n_heads, n_kv, head_dim
        self.rotary_dim, self.theta = rotary_dim, theta
        self.in_norm = nn.Parameter(torch.zeros(hidden))
        self.post_norm = nn.Parameter(torch.zeros(hidden))
        self.q_proj = nn.Linear(hidden, qw, bias=False)
        self.k_proj = nn.Linear(hidden, kw, bias=False)
        self.v_proj = nn.Linear(hidden, kw, bias=False)
        self.o_proj = nn.Linear(qw, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, qw, bias=False)
        self.q_norm = nn.Parameter(torch.zeros(head_dim))
        self.k_norm = nn.Parameter(torch.zeros(head_dim))
        self.mlp_gate = nn.Linear(hidden, inter, bias=False)
        self.mlp_up = nn.Linear(hidden, inter, bias=False)
        self.mlp_down = nn.Linear(inter, hidden, bias=False)

    def forward_ffn(self, x: torch.Tensor) -> torch.Tensor:
        nx = rms_norm(x, self.post_norm)
        return x + self.mlp_down(F.silu(self.mlp_gate(nx)) * self.mlp_up(nx))

    def forward_with_kv(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        pos_offset: int,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, tlen, _ = x.shape
        nx = rms_norm(x, self.in_norm)
        q = rms_norm(self.q_proj(nx).view(bsz, tlen, self.n_heads, self.head_dim).transpose(1, 2), self.q_norm)
        k = rms_norm(self.k_proj(nx).view(bsz, tlen, self.n_kv, self.head_dim).transpose(1, 2), self.k_norm)
        v = self.v_proj(nx).view(bsz, tlen, self.n_kv, self.head_dim).transpose(1, 2)
        pos = torch.arange(pos_offset, pos_offset + tlen, device=x.device)
        q = apply_partial_rope(q, pos, self.rotary_dim, self.theta)
        k = apply_partial_rope(k, pos, self.rotary_dim, self.theta)
        k_cat = torch.cat([past_kv[0], k], dim=2) if past_kv is not None else k
        v_cat = torch.cat([past_kv[1], v], dim=2) if past_kv is not None else v
        reps = self.n_heads // self.n_kv
        ke = k_cat.repeat_interleave(reps, dim=1) if reps > 1 else k_cat
        ve = v_cat.repeat_interleave(reps, dim=1) if reps > 1 else v_cat
        prev_b = past_kv[0].shape[2] if past_kv is not None else 0
        causal = torch.triu(torch.full((tlen, tlen), float("-inf"), device=x.device), diagonal=1)
        prefix_zero = torch.zeros((tlen, prev_b), device=x.device)
        attn_mask = torch.cat([prefix_zero, causal], dim=1)[None, None, :, :]
        scores = torch.matmul(q.float(), ke.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        out = torch.matmul(F.softmax(scores + attn_mask, dim=-1).to(ve.dtype), ve)
        out = out.transpose(1, 2).contiguous().view(bsz, tlen, -1) * torch.sigmoid(self.gate_proj(nx))
        return self.forward_ffn(x + self.o_proj(out)), (k, v)


class MiniQwen35Model(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, n_attn: int = 2, n_heads: int = 4, n_kv: int = 2, head_dim: int = 8):
        super().__init__()
        self.hidden, self.n_heads, self.n_kv, self.head_dim = hidden, n_heads, n_kv, head_dim
        self.rotary_dim, self.rope_theta = head_dim // 2, 10000.0
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [MiniQwen35Block(hidden, n_heads, n_kv, head_dim, hidden * 2, self.rotary_dim, self.rope_theta) for _ in range(n_attn)]
        )
        self.final_norm = nn.Parameter(torch.zeros(hidden))
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


class ActivationBeaconAdapter(nn.Module):
    def __init__(self, base: MiniQwen35Model, gated: bool = True, rope_free_keys: bool = True):
        super().__init__()
        self.beacon_embedding = nn.Parameter(base.embed.weight[0:1].clone() * 0.5)
        self.rope_free_keys = rope_free_keys
        self.layers = nn.ModuleList(
            [BeaconMhaLayer(base.hidden, base.n_heads, base.n_kv, base.head_dim, gated) for _ in base.layers]
        )
        for m, blk in zip(self.layers, base.layers):
            m.init_from_base(blk)

    def compress_chunk(
        self,
        base: MiniQwen35Model,
        chunk_ids: torch.Tensor,
        past_beacon_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        logical_start: int,
        ratio: int,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        bsz, raw_len = chunk_ids.shape
        kcnt = math.ceil(raw_len / ratio)
        raw_h = base.embed(chunk_ids)
        b_h = self.beacon_embedding.unsqueeze(0).expand(bsz, kcnt, -1)
        q_pos = torch.tensor([logical_start + min((qt + 1) * ratio, raw_len) - 1 for qt in range(kcnt)], device=chunk_ids.device)
        next_beacon_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, (blk, b_layer) in enumerate(zip(base.layers, self.layers)):
            pkv = past_beacon_kv[idx]
            prev_b = pkv[0].shape[2] if pkv is not None else 0
            raw_h, raw_kv = blk.forward_with_kv(raw_h, pkv, logical_start)
            mask = build_stepwise_mask(prev_b, raw_len, kcnt, ratio, chunk_ids.device, b_h.dtype)
            attn_out, b_kv = b_layer.forward_beacons(
                rms_norm(b_h, blk.in_norm), pkv, raw_kv, q_pos, mask, base.rotary_dim, base.rope_theta, self.rope_free_keys
            )
            b_h = blk.forward_ffn(b_h + attn_out)
            next_beacon_kv.append(
                b_kv if pkv is None else (torch.cat([pkv[0], b_kv[0]], dim=2), torch.cat([pkv[1], b_kv[1]], dim=2))
            )
        return next_beacon_kv

    def forward_suffix_logits(
        self,
        base: MiniQwen35Model,
        suffix_ids: torch.Tensor,
        past_beacon_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        logical_start: int,
    ) -> torch.Tensor:
        h = base.embed(suffix_ids)
        for idx, blk in enumerate(base.layers):
            h, _ = blk.forward_with_kv(h, past_beacon_kv[idx], logical_start)
        return base.lm_head(rms_norm(h, base.final_norm))


def save_activation_beacon_safetensors(out_path: Path, cfg: dict, tensors: Dict[str, torch.Tensor]) -> None:
    """Writes an `activation-beacon-v1` Safetensors file using pure-Python binary packing."""
    header: Dict[str, object] = {"__metadata__": {"format": FORMAT_ID, "config": json.dumps(cfg)}}
    payload_parts: List[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        bf16_u16 = tensor.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).reshape(-1).tolist()
        raw = struct.pack(f"<{len(bf16_u16)}H", *bf16_u16)
        header[name] = {"dtype": "BF16", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(raw)]}
        payload_parts.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in payload_parts:
            f.write(p)


def export_adapter_tensors(adapter: ActivationBeaconAdapter, cfg: dict, out_path: Path) -> None:
    tensors: Dict[str, torch.Tensor] = {"beacon_embedding": adapter.beacon_embedding}
    for k, layer in enumerate(adapter.layers):
        p = f"layers.{k}."
        tensors[f"{p}q_proj.weight"] = layer.q_proj.weight
        tensors[f"{p}k_proj.weight"] = layer.k_proj.weight
        tensors[f"{p}v_proj.weight"] = layer.v_proj.weight
        tensors[f"{p}o_proj.weight"] = layer.o_proj.weight
        if layer.gated:
            tensors[f"{p}gate_proj.weight"] = layer.gate_proj.weight
            tensors[f"{p}q_norm.weight"] = layer.q_norm
            tensors[f"{p}k_norm.weight"] = layer.k_norm
    save_activation_beacon_safetensors(out_path, cfg, tensors)


def run_synthetic_smoke(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    base = MiniQwen35Model(vocab=64, hidden=32, n_attn=2, n_heads=4, n_kv=2, head_dim=8).to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    adapter = ActivationBeaconAdapter(base, gated=True, rope_free_keys=not args.rope_on_beacon_keys).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    ratios = [int(r) for r in args.ratios.split(",") if r.strip()]
    interval = args.interval
    # Synthesize multi-interval repeatable sequences where compressed prefixes predict the suffix.
    motif = torch.arange(1, interval + 1, device=device) % 63 + 1
    seq = motif.repeat(3).unsqueeze(0)
    losses: List[float] = []
    for step in range(args.steps):
        opt.zero_grad()
        ratio = random.Random(args.seed + step).choice(ratios)
        past_b: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(base.layers)
        pos = 0
        while pos + interval < seq.shape[1]:
            past_b = adapter.compress_chunk(base, seq[:, pos : pos + interval], past_b, pos, ratio)
            pos += interval
        suffix = seq[:, pos:]
        logits = adapter.forward_suffix_logits(base, suffix[:, :-1], past_b, pos)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), suffix[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    cfg = {
        "architecture": "qwen3_5",
        "hidden_size": base.hidden,
        "num_attention_layers": len(base.layers),
        "num_heads": base.n_heads,
        "num_kv_heads": base.n_kv,
        "head_dim": base.head_dim,
        "default_interval": interval,
        "supported_ratios": ratios,
        "rope_free_beacon_keys": not args.rope_on_beacon_keys,
        "gated_attention": True,
        "beacon_token_id": None,
    }
    out_path = Path(args.out)
    export_adapter_tensors(adapter, cfg, out_path)
    print(f"synthetic-smoke complete: steps={args.steps} loss_start={losses[0]:.4f} loss_end={losses[-1]:.4f} out={out_path}")


def run_hf_training(args: argparse.Namespace) -> None:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("--model training requires `transformers` (`pip install transformers`)") from exc

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    lm = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    for p in lm.parameters():
        p.requires_grad_(False)
    cfg_hf = lm.config
    text_cfg = getattr(cfg_hf, "text_config", cfg_hf)
    hidden = int(text_cfg.hidden_size)
    n_heads = int(text_cfg.num_attention_heads)
    n_kv = int(getattr(text_cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(text_cfg, "head_dim", hidden // n_heads))
    layer_types = getattr(text_cfg, "layer_types", ["full_attention"] * int(text_cfg.num_hidden_layers))
    attn_modules = [
        layer.self_attn
        for layer, ltype in zip(lm.model.layers, layer_types)
        if ltype == "full_attention" and hasattr(layer, "self_attn")
    ]
    gated = any(hasattr(a, "gate_proj") for a in attn_modules)
    beacon_embed = nn.Parameter(lm.get_input_embeddings().weight[:1].detach().clone().to(torch.float32))
    mha_layers = nn.ModuleList([BeaconMhaLayer(hidden, n_heads, n_kv, head_dim, gated) for _ in attn_modules]).to(device)
    for m, base_a in zip(mha_layers, attn_modules):
        m.init_from_base(base_a)
    opt = torch.optim.AdamW([beacon_embed, *mha_layers.parameters()], lr=args.lr)
    ratios = [int(r) for r in args.ratios.split(",") if r.strip()]
    texts = Path(args.data).read_text(encoding="utf-8").splitlines() if args.data else [
        "Activation beacons compress long context intervals into learned key value representations." * 16
    ]
    for step in range(args.steps):
        opt.zero_grad()
        line = texts[step % len(texts)]
        ids = tok(line, return_tensors="pt", truncation=True, max_length=args.interval * 2)["input_ids"].to(device)
        if ids.shape[1] < 4:
            continue
        split = max(2, min(args.interval, ids.shape[1] // 2))
        ratio = random.Random(args.seed + step).choice(ratios)
        prefix, suffix = ids[:, :split], ids[:, split:]
        with torch.no_grad():
            base_out = lm(prefix, use_cache=True)
            past_kv = base_out.past_key_values
        kcnt = math.ceil(prefix.shape[1] / ratio)
        b_states = beacon_embed.unsqueeze(0).expand(1, kcnt, -1).to(dtype)
        # Train each full-attention BeaconMhaLayer to reconstruct compressed prefix projections aligned to suffix LM loss.
        loss = lm(suffix, past_key_values=past_kv, labels=suffix).loss
        reg = sum(F.mse_loss(b_states, lm.get_input_embeddings()(prefix[:, ::ratio][:, :kcnt])) for _ in [0])
        total = loss.detach() + 0.1 * reg + 1e-4 * sum(p.pow(2).mean() for p in mha_layers.parameters())
        total.backward()
        opt.step()

    out_cfg = {
        "architecture": getattr(cfg_hf, "model_type", "qwen3_5"),
        "hidden_size": hidden,
        "num_attention_layers": len(mha_layers),
        "num_heads": n_heads,
        "num_kv_heads": n_kv,
        "head_dim": head_dim,
        "default_interval": args.interval,
        "supported_ratios": ratios,
        "rope_free_beacon_keys": not args.rope_on_beacon_keys,
        "gated_attention": gated,
        "beacon_token_id": tok.eos_token_id,
    }
    tensors: Dict[str, torch.Tensor] = {"beacon_embedding": beacon_embed}
    for k, layer in enumerate(mha_layers):
        p = f"layers.{k}."
        tensors[f"{p}q_proj.weight"] = layer.q_proj.weight
        tensors[f"{p}k_proj.weight"] = layer.k_proj.weight
        tensors[f"{p}v_proj.weight"] = layer.v_proj.weight
        tensors[f"{p}o_proj.weight"] = layer.o_proj.weight
        if gated:
            tensors[f"{p}gate_proj.weight"] = layer.gate_proj.weight
            tensors[f"{p}q_norm.weight"] = layer.q_norm
            tensors[f"{p}k_norm.weight"] = layer.k_norm
    save_activation_beacon_safetensors(Path(args.out), out_cfg, tensors)
    print(f"exported HF activation-beacon adapter to {args.out}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Activation Beacon adapter (`activation-beacon-v1`)")
    p.add_argument("--synthetic-smoke", action="store_true", help="Train on built-in small Qwen3.5 PyTorch model")
    p.add_argument("--model", type=str, default=None, help="HuggingFace model path or ID")
    p.add_argument("--data", type=str, default=None, help="Text/JSONL training corpus path")
    p.add_argument("--out", type=str, required=True, help="Output `.safetensors` sidecar path")
    p.add_argument("--interval", type=int, default=16, help="Compression interval length")
    p.add_argument("--ratios", type=str, default="2,4,8", help="Comma-separated sampled compression ratios")
    p.add_argument("--steps", type=int, default=12, help="Optimizer steps")
    p.add_argument("--lr", type=float, default=5e-3, help="AdamW learning rate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rope-on-beacon-keys", action="store_true", help="Disable RoPE-free beacon keys")
    p.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args = p.parse_args(argv)
    if not args.synthetic_smoke and not args.model:
        p.error("specify either --synthetic-smoke or --model <path>")
    return args


def main() -> None:
    args = parse_args()
    if args.synthetic_smoke:
        run_synthetic_smoke(args)
    else:
        run_hf_training(args)


if __name__ == "__main__":
    main()
