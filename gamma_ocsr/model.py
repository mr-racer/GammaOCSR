"""ODAN-OCSR v1 Architecture:
- Vision Encoder: Pretrained `ConvNeXt-Small` (stages 0..2, stride=16, dim=384) + Stride-8 -> Stride-16 High-Freq FPN with GRN
- Native Dynamic Aspect Ratio + Explicit 2D Fourier Coordinates injected into EVERY Decoder Cross-Attention layer's Keys
- Decoder: 8-layer Pre-RMSNorm Transformer (`d_model=384`, `8` heads, `1D RoPE` on causal self-attention, `SwiGLU` FFN `1024`)
- Decoupled MolSight Auxiliary Heads (0 extra tokens, 0 latency overhead):
  1) `ChemCountHead` on Encoder pooled features: predicts `log1p([C, N, O, F, P_S, Hal, Metal, Rings])`
  2) `AtomCoordConfHead` on Decoder hidden states: predicts `(x_t, y_t) in [0, 1]^2` + per-atom confidence logit `c_t`
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (self.dim,), w, self.eps)
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class GRN2d(nn.Module):
    """Global Response Normalization from ConvNeXt-V2: prevents channel collapse on white-background line drawings."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x.float(), p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        return x + (self.gamma.float() * (x.float() * nx) + self.beta.float()).to(x.dtype)


class Fourier2DPosEmbed(nn.Module):
    """Continuous 2D Fourier spatial encoding `(x/W, y/H) in [0, 1]^2 -> d_model` for arbitrary aspect ratios."""

    def __init__(self, d_model: int = 384, num_bands: int = 16):
        super().__init__()
        self.num_bands = num_bands
        freqs = 2.0 ** torch.linspace(0.0, 5.0, num_bands) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = num_bands * 4 + 2
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, h_grid: int, w_grid: int, valid_hw: Optional[torch.Tensor], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return `(B, h_grid * w_grid, d_model)` normalized 2D positional encodings."""
        B = valid_hw.shape[0] if valid_hw is not None else 1
        ys = (torch.arange(h_grid, device=device, dtype=torch.float32) + 0.5).view(1, h_grid, 1).expand(B, h_grid, w_grid)
        xs = (torch.arange(w_grid, device=device, dtype=torch.float32) + 0.5).view(1, 1, w_grid).expand(B, h_grid, w_grid)
        if valid_hw is not None:
            vh = valid_hw[:, 0].float().clamp_min(1.0).view(B, 1, 1)
            vw = valid_hw[:, 1].float().clamp_min(1.0).view(B, 1, 1)
        else:
            vh = torch.full((B, 1, 1), float(h_grid), device=device)
            vw = torch.full((B, 1, 1), float(w_grid), device=device)

        xn = (xs / vw).clamp(0.0, 1.0)
        yn = (ys / vh).clamp(0.0, 1.0)
        ang_x = xn.unsqueeze(-1) * self.freqs
        ang_y = yn.unsqueeze(-1) * self.freqs
        feat = torch.cat(
            [xn.unsqueeze(-1), yn.unsqueeze(-1), ang_x.sin(), ang_x.cos(), ang_y.sin(), ang_y.cos()],
            dim=-1,
        ).view(B, h_grid * w_grid, -1)
        return self.proj(feat.to(dtype))


class ConvNeXtSmallStride16Encoder(nn.Module):
    """ConvNeXt-Small stages 0..2 (`stride=16`, `dim=384`) + Stride-8 high-freq FPN fusion for crisp subscripts & wedges."""

    def __init__(self, d_model: int = 384, pretrained_ckpt: Optional[Path] = None):
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_small.fb_in22k_ft_in1k_384",
            pretrained=False,
            features_only=True,
            out_indices=(1, 2),  # stage 1: (192, H/8, W/8), stage 2: (384, H/16, W/16)
        )
        if pretrained_ckpt is not None and Path(pretrained_ckpt).is_file():
            sd = torch.load(pretrained_ckpt, map_location="cpu", weights_only=True)
            if "state_dict" in sd:
                sd = sd["state_dict"]
            self.backbone.load_state_dict(sd, strict=True)

        # Fuse crisp stride-8 typography/wedge map into stride-16 tokens (`0` extra token count!)
        self.s8_down = nn.Sequential(
            nn.Conv2d(192, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(24, d_model),
            nn.GELU(),
            GRN2d(d_model),
        )
        # Initialize FPN residual gate near 0.15 so pretrained stage-2 features start smooth
        self.s8_gate = nn.Parameter(torch.tensor(0.15))
        self.out_norm = RMSNorm(d_model)
        self.pos_2d = Fourier2DPosEmbed(d_model=d_model)

        # Decoupled MolSight-style Global Composition Counter Head: [C, N, O, F, P_S, Hal, Metal, Rings]
        self.chem_count_head = nn.Sequential(
            nn.Linear(d_model, 192),
            nn.GELU(),
            nn.Linear(192, 8),
        )

    def freeze_early_stages(self, freeze: bool = True) -> None:
        """Lifehack #4: freeze stem + stages 0..1 during initial decoder warmup so random cross-attn grads don't corrupt stroke filters."""
        for name, p in self.backbone.named_parameters():
            if name.startswith(("stem", "stages_0", "stages_1")):
                p.requires_grad_(not freeze)

    def forward(
        self,
        pixel_values: torch.Tensor,
        valid_grid_hw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Return `(vis_tokens, pos_2d, vis_pad_mask, pred_chem_counts_log1p)`."""
        f8, f16 = self.backbone(pixel_values)
        s8_fused = self.s8_down(f8)
        feat = f16 + self.s8_gate.to(f16.dtype) * s8_fused  # (B, 384, H16, W16)

        B, C, H16, W16 = feat.shape
        tokens = self.out_norm(feat.flatten(2).transpose(1, 2).contiguous())  # (B, N, 384)
        pos = self.pos_2d(H16, W16, valid_grid_hw, feat.device, tokens.dtype)

        vis_pad_mask: Optional[torch.Tensor] = None
        if valid_grid_hw is not None:
            ys = torch.arange(H16, device=feat.device).view(1, H16, 1)
            xs = torch.arange(W16, device=feat.device).view(1, 1, W16)
            valid2d = (ys < valid_grid_hw[:, 0].view(B, 1, 1)) & (xs < valid_grid_hw[:, 1].view(B, 1, 1))
            vis_pad_mask = ~valid2d.view(B, H16 * W16)  # True = padded
            valid_f = (~vis_pad_mask).float().unsqueeze(-1)
            pooled = (tokens.float() * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        else:
            pooled = tokens.float().mean(dim=1)

        pred_counts = self.chem_count_head(pooled.to(tokens.dtype))
        return tokens, pos, vis_pad_mask, pred_counts


def _apply_1d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 1D Rotary Position Embedding to `(B, H, T, D)`."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    rx1 = x1 * cos - x2 * sin
    rx2 = x1 * sin + x2 * cos
    return torch.stack((rx1, rx2), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int = 384, ffn_dim: int = 1024, dropout: float = 0.05):
        super().__init__()
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self._w_gate_up: Optional[torch.Tensor] = None

    def fuse_gate_up(self) -> None:
        """Pack `w_gate` and `w_up` into one contiguous matrix (0 extra VRAM, 1 GEMM instead of 2)."""
        ffn_dim = self.w_gate.out_features
        gu = torch.cat([self.w_gate.weight.data, self.w_up.weight.data], dim=0).contiguous()
        self.w_gate.weight = nn.Parameter(gu[:ffn_dim], requires_grad=False)
        self.w_up.weight = nn.Parameter(gu[ffn_dim:], requires_grad=False)
        self._w_gate_up = gu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self._w_gate_up
        if gu is not None and not self.training and gu.device == x.device and gu.dtype == x.dtype:
            gate, up = F.linear(x, gu).chunk(2, dim=-1)
            return self.w_down(F.silu(gate) * up)
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


class OdanDecoderLayer(nn.Module):
    def __init__(self, d_model: int = 384, n_heads: int = 8, ffn_dim: int = 1024, dropout: float = 0.05):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_self = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.q_cross = nn.Linear(d_model, d_model, bias=False)
        self.k_cross = nn.Linear(d_model, d_model, bias=False)
        self.v_cross = nn.Linear(d_model, d_model, bias=False)
        self.o_cross = nn.Linear(d_model, d_model, bias=False)

        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim, dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        vis_tokens: Optional[torch.Tensor] = None,
        vis_pos: Optional[torch.Tensor] = None,
        vis_key_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_1d_rope(q.transpose(1, 2), rope_cos, rope_sin)
        k = _apply_1d_rope(k.transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            if "self_k" in kv_cache:
                k = torch.cat([kv_cache["self_k"], k], dim=2)
                v = torch.cat([kv_cache["self_v"], v], dim=2)
            kv_cache["self_k"] = k
            kv_cache["self_v"] = v
            attn_self = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        else:
            attn_self = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
        x = x + self.o_self(attn_self.transpose(1, 2).contiguous().view(B, T, D))

        # Cross-attention with explicit 2D spatial position injected into Keys at EVERY layer (skipped cleanly in pure text LM pretraining!)
        if vis_tokens is not None and vis_pos is not None:
            hc = self.norm2(x)
            qc = self.q_cross(hc).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            if kv_cache is not None and "cross_k" in kv_cache:
                kc = kv_cache["cross_k"]
                vc = kv_cache["cross_v"]
            else:
                kc = self.k_cross(vis_tokens + vis_pos).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
                vc = self.v_cross(vis_tokens).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
                if kv_cache is not None:
                    kv_cache["cross_k"] = kc
                    kv_cache["cross_v"] = vc

            attn_mask = None
            if vis_key_mask is not None:
                attn_mask = (~vis_key_mask).view(B, 1, 1, -1)
            attn_cross = F.scaled_dot_product_attention(
                qc, kc, vc, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
            )
            x = x + self.o_cross(attn_cross.transpose(1, 2).contiguous().view(B, T, D))

        x = x + self.ffn(self.norm3(x))
        return x


class OdanOCSRModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.05,
        max_seq_len: int = 512,
        pretrained_backbone: Optional[Path] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.head_dim = d_model // n_heads

        self.encoder = ConvNeXtSmallStride16Encoder(d_model=d_model, pretrained_ckpt=pretrained_backbone)
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([OdanDecoderLayer(d_model, n_heads, ffn_dim, dropout) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # Tied input/output embeddings

        # Decoupled MolSight Auxiliary Atom Coordinate & Confidence Head: predicts `(x_t, y_t, c_logit_t)`
        self.coord_conf_head = nn.Sequential(
            nn.Linear(d_model, 192),
            nn.GELU(),
            nn.Linear(192, 3),
        )

        # Precompute 1D RoPE frequencies
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, self.head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, self.head_dim // 2), persistent=False)
        self._init_decoder_weights()

    def _init_decoder_weights(self) -> None:
        """Standard GPT/Llama std=0.02 init on decoder & tied embeddings so step-0 logits start at ~O(1) (CE ~ ln(V))."""
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
        for mod in self.layers.modules():
            if isinstance(mod, nn.Linear):
                nn.init.trunc_normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        for layer in self.layers:
            nn.init.normal_(layer.o_cross.weight, mean=0.0, std=0.005)
        for mod in self.coord_conf_head.modules():
            if isinstance(mod, nn.Linear):
                nn.init.trunc_normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward_decoder(
        self,
        input_ids: torch.Tensor,
        vis_tokens: Optional[torch.Tensor] = None,
        vis_pos: Optional[torch.Tensor] = None,
        vis_pad_mask: Optional[torch.Tensor] = None,
        start_pos: int = 0,
        kv_caches: Optional[List[Dict[str, torch.Tensor]]] = None,
        neftune_alpha: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)
        if self.training and neftune_alpha > 0.0:
            mag = neftune_alpha / math.sqrt(T * self.d_model)
            x = x + torch.empty_like(x).uniform_(-mag, mag)

        cos = self.rope_cos[:, :, start_pos : start_pos + T, :].to(x.dtype)
        sin = self.rope_sin[:, :, start_pos : start_pos + T, :].to(x.dtype)

        for i, layer in enumerate(self.layers):
            cache_i = kv_caches[i] if kv_caches is not None else None
            x = layer(x, cos, sin, vis_tokens, vis_pos, vis_pad_mask, cache_i)

        h = self.final_norm(x)
        logits = self.lm_head(h)
        cc = self.coord_conf_head(h)
        pred_xy = torch.sigmoid(cc[..., :2])
        pred_conf_logit = cc[..., 2]
        return logits, pred_xy, pred_conf_logit

    def forward(
        self,
        pixel_values: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        valid_grid_hw: Optional[torch.Tensor] = None,
        neftune_alpha: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        vis_tokens, vis_pos, vis_pad_mask, pred_counts = self.encoder(pixel_values, valid_grid_hw)
        logits, pred_xy, pred_conf_logit = self.forward_decoder(
            decoder_input_ids, vis_tokens, vis_pos, vis_pad_mask, start_pos=0, kv_caches=None, neftune_alpha=neftune_alpha
        )
        return {
            "logits": logits,
            "pred_xy": pred_xy,
            "pred_conf_logit": pred_conf_logit,
            "pred_counts": pred_counts,
        }

    @torch.inference_mode()
    def generate_greedy(
        self,
        pixel_values: torch.Tensor,
        bos_id: int,
        prefix_id: int,
        eos_id: int,
        max_new_tokens: int = 320,
        valid_grid_hw: Optional[torch.Tensor] = None,
    ) -> Tuple[List[List[int]], List[List[Tuple[float, float]]], torch.Tensor]:
        """Fast KV-cached greedy decoding returning `(token_ids, predicted_xy_per_step, min_token_prob)`."""
        B = pixel_values.shape[0]
        device = pixel_values.device
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
        with amp_ctx:
            vis_tokens, vis_pos, vis_pad_mask, _ = self.encoder(pixel_values, valid_grid_hw)

            kv_caches: List[Dict[str, torch.Tensor]] = [{} for _ in range(self.n_layers)]
            cur = torch.tensor([[bos_id, prefix_id]] * B, dtype=torch.long, device=device)

            logits, pred_xy, conf_logit = self.forward_decoder(cur, vis_tokens, vis_pos, vis_pad_mask, start_pos=0, kv_caches=kv_caches)
            next_logits = logits[:, -1, :].float()
            probs = F.softmax(next_logits, dim=-1)
            max_p, next_tok = probs.max(dim=-1)
            c_prob0 = torch.sigmoid(conf_logit[:, -1].float())

            seqs = [[bos_id, prefix_id, int(next_tok[b].item())] for b in range(B)]
            xy_traces = [[(0.0, 0.0), (0.0, 0.0), (float(pred_xy[b, -1, 0].item()), float(pred_xy[b, -1, 1].item()))] for b in range(B)]
            finished = next_tok.eq(eos_id)
            min_prob = torch.minimum(max_p, c_prob0)

            pos = 2
            for _ in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                step_in = next_tok.unsqueeze(1)
                logits, pred_xy, conf_logit = self.forward_decoder(
                    step_in, vis_tokens, vis_pos, vis_pad_mask, start_pos=pos, kv_caches=kv_caches
                )
                pos += 1
                next_logits = logits[:, -1, :].float()
                probs = F.softmax(next_logits, dim=-1)
                max_p, cand_tok = probs.max(dim=-1)
                c_prob = torch.sigmoid(conf_logit[:, -1].float())
                step_conf = torch.minimum(max_p, c_prob)
                for b in range(B):
                    if not finished[b]:
                        tid = int(cand_tok[b].item())
                        seqs[b].append(tid)
                        xy_traces[b].append((float(pred_xy[b, 0, 0].item()), float(pred_xy[b, 0, 1].item())))
                        if step_conf[b] < min_prob[b]:
                            min_prob[b] = step_conf[b]
                        if tid == eos_id:
                            finished[b] = True
                next_tok = cand_tok

        return seqs, xy_traces, min_prob

    @torch.inference_mode()
    def generate_beam(
        self,
        pixel_values: torch.Tensor,
        bos_id: int,
        prefix_id: int,
        eos_id: int,
        pad_id: int,
        beam_size: int = 4,
        max_new_tokens: int = 288,
        length_penalty: float = 0.65,
        valid_grid_hw: Optional[torch.Tensor] = None,
    ) -> List[List[Tuple[float, List[int], float]]]:
        """Batched KV-cached beam search returning per-image sorted list of `(score, token_ids, min_conf_prob)`."""
        B = pixel_values.shape[0]
        K = beam_size
        device = pixel_values.device
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
        with amp_ctx:
            vis_tokens, vis_pos, vis_pad_mask, _ = self.encoder(pixel_values, valid_grid_hw)
            # Repeat encoder outputs `K` times per batch item: `(B * K, ...)`
            vis_tokens_k = vis_tokens.repeat_interleave(K, dim=0)
            vis_pos_k = vis_pos.repeat_interleave(K, dim=0)
            vis_mask_k = vis_pad_mask.repeat_interleave(K, dim=0) if vis_pad_mask is not None else None

            kv_caches: List[Dict[str, torch.Tensor]] = [{} for _ in range(self.n_layers)]
            cur = torch.tensor([[bos_id, prefix_id]] * (B * K), dtype=torch.long, device=device)
            logits, _, conf_logit = self.forward_decoder(cur, vis_tokens_k, vis_pos_k, vis_mask_k, start_pos=0, kv_caches=kv_caches)

            log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1)  # (B*K, V)
            c_prob0 = torch.sigmoid(conf_logit[:, -1].float())  # (B*K,)
            V = log_probs.shape[-1]

            # At step 0, only beam 0 of each batch item is active so we don't pick K identical tokens!
            beam_scores = torch.full((B, K), -1e9, device=device, dtype=torch.float32)
            beam_scores[:, 0] = 0.0
            total_scores = beam_scores.view(B * K, 1) + log_probs  # (B*K, V)
            top_scores, top_indices = total_scores.view(B, K * V).topk(K, dim=-1)  # (B, K)

            beam_idx = top_indices // V  # (B, K) in 0..K-1
            tok_idx = top_indices % V    # (B, K) in 0..V-1
            flat_beam_origins = (torch.arange(B, device=device).unsqueeze(1) * K + beam_idx).view(-1)

            for layer_cache in kv_caches:
                layer_cache["self_k"] = layer_cache["self_k"].index_select(0, flat_beam_origins)
                layer_cache["self_v"] = layer_cache["self_v"].index_select(0, flat_beam_origins)

            seqs = torch.cat([cur.index_select(0, flat_beam_origins), tok_idx.view(B * K, 1)], dim=1)  # (B*K, 3)
            beam_logprob = top_scores.view(B * K)
            # Track min(token_prob, atom_conf_prob) along beam
            step_tok_p = log_probs.view(B, K, V).gather(2, tok_idx.unsqueeze(-1)).squeeze(-1).exp().view(B * K)
            min_conf = torch.minimum(c_prob0.index_select(0, flat_beam_origins), step_tok_p)

            finished: List[List[Tuple[float, List[int], float]]] = [[] for _ in range(B)]
            active_mask = ~tok_idx.view(B * K).eq(eos_id)
            for b in range(B):
                for k in range(K):
                    idx_bk = b * K + k
                    if not bool(active_mask[idx_bk]):
                        lp = float(beam_logprob[idx_bk].item()) / (1.0 ** length_penalty)
                        finished[b].append((lp, seqs[idx_bk].tolist(), float(min_conf[idx_bk].item())))
                        beam_logprob[idx_bk] = -1e9

            max_denom = (max_new_tokens + 1) ** length_penalty
            pos = 2
            for step_t in range(2, max_new_tokens + 1):
                all_done = True
                for b in range(B):
                    best_act = float(beam_logprob[b * K : (b + 1) * K].max().item())
                    if best_act <= -1e8:
                        continue
                    if len(finished[b]) < K:
                        all_done = False
                        break
                    finished[b].sort(key=lambda x: x[0], reverse=True)
                    if finished[b][K - 1][0] < (best_act / max_denom):
                        all_done = False
                        break
                if all_done:
                    break
                step_in = seqs[:, -1:]
                logits, _, conf_logit = self.forward_decoder(step_in, vis_tokens_k, vis_pos_k, vis_mask_k, start_pos=pos, kv_caches=kv_caches)
                pos += 1
                lprobs = F.log_softmax(logits[:, -1, :].float(), dim=-1)  # (B*K, V)
                c_prob = torch.sigmoid(conf_logit[:, -1].float())  # (B*K,)

                cand_scores = beam_logprob.unsqueeze(1) + lprobs  # (B*K, V)
                top_sc, top_id = cand_scores.view(B, K * V).topk(K * 2, dim=-1)

                new_origins = []
                new_next_toks = []
                new_lps = []
                new_confs = []

                for b in range(B):
                    chosen = 0
                    for cand_pos in range(K * 2):
                        sc_val = float(top_sc[b, cand_pos].item())
                        if sc_val <= -1e8:
                            break
                        raw_id = int(top_id[b, cand_pos].item())
                        k_orig = raw_id // V
                        t_id = raw_id % V
                        orig_flat = b * K + k_orig
                        tok_p = math.exp(max(-30.0, float(lprobs[orig_flat, t_id].item())))
                        upd_conf = min(float(min_conf[orig_flat].item()), float(c_prob[orig_flat].item()), tok_p)
                        if t_id == eos_id:
                            # Only harvest EOS when it genuinely ranks inside Top-K continuations (`cand_pos < K`)!
                            if cand_pos < K:
                                norm_sc = sc_val / ((step_t + 1) ** length_penalty)
                                finished[b].append((norm_sc, seqs[orig_flat].tolist() + [eos_id], upd_conf))
                            continue
                        if chosen < K:
                            new_origins.append(orig_flat)
                            new_next_toks.append(t_id)
                            new_lps.append(sc_val)
                            new_confs.append(upd_conf)
                            chosen += 1
                        if chosen >= K and cand_pos >= K - 1:
                            break
                    while chosen < K:
                        # Pad inactive beam slots if all beams finished
                        new_origins.append(b * K)
                        new_next_toks.append(pad_id)
                        new_lps.append(-1e9)
                        new_confs.append(0.0)
                        chosen += 1

                orig_t = torch.tensor(new_origins, dtype=torch.long, device=device)
                ntok_t = torch.tensor(new_next_toks, dtype=torch.long, device=device)
                for layer_cache in kv_caches:
                    layer_cache["self_k"] = layer_cache["self_k"].index_select(0, orig_t)
                    layer_cache["self_v"] = layer_cache["self_v"].index_select(0, orig_t)
                seqs = torch.cat([seqs.index_select(0, orig_t), ntok_t.unsqueeze(1)], dim=1)
                beam_logprob = torch.tensor(new_lps, dtype=torch.float32, device=device)
                min_conf = torch.tensor(new_confs, dtype=torch.float32, device=device)

            results: List[List[Tuple[float, List[int], float]]] = []
            for b in range(B):
                cands = list(finished[b])
                if len(cands) < K:
                    for k in range(K):
                        idx_bk = b * K + k
                        sc_v = float(beam_logprob[idx_bk].item())
                        if sc_v > -1e8:
                            cands.append((sc_v / (seqs.shape[1] ** length_penalty), seqs[idx_bk].tolist(), float(min_conf[idx_bk].item())))
                cands.sort(key=lambda x: x[0], reverse=True)
                results.append(cands[:K] if cands else [(-1e9, [bos_id, prefix_id, eos_id], 0.0)])
            return results
