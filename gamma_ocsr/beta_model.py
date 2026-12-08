"""ODAN-OCSR Beta v1 Architecture & Universal Zero-Crutch `ChemGraphHead`.

Upgrades over ODAN-OCSR Alpha (`model.py`) while keeping 100% backwards compatibility for Alpha checkpoints:
1. `OdanBetaTokenizer` (`vocab_size = 222`, `0` `<unk>`):
   Adds `<c>`, `</c>`, `<d>`, `</d>` alongside existing `<a>`, `</a>`, `<r>`, `</r>`, `|Sg:` for full E-SMILES 2.0 + Markush support.
2. `ChemGraphHead` on Encoder Stride-16/8 FPN Patch Grid (`0` decoder latency overhead):
   - `ElementPresenceHead` (`98` independent logits = Periodic Table `Z = 1..96` + `Generic_R_Group` + `Generic_Metal_L`):
     Computed via masked per-patch `LogSumExp / Max` spatial pooling BEFORE global averaging so a single `Br`, `Sb`, `Pt`, or `R1`
     on the edge of an 80-atom molecule fires crisply without `1 / N_patches` mean-pooling dilution.
   - `ElementMultiplicity & Topology Head` (`16` strictly separate `log1p` channels, `0` merged element pairs):
     `[B, C, N, O, F, Si, P, S, Cl, Se, Br, I, Metal_Total, Generic_Star, Num_Rings, Num_Fragments]`
     Computed via masked per-patch `Softplus` density summation + global topological context.
3. `AsymmetricFocalPresenceLoss` + `Token-Focal √L Cross-Entropy`:
   Prevents the ~93 absent elements per crop from diluting gradients on active heteroatoms, metals, and Markush tags.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .beta_esmiles import (
    COUNT_DIM_BETA,
    COUNT_NAMES_BETA,
    IDX_GENERIC_M,
    IDX_GENERIC_R,
    OdanBetaTokenizer,
    PRESENCE_DIM,
    SPECIAL_TOKENS_BETA,
)
from .model import (
    Fourier2DPosEmbed,
    GRN2d,
    OdanDecoderLayer,
    RMSNorm,
    _apply_1d_rope,
)
from .tokenizer import TWO_LETTER_ELEMENTS


def build_focal_token_weights(tok: OdanBetaTokenizer, device: Optional[torch.device] = None) -> torch.Tensor:
    """Per-token CE multiplier: 2.2x on metals, dative arrows, charges, heteroatoms, and E-SMILES Markush tags."""
    w = torch.ones(len(tok), dtype=torch.float32, device=device)
    high_toks = (
        set(TWO_LETTER_ELEMENTS)
        | {"->", "<-", "+", "-", "*", "B", "N", "O", "F", "P", "S", "I", "b", "n", "o", "p", "s"}
        | {"<a>", "</a>", "<r>", "</r>", "<c>", "</c>", "<d>", "</d>", "|Sg:"}
    )
    mid_toks = {"@", "@@", "/", "\\"} | {str(d) for d in range(1, 10)} | {f"%{i}" for i in range(10, 40)}
    for t_str, idx in tok.tok2id.items():
        if t_str in high_toks:
            w[idx] = 2.2
        elif t_str in mid_toks:
            w[idx] = 1.35
    return w


class ChemGraphHead(nn.Module):
    """Per-Patch Spatial `ChemGraphHead`:
    - `pred_presence_logits` `(B, 98)`: Masked per-patch LogSumExp + Max spatial pooling for `Z=1..96` + `Generic_R` + `Generic_M`.
    - `pred_counts_log1p` `(B, 16)`: Masked per-patch Softplus atom density summation + global topological context.
    """

    def __init__(self, d_model: int = 384, hidden: int = 256, use_ion_charge_head: bool = False) -> None:
        super().__init__()
        self.use_ion_charge_head = bool(use_ion_charge_head)
        self.patch_trunk = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.GELU(),
        )
        self.pres_patch = nn.Linear(hidden, PRESENCE_DIM)
        self.pres_global = nn.Linear(d_model, PRESENCE_DIM)

        # Optional lightweight 3-class IonChargeHead [neg, neutral, pos] (`~1.9K` params, `<0.02 ms`)
        if self.use_ion_charge_head:
            self.charge_patch = nn.Linear(hidden, 3)
            self.charge_global = nn.Linear(d_model, 3)
        else:
            self.charge_patch = None
            self.charge_global = None
        self.last_ion_charge_logits: Optional[torch.Tensor] = None

        # 14 localized atom/placeholder channels summed across valid spatial patches
        self.local_density = nn.Linear(hidden, 14)
        # Global refinement combining log1p(spatial_sum) + global pooled features -> 16 count/topology channels
        self.count_refine = nn.Sequential(
            nn.Linear(d_model + 14, 192),
            nn.GELU(),
            nn.Linear(192, COUNT_DIM_BETA),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pres_patch.weight, std=0.02)
        nn.init.constant_(self.pres_patch.bias, -3.5)
        nn.init.trunc_normal_(self.pres_global.weight, std=0.02)
        nn.init.zeros_(self.pres_global.bias)
        if self.charge_patch is not None and self.charge_global is not None:
            nn.init.trunc_normal_(self.charge_patch.weight, std=0.02)
            nn.init.zeros_(self.charge_patch.bias)
            nn.init.trunc_normal_(self.charge_global.weight, std=0.02)
            nn.init.zeros_(self.charge_global.bias)
        nn.init.trunc_normal_(self.local_density.weight, std=0.02)
        nn.init.constant_(self.local_density.bias, -4.0)
        for m in self.count_refine.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_with_charge(
        self, tokens: torch.Tensor, vis_pad_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Return `(pred_counts_log1p [B, 16], pred_presence_logits [B, 98], pred_ion_charge_logits [B, 3] | None)`.
        Never retains autograd graphs on `self` (only caches detached tensor during inference).
        """
        B, N, _ = tokens.shape
        h_p = self.patch_trunk(tokens)  # (B, N, hidden)
        p_logits_map = self.pres_patch(h_p).float()  # (B, N, 98)
        dens_map = F.softplus(self.local_density(h_p).float())  # (B, N, 14)

        if vis_pad_mask is not None:
            valid_f = (~vis_pad_mask).float().unsqueeze(-1)  # (B, N, 1)
            n_val = valid_f.sum(dim=1).clamp_min(1.0)  # (B, 1)
            pooled = (tokens.float() * valid_f).sum(dim=1) / n_val
            p_masked = p_logits_map.masked_fill(vis_pad_mask.unsqueeze(-1), -1e4)
            spatial_sum = (dens_map * valid_f).sum(dim=1)  # (B, 14)
        else:
            n_val = torch.full((B, 1), float(N), device=tokens.device, dtype=torch.float32)
            pooled = tokens.float().mean(dim=1)
            p_masked = p_logits_map
            spatial_sum = dens_map.sum(dim=1)

        # Crisp spatial max + normalized logsumexp so even a single 16x16 patch containing 'Br', 'Sb', or 'R1' fires strongly!
        p_max = p_masked.max(dim=1).values
        tau = 0.5
        p_lse = tau * (torch.logsumexp(p_masked / tau, dim=1) - n_val.log())
        pred_presence_logits = 0.65 * p_max + 0.35 * p_lse + self.pres_global(pooled.to(tokens.dtype)).float()

        pred_ion_charge: Optional[torch.Tensor] = None
        if self.charge_patch is not None and self.charge_global is not None:
            q_map = self.charge_patch(h_p).float()
            q_masked = q_map.masked_fill(vis_pad_mask.unsqueeze(-1), -1e4) if vis_pad_mask is not None else q_map
            q_max = q_masked.max(dim=1).values
            q_lse = tau * (torch.logsumexp(q_masked / tau, dim=1) - n_val.log())
            pred_ion_charge = 0.65 * q_max + 0.35 * q_lse + self.charge_global(pooled.to(tokens.dtype)).float()
            self.last_ion_charge_logits = pred_ion_charge.detach() if (not torch.is_grad_enabled()) else None
        else:
            self.last_ion_charge_logits = None

        log_sum = torch.log1p(spatial_sum.clamp_min(0.0))
        cnt_in = torch.cat([pooled, log_sum], dim=-1).to(tokens.dtype)
        pred_counts = self.count_refine(cnt_in).float()
        pred_counts = torch.cat([pred_counts[:, :14] + log_sum, pred_counts[:, 14:]], dim=-1)
        return pred_counts, pred_presence_logits, pred_ion_charge

    def forward(self, tokens: torch.Tensor, vis_pad_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_counts, pred_presence_logits, _ = self.forward_with_charge(tokens, vis_pad_mask)
        return pred_counts, pred_presence_logits


def asymmetric_focal_presence_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_pos: float = 0.5,
    gamma_neg: float = 4.0,
    clip: float = 0.03,
) -> torch.Tensor:
    """Ridnik et al. Asymmetric Focal Loss for 98-way sparse element presence:
    Easy negative elements (`p < clip`) contribute 0 gradient so the ~93 absent elements never dilute active channels!
    """
    logits_f = logits.float()
    tgt_f = targets.float()
    xs_pos = torch.sigmoid(logits_f)
    xs_neg = 1.0 - xs_pos

    if clip > 0.0:
        xs_neg = (xs_neg + clip).clamp(max=1.0)

    # Exact Ridnik et al. ASL: detach focal modulating weights + F.logsigmoid on positive branch.
    # Prevents d/dx((1 - sigmoid(x))^0.5) = inf * 0 = NaN in float32 whenever confident logit >= 16.6!
    w_pos = (1.0 - xs_pos).detach().clamp_min(1e-7).pow(gamma_pos)
    w_neg = (1.0 - xs_neg).detach().clamp_min(1e-7).pow(gamma_neg)
    los_pos = tgt_f * F.logsigmoid(logits_f) * w_pos
    los_neg = (1.0 - tgt_f) * torch.log(xs_neg.clamp_min(1e-7)) * w_neg
    # Normalize by number of positive elements per batch (clamped) rather than 98 total slots!
    n_pos = tgt_f.sum().clamp_min(float(logits.shape[0]))
    return -(los_pos + los_neg).sum() / n_pos


class ConvNeXtBetaEncoder(nn.Module):
    """ConvNeXt-Small stages 0..2 (`stride=16`) + Stride-8 high-freq FPN + Per-Patch `ChemGraphHead`."""

    def __init__(self, d_model: int = 384, pretrained_ckpt: Optional[Path] = None, use_ion_charge_head: bool = False) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_small.fb_in22k_ft_in1k_384",
            pretrained=False,
            features_only=True,
            out_indices=(1, 2),
        )
        if pretrained_ckpt is not None and Path(pretrained_ckpt).is_file():
            sd = torch.load(pretrained_ckpt, map_location="cpu", weights_only=True)
            if "state_dict" in sd:
                sd = sd["state_dict"]
            self.backbone.load_state_dict(sd, strict=True)

        self.s8_down = nn.Sequential(
            nn.Conv2d(192, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(24, d_model),
            nn.GELU(),
            GRN2d(d_model),
        )
        self.s8_gate = nn.Parameter(torch.tensor(0.15))
        self.out_norm = RMSNorm(d_model)
        self.pos_2d = Fourier2DPosEmbed(d_model=d_model)
        self.chem_graph_head = ChemGraphHead(d_model=d_model, use_ion_charge_head=use_ion_charge_head)

    def freeze_early_stages(self, freeze: bool = True) -> None:
        for name, p in self.backbone.named_parameters():
            if name.startswith(("stem", "stages_0", "stages_1")):
                p.requires_grad_(not freeze)

    def forward_with_charge(
        self,
        pixel_values: torch.Tensor,
        valid_grid_hw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        f8, f16 = self.backbone(pixel_values)
        s8_fused = self.s8_down(f8)
        feat = f16 + self.s8_gate.to(f16.dtype) * s8_fused

        B, _, H16, W16 = feat.shape
        tokens = self.out_norm(feat.flatten(2).transpose(1, 2).contiguous())
        pos = self.pos_2d(H16, W16, valid_grid_hw, feat.device, tokens.dtype)

        vis_pad_mask: Optional[torch.Tensor] = None
        if valid_grid_hw is not None:
            ys = torch.arange(H16, device=feat.device).view(1, H16, 1)
            xs = torch.arange(W16, device=feat.device).view(1, 1, W16)
            valid2d = (ys < valid_grid_hw[:, 0].view(B, 1, 1)) & (xs < valid_grid_hw[:, 1].view(B, 1, 1))
            vis_pad_mask = ~valid2d.view(B, H16 * W16)

        pred_counts, pred_presence, pred_ion_charge = self.chem_graph_head.forward_with_charge(tokens, vis_pad_mask)
        return tokens, pos, vis_pad_mask, pred_counts, pred_presence, pred_ion_charge

    def forward(
        self,
        pixel_values: torch.Tensor,
        valid_grid_hw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Return `(vis_tokens, pos_2d, vis_pad_mask, pred_counts_16, pred_presence_98)`."""
        tokens, pos, vis_pad_mask, pred_counts, pred_presence, _ = self.forward_with_charge(pixel_values, valid_grid_hw)
        return tokens, pos, vis_pad_mask, pred_counts, pred_presence


class _SharedDecodeGraphRunner:
    """Shared-pool, single-workspace CUDA Graph runner for `T == 1` autoregressive decode steps.

    - Uses ONE `torch.cuda.graph_pool_handle()` across all `(b_bucket, beam_k, has_vis_mask)` graphs
      so intermediate activation memory is reused instead of multiplied per bucket.
    - Uses ONE static workspace (`ws_cross_k/v`, `ws_self_k/v`, `ws_scratch_k/v`) shared across greedy
      and beam buckets (`cap=128` covers ~95%+ of prod tokens; steps >= 128 fall back seamlessly to eager).
    - Pure PyTorch (zero `g++` / Triton / TensorRT dependencies).
    """

    BUCKETS_GREEDY = (1, 2, 4, 8, 16, 32, 64)
    BUCKETS_BEAM = (1, 2, 4, 8)

    def __init__(
        self,
        model: "OdanBetaOCSRModel",
        b_max: int,
        n_vis: int,
        dtype: torch.dtype,
        cap: int = 128,
        bk_max: int = 64,
    ) -> None:
        self.model = model
        self.device = model.embed_tokens.weight.device
        self.dtype = dtype
        self.n_layers = model.n_layers
        self.nh = model.d_model // model.head_dim
        self.hd = model.head_dim
        self.d_model = model.d_model
        self.n_vis = int(n_vis)
        self.cap = int(cap)
        self.b_max = self._next_bucket(max(1, int(b_max)), self.BUCKETS_GREEDY)
        self.bk_max = max(int(bk_max), self.b_max)

        self.pool = torch.cuda.graph_pool_handle()
        self.graphs: Dict[Tuple[int, int, bool], Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}

        # Static workspace tensors bound into captured CUDA graphs (zeros prevent NaN on padded bucket lanes).
        # Allocate outside InferenceMode so workspace stays writable under both `no_grad()` and `inference_mode()`.
        with torch.inference_mode(False), torch.no_grad():
            self.ws_cross_k = [
                torch.zeros((self.b_max, self.nh, self.n_vis, self.hd), device=self.device, dtype=dtype)
                for _ in range(self.n_layers)
            ]
            self.ws_cross_v = [
                torch.zeros((self.b_max, self.nh, self.n_vis, self.hd), device=self.device, dtype=dtype)
                for _ in range(self.n_layers)
            ]
            self.ws_vis_mask = torch.zeros((self.b_max, 1, 1, self.n_vis), device=self.device, dtype=dtype)
            self.ws_self_k = [
                torch.zeros((self.bk_max, self.nh, self.cap, self.hd), device=self.device, dtype=dtype)
                for _ in range(self.n_layers)
            ]
            self.ws_self_v = [
                torch.zeros((self.bk_max, self.nh, self.cap, self.hd), device=self.device, dtype=dtype)
                for _ in range(self.n_layers)
            ]
            self.ws_scratch_k = torch.empty((self.bk_max, self.nh, self.cap, self.hd), device=self.device, dtype=dtype)
            self.ws_scratch_v = torch.empty((self.bk_max, self.nh, self.cap, self.hd), device=self.device, dtype=dtype)
            self.ws_tok_in = torch.zeros((self.bk_max, 1), device=self.device, dtype=torch.long)
            self.ws_pos_t = torch.zeros((1,), device=self.device, dtype=torch.long)
            self.ws_arange_cap = torch.arange(self.cap, device=self.device, dtype=torch.long).view(1, 1, 1, self.cap)
            self.ws_self_mask = torch.zeros((1, 1, 1, self.cap), device=self.device, dtype=dtype)
            self._zero_s = torch.zeros((), device=self.device, dtype=dtype)
            self._neginf_s = torch.tensor(float("-inf"), device=self.device, dtype=dtype)

    @staticmethod
    def _next_bucket(n: int, buckets: Tuple[int, ...]) -> int:
        for b in buckets:
            if b >= n:
                return b
        return buckets[-1]

    def can_fit(self, b_img: int, beam_k: int, n_vis: int) -> bool:
        if n_vis != self.n_vis:
            return False
        if beam_k <= 1:
            return 1 <= b_img <= self.b_max
        return 1 <= b_img <= self.BUCKETS_BEAM[-1] and (b_img * beam_k) <= self.bk_max

    def bucket_for(self, b_img: int, beam_k: int) -> int:
        buckets = self.BUCKETS_GREEDY if beam_k <= 1 else self.BUCKETS_BEAM
        return self._next_bucket(b_img, buckets)

    def _get_or_capture(self, b_bucket: int, beam_k: int, has_vis_mask: bool):
        key = (b_bucket, beam_k, has_vis_mask)
        entry = self.graphs.get(key)
        if entry is not None:
            return entry

        m = self.model
        bk = b_bucket * beam_k
        nh, hd, D = self.nh, self.hd, self.d_model
        tok_view = self.ws_tok_in[:bk]
        sk_views = [t[:bk] for t in self.ws_self_k]
        sv_views = [t[:bk] for t in self.ws_self_v]
        ck_views = [t[:b_bucket] for t in self.ws_cross_k]
        cv_views = [t[:b_bucket] for t in self.ws_cross_v]
        vm_view = self.ws_vis_mask[:b_bucket] if has_vis_mask else None
        rope_cos = m.rope_cos if m.rope_cos.dtype == self.dtype else m.rope_cos.to(self.dtype)
        rope_sin = m.rope_sin if m.rope_sin.dtype == self.dtype else m.rope_sin.to(self.dtype)
        shared_beam_cross = beam_k > 1

        def _body() -> Tuple[torch.Tensor, torch.Tensor]:
            torch.where(self.ws_arange_cap <= self.ws_pos_t, self._zero_s, self._neginf_s, out=self.ws_self_mask)
            x = m.embed_tokens(tok_view)
            cos = rope_cos.index_select(2, self.ws_pos_t)
            sin = rope_sin.index_select(2, self.ws_pos_t)
            for li, layer in enumerate(m.layers):
                h = layer.norm1(x)
                q, k, v = layer.qkv(h).view(bk, 1, 3, nh, hd).unbind(dim=2)
                q = _apply_1d_rope(q.transpose(1, 2), cos, sin)
                k = _apply_1d_rope(k.transpose(1, 2), cos, sin)
                v = v.transpose(1, 2)
                sk_views[li].index_copy_(2, self.ws_pos_t, k)
                sv_views[li].index_copy_(2, self.ws_pos_t, v)
                attn_s = F.scaled_dot_product_attention(q, sk_views[li], sv_views[li], attn_mask=self.ws_self_mask)
                x = x + layer.o_self(attn_s.transpose(1, 2).contiguous().view(bk, 1, D))

                hc = layer.norm2(x)
                if shared_beam_cross:
                    qc = layer.q_cross(hc).view(b_bucket, beam_k, nh, hd).transpose(1, 2)
                else:
                    qc = layer.q_cross(hc).view(bk, 1, nh, hd).transpose(1, 2)
                attn_c = F.scaled_dot_product_attention(qc, ck_views[li], cv_views[li], attn_mask=vm_view)
                x = x + layer.o_cross(attn_c.transpose(1, 2).contiguous().view(bk, 1, D))

                x = x + layer.ffn(layer.norm3(x))
            h_last = m.final_norm(x[:, -1, :])
            return m.lm_head(h_last), m.coord_conf_head(h_last)

        # Save live KV prefix at pos=0..1 before warmup clobbers pos=0; capture at a safe dummy pos
        saved_pos = int(self.ws_pos_t.item())
        self.ws_pos_t.fill_(self.cap - 1)
        self.ws_tok_in[:bk].zero_()
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        amp_ctx, _ = m._inference_amp_and_dtype(self.device)
        with torch.cuda.stream(cap_stream), torch.inference_mode(), amp_ctx:
            for _ in range(3):
                out_l, out_c = _body()
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)

        g = torch.cuda.CUDAGraph()
        with torch.inference_mode(), amp_ctx, torch.cuda.graph(g, pool=self.pool):
            out_l, out_c = _body()
        self.ws_pos_t.fill_(saved_pos)
        entry = (g, out_l, out_c)
        self.graphs[key] = entry
        return entry

    @torch.inference_mode()
    def step(
        self,
        tok_ids: torch.Tensor,
        pos: int,
        b_actual: int,
        beam_k: int,
        has_vis_mask: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b_bucket = self.bucket_for(b_actual, beam_k)
        bk_actual = b_actual * beam_k
        bk_bucket = b_bucket * beam_k
        g, out_l, out_c = self._get_or_capture(b_bucket, beam_k, has_vis_mask)
        self.ws_tok_in[:bk_actual].copy_(tok_ids)
        if bk_actual < bk_bucket:
            self.ws_tok_in[bk_actual:bk_bucket].zero_()
        self.ws_pos_t.fill_(pos)
        g.replay()
        return out_l[:bk_actual], out_c[:bk_actual]


class OdanBetaOCSRModel(nn.Module):
    """ODAN-OCSR Beta v1 Full Vision-Autoregressive Model (`~54.0M` params)."""

    def __init__(
        self,
        vocab_size: int = 222,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.05,
        max_seq_len: int = 576,
        pretrained_backbone: Optional[Path] = None,
        use_ion_charge_head: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.head_dim = d_model // n_heads
        self.use_ion_charge_head = bool(use_ion_charge_head)

        self.encoder = ConvNeXtBetaEncoder(
            d_model=d_model,
            pretrained_ckpt=pretrained_backbone,
            use_ion_charge_head=use_ion_charge_head,
        )
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([OdanDecoderLayer(d_model, n_heads, ffn_dim, dropout) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        self.coord_conf_head = nn.Sequential(
            nn.Linear(d_model, 192),
            nn.GELU(),
            nn.Linear(192, 3),
        )

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, self.head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, self.head_dim // 2), persistent=False)
        self._decode_graph_runner: Optional[_SharedDecodeGraphRunner] = None
        self._init_decoder_weights()

    def _init_decoder_weights(self) -> None:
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
        vis_tokens, vis_pos, vis_pad_mask, pred_counts, pred_presence, pred_ion_charge = self.encoder.forward_with_charge(
            pixel_values, valid_grid_hw
        )
        logits, pred_xy, pred_conf_logit = self.forward_decoder(
            decoder_input_ids, vis_tokens, vis_pos, vis_pad_mask, start_pos=0, kv_caches=None, neftune_alpha=neftune_alpha
        )
        out = {
            "logits": logits,
            "pred_xy": pred_xy,
            "pred_conf_logit": pred_conf_logit,
            "pred_counts": pred_counts,
            "pred_presence": pred_presence,
        }
        if pred_ion_charge is not None:
            out["pred_ion_charge"] = pred_ion_charge
        return out

    def prepare_for_fast_inference(
        self,
        dtype: torch.dtype = torch.bfloat16,
        channels_last: bool = True,
    ) -> "OdanBetaOCSRModel":
        """Convert weights to native low precision (`bf16` on Ampere+) and encoder convs to `channels_last`.

        Halves weight VRAM (`~216 MB -> ~108 MB`) and removes per-token `fp32 -> bf16` autocast weight casting.
        Safe to skip during training (when EMA weights remain `fp32` and `autocast` handles inference).
        """
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        dev = self.embed_tokens.weight.device
        use_dtype = dtype
        if dev.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            use_dtype = torch.float16
        elif dev.type != "cuda":
            use_dtype = torch.float32
        self.to(dtype=use_dtype)
        # Keep non-persistent RoPE buffers cached in the exact compute dtype to avoid per-step `.to()` allocations
        self.rope_cos = self.rope_cos.to(dtype=use_dtype)
        self.rope_sin = self.rope_sin.to(dtype=use_dtype)
        if channels_last and dev.type == "cuda":
            self.encoder.backbone = self.encoder.backbone.to(memory_format=torch.channels_last)
            self.encoder.s8_down = self.encoder.s8_down.to(memory_format=torch.channels_last)
        for layer in self.layers:
            layer.ffn.fuse_gate_up()
        self._decode_graph_runner = None
        return self

    def _inference_amp_and_dtype(self, device: torch.device) -> Tuple[torch.amp.autocast, torch.dtype]:
        w_dtype = self.embed_tokens.weight.dtype
        if device.type == "cuda" and w_dtype == torch.float32:
            amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.autocast("cuda", dtype=amp_dt), amp_dt
        return torch.autocast(device.type if device.type in ("cuda", "cpu") else "cpu", enabled=False), w_dtype

    @staticmethod
    def _resolve_prefix_ids(prefix_id: Union[int, torch.Tensor], batch_size: int, device: torch.device) -> torch.Tensor:
        if isinstance(prefix_id, torch.Tensor):
            p = prefix_id.to(device=device, dtype=torch.long).view(-1)
            if p.numel() == 1:
                return p.expand(batch_size)
            assert p.numel() == batch_size, f"prefix_id length {p.numel()} != batch_size {batch_size}"
            return p
        return torch.full((batch_size,), int(prefix_id), dtype=torch.long, device=device)

    @torch.inference_mode()
    def encode_chunked(
        self,
        pixel_values: torch.Tensor,
        valid_grid_hw: Optional[torch.Tensor] = None,
        chunk_size: int = 32,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Run vision encoder in bounded micro-batches so large decoder batches (`B=128..256`) never spike VRAM.

        Preserves `self.encoder.chem_graph_head.last_ion_charge_logits` across chunks.
        Accepts CPU or CUDA `pixel_values` (moves chunks lazily if on CPU).
        """
        device = self.embed_tokens.weight.device
        amp_ctx, compute_dt = self._inference_amp_and_dtype(device)
        B = pixel_values.shape[0]
        use_cl = (device.type == "cuda") and self.encoder.s8_down[0].weight.is_contiguous(memory_format=torch.channels_last)

        def _prep_px(sl: torch.Tensor) -> torch.Tensor:
            if sl.device != device or sl.dtype != compute_dt:
                sl = sl.to(device=device, dtype=compute_dt, non_blocking=True)
            if use_cl and not sl.is_contiguous(memory_format=torch.channels_last):
                sl = sl.to(memory_format=torch.channels_last)
            return sl

        with amp_ctx:
            if chunk_size <= 0 or B <= chunk_size:
                px = _prep_px(pixel_values)
                vhw = valid_grid_hw.to(device=device, non_blocking=True) if (valid_grid_hw is not None and valid_grid_hw.device != device) else valid_grid_hw
                return self.encoder(px, vhw)

            vts, vps, vms, c16s, p98s, q_chunks = [], [], [], [], [], []
            for i in range(0, B, chunk_size):
                px = _prep_px(pixel_values[i : i + chunk_size])
                vhw = None
                if valid_grid_hw is not None:
                    vhw = valid_grid_hw[i : i + chunk_size]
                    if vhw.device != device:
                        vhw = vhw.to(device=device, non_blocking=True)
                vt, vp, vm, c16, p98, q_log = self.encoder.forward_with_charge(px, vhw)
                vts.append(vt)
                vps.append(vp)
                vms.append(vm)
                c16s.append(c16)
                p98s.append(p98)
                if q_log is not None:
                    q_chunks.append(q_log.detach())
            self.encoder.chem_graph_head.last_ion_charge_logits = torch.cat(q_chunks, dim=0) if q_chunks else None
            return (
                torch.cat(vts, dim=0),
                torch.cat(vps, dim=0),
                torch.cat(vms, dim=0) if vms[0] is not None else None,
                torch.cat(c16s, dim=0),
                torch.cat(p98s, dim=0),
            )

    def _get_decode_graph_runner(
        self,
        b_needed: int,
        n_vis: int,
        compute_dt: torch.dtype,
        bk_needed: int = 64,
    ) -> Optional[_SharedDecodeGraphRunner]:
        device = self.embed_tokens.weight.device
        if device.type != "cuda" or b_needed > _SharedDecodeGraphRunner.BUCKETS_GREEDY[-1]:
            return None
        r = self._decode_graph_runner
        if (
            r is None
            or r.device != device
            or r.dtype != compute_dt
            or r.n_vis != n_vis
            or r.b_max < b_needed
            or r.bk_max < bk_needed
        ):
            new_b = max(b_needed, r.b_max if r is not None else 16)
            new_bk = max(bk_needed, new_b, r.bk_max if r is not None else 64)
            self._decode_graph_runner = None
            r = _SharedDecodeGraphRunner(self, b_max=new_b, n_vis=n_vis, dtype=compute_dt, cap=128, bk_max=new_bk)
            self._decode_graph_runner = r
        return r

    @staticmethod
    def _build_cross_attn_mask(
        vis_pad_mask: Optional[torch.Tensor],
        B: int,
        N_vis: int,
        compute_dt: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Return `None` when no padding exists (unlocks FlashAttention-2) or `compute_dt` additive `0/-inf` mask."""
        if vis_pad_mask is None or not bool(vis_pad_mask.any().item()):
            return None
        mask = torch.zeros((B, 1, 1, N_vis), device=vis_pad_mask.device, dtype=compute_dt)
        mask.masked_fill_(vis_pad_mask.view(B, 1, 1, N_vis), float("-inf"))
        return mask

    def _precompute_cross_kv(
        self,
        vis_tokens: torch.Tensor,
        vis_pos: torch.Tensor,
        compute_dt: torch.dtype,
        out_k: Optional[List[torch.Tensor]] = None,
        out_v: Optional[List[torch.Tensor]] = None,
        offset: int = 0,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        B, N_vis, D = vis_tokens.shape
        nh = D // self.head_dim
        Hd = self.head_dim
        vt = vis_tokens if vis_tokens.dtype == compute_dt else vis_tokens.to(compute_dt)
        vp = vis_pos if vis_pos.dtype == compute_dt else vis_pos.to(compute_dt)
        vt_pos = vt + vp
        cross_k: List[torch.Tensor] = []
        cross_v: List[torch.Tensor] = []
        end = offset + B
        for li, layer in enumerate(self.layers):
            k_t = layer.k_cross(vt_pos).view(B, N_vis, nh, Hd).transpose(1, 2)
            v_t = layer.v_cross(vt).view(B, N_vis, nh, Hd).transpose(1, 2)
            if out_k is not None and out_v is not None:
                out_k[li][offset:end].copy_(k_t)
                out_v[li][offset:end].copy_(v_t)
                cross_k.append(out_k[li][offset:end])
                cross_v.append(out_v[li][offset:end])
            else:
                cross_k.append(k_t.contiguous())
                cross_v.append(v_t.contiguous())
        return cross_k, cross_v

    @staticmethod
    def _permute_in_place_layers(tensors: List[torch.Tensor], n_act: int, order: torch.Tensor) -> None:
        """Reorder `[:n_act]` in-place one layer at a time (bounded single-layer temp, preserves done slots)."""
        for t in tensors:
            tmp = t.index_select(0, order).contiguous()
            t[:n_act].copy_(tmp)
            del tmp

    @torch.inference_mode()
    def forward_decoder_from_cross_kv(
        self,
        input_ids: torch.Tensor,
        cross_k: List[torch.Tensor],
        cross_v: List[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher-forced decoder pass reusing precomputed `(cross_k, cross_v, attn_mask)` (no `vis_tokens` needed)."""
        B, T = input_ids.shape
        D = self.d_model
        Hd = self.head_dim
        nh = D // Hd
        x = self.embed_tokens(input_ids)
        cos = self.rope_cos[:, :, :T, :].to(x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(x.dtype)
        for li, layer in enumerate(self.layers):
            h = layer.norm1(x)
            q, k, v = layer.qkv(h).view(B, T, 3, nh, Hd).unbind(dim=2)
            q = _apply_1d_rope(q.transpose(1, 2), cos, sin)
            k = _apply_1d_rope(k.transpose(1, 2), cos, sin)
            v = v.transpose(1, 2)
            attn_s = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + layer.o_self(attn_s.transpose(1, 2).contiguous().view(B, T, D))

            hc = layer.norm2(x)
            qc = layer.q_cross(hc).view(B, T, nh, Hd).transpose(1, 2)
            attn_c = F.scaled_dot_product_attention(qc, cross_k[li], cross_v[li], attn_mask=attn_mask)
            x = x + layer.o_cross(attn_c.transpose(1, 2).contiguous().view(B, T, D))
            x = x + layer.ffn(layer.norm3(x))
        h = self.final_norm(x)
        logits = self.lm_head(h)
        cc = self.coord_conf_head(h)
        return logits, torch.sigmoid(cc[..., :2]), cc[..., 2]

    @staticmethod
    def _grow_kv_buffers(
        self_k: List[torch.Tensor],
        self_v: List[torch.Tensor],
        cur_len: int,
        new_cap: int,
    ) -> None:
        """Lazily double static self-KV cache along sequence dimension (0 reallocs on typical organic lengths)."""
        for li in range(len(self_k)):
            old_k, old_v = self_k[li], self_v[li]
            nk = torch.empty((old_k.shape[0], old_k.shape[1], new_cap, old_k.shape[3]), device=old_k.device, dtype=old_k.dtype)
            nv = torch.empty((old_v.shape[0], old_v.shape[1], new_cap, old_v.shape[3]), device=old_v.device, dtype=old_v.dtype)
            nk[:, :, :cur_len, :] = old_k[:, :, :cur_len, :]
            nv[:, :, :cur_len, :] = old_v[:, :, :cur_len, :]
            self_k[li] = nk
            self_v[li] = nv

    def _decode_step_static(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
        self_k: List[torch.Tensor],
        self_v: List[torch.Tensor],
        cross_k: List[torch.Tensor],
        cross_v: List[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
        beam_k: int = 1,
        need_coord_head: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Single static-KV decoder pass; when `beam_k > 1` and `T == 1`, shares un-repeated `(B, nh, N_vis, Hd)` cross-KV."""
        BK, T = input_ids.shape
        D = self.d_model
        Hd = self.head_dim
        nh = D // Hd
        x = self.embed_tokens(input_ids)
        cos = self.rope_cos[:, :, start_pos : start_pos + T, :]
        sin = self.rope_sin[:, :, start_pos : start_pos + T, :]
        if cos.dtype != x.dtype:
            cos = cos.to(x.dtype)
            sin = sin.to(x.dtype)
        end_pos = start_pos + T
        shared_beam_cross = (beam_k > 1) and (T == 1)
        B_img = BK // beam_k if shared_beam_cross else BK

        for li, layer in enumerate(self.layers):
            h = layer.norm1(x)
            q, k, v = layer.qkv(h).view(BK, T, 3, nh, Hd).unbind(dim=2)
            q = _apply_1d_rope(q.transpose(1, 2), cos, sin)
            k = _apply_1d_rope(k.transpose(1, 2), cos, sin)
            v = v.transpose(1, 2)
            sk = self_k[li]
            sv = self_v[li]
            sk[:, :, start_pos:end_pos, :] = k
            sv[:, :, start_pos:end_pos, :] = v
            attn_s = F.scaled_dot_product_attention(q, sk[:, :, :end_pos, :], sv[:, :, :end_pos, :], is_causal=(T > 1))
            x = x + layer.o_self(attn_s.transpose(1, 2).contiguous().view(BK, T, D))

            hc = layer.norm2(x)
            if shared_beam_cross:
                # Reshape `(B*K, 1, D) -> (B, nh, K, Hd)` against shared `(B, nh, N_vis, Hd)` cross-KV:
                # mathematically identical to `repeat_interleave(K)`, Kx less VRAM & Kx less HBM traffic!
                qc = layer.q_cross(hc).view(B_img, beam_k, nh, Hd).transpose(1, 2)
                attn_c = F.scaled_dot_product_attention(qc, cross_k[li], cross_v[li], attn_mask=attn_mask)
                x = x + layer.o_cross(attn_c.transpose(1, 2).contiguous().view(BK, 1, D))
            else:
                qc = layer.q_cross(hc).view(BK, T, nh, Hd).transpose(1, 2)
                attn_c = F.scaled_dot_product_attention(qc, cross_k[li], cross_v[li], attn_mask=attn_mask)
                x = x + layer.o_cross(attn_c.transpose(1, 2).contiguous().view(BK, T, D))

            x = x + layer.ffn(layer.norm3(x))

        h_last = self.final_norm(x[:, -1, :])
        logits = self.lm_head(h_last)
        cc = self.coord_conf_head(h_last) if need_coord_head else None
        return logits, cc

    @torch.inference_mode()
    def generate_greedy(
        self,
        pixel_values: torch.Tensor,
        bos_id: int,
        prefix_id: Union[int, torch.Tensor],
        eos_id: int,
        max_new_tokens: int = 384,
        valid_grid_hw: Optional[torch.Tensor] = None,
        encoder_out: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]] = None,
        return_xy: bool = True,
        return_conf: bool = True,
        sync_every: int = 8,
        compact_batch: bool = True,
        encoder_chunk_size: int = 32,
        precomputed_cross_kv: Optional[Tuple[List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]] = None,
        out_conf_traces: Optional[List[List[float]]] = None,
        use_cuda_graph: bool = True,
        out_slot_map: Optional[List[int]] = None,
    ) -> Tuple[List[List[int]], List[List[Tuple[float, float]]], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast static-KV greedy decoding with Shared-Pool CUDA Graphs, zero per-token CPU sync, and compaction.

        Supports scalar `prefix_id: int` or per-item `prefix_id: Tensor[(B,)]` for mixed organic/metal batches.
        Returns `(token_ids, xy_traces, min_conf, pred_counts_16, pred_presence_98)`.
        """
        device = self.embed_tokens.weight.device
        amp_ctx, compute_dt = self._inference_amp_and_dtype(device)
        with amp_ctx:
            if precomputed_cross_kv is not None:
                cross_k, cross_v, attn_mask = precomputed_cross_kv
                cross_k = list(cross_k)
                cross_v = list(cross_v)
                B, nh, N_vis, Hd = cross_k[0].shape
                if encoder_out is not None:
                    _, _, _, pred_counts, pred_presence = encoder_out
                else:
                    pred_counts = torch.empty((B, 0), device=device)
                    pred_presence = torch.empty((B, 0), device=device)
            else:
                if encoder_out is None:
                    vis_tokens, vis_pos, vis_pad_mask, pred_counts, pred_presence = self.encode_chunked(
                        pixel_values, valid_grid_hw, chunk_size=encoder_chunk_size
                    )
                else:
                    vis_tokens, vis_pos, vis_pad_mask, pred_counts, pred_presence = encoder_out
                B, N_vis, D = vis_tokens.shape
                nh = D // self.head_dim
                Hd = self.head_dim
                attn_mask = self._build_cross_attn_mask(vis_pad_mask, B, N_vis, compute_dt)
                cross_k, cross_v = self._precompute_cross_kv(vis_tokens, vis_pos, compute_dt)
                vis_tokens = vis_pos = vis_pad_mask = None  # type: ignore[assignment]

            max_seq = max_new_tokens + 2
            pref_vec = self._resolve_prefix_ids(prefix_id, B, device)

            runner = (
                self._get_decode_graph_runner(B, N_vis, compute_dt, bk_needed=max(64, B))
                if (use_cuda_graph and device.type == "cuda")
                else None
            )
            graph_active = (runner is not None) and runner.can_fit(B, 1, N_vis)
            has_vis_mask = attn_mask is not None
            all_orig = torch.arange(B, device=device, dtype=torch.long)

            if graph_active:
                assert runner is not None
                if cross_k[0].data_ptr() != runner.ws_cross_k[0].data_ptr():
                    for li in range(self.n_layers):
                        runner.ws_cross_k[li][:B].copy_(cross_k[li])
                        runner.ws_cross_v[li][:B].copy_(cross_v[li])
                if has_vis_mask:
                    assert attn_mask is not None
                    if attn_mask.data_ptr() != runner.ws_vis_mask.data_ptr():
                        runner.ws_vis_mask[:B].copy_(attn_mask)
                    if B < runner.b_max:
                        runner.ws_vis_mask[B:].zero_()
                pref_ck = [t[:B] for t in runner.ws_cross_k]
                pref_cv = [t[:B] for t in runner.ws_cross_v]
                pref_am = runner.ws_vis_mask[:B] if has_vis_mask else None
                cap = runner.cap
                self_k = [t[:B] for t in runner.ws_self_k]
                self_v = [t[:B] for t in runner.ws_self_v]
            else:
                pref_ck, pref_cv, pref_am = cross_k, cross_v, attn_mask
                cap = min(max_seq, 96)
                self_k = [torch.empty((B, nh, cap, Hd), device=device, dtype=compute_dt) for _ in range(self.n_layers)]
                self_v = [torch.empty((B, nh, cap, Hd), device=device, dtype=compute_dt) for _ in range(self.n_layers)]

            out_ids = torch.full((B, max_seq), eos_id, device=device, dtype=torch.long)
            out_ids[:, 0] = bos_id
            out_ids[:, 1] = pref_vec
            out_xy = torch.zeros((B, max_seq, 2), device=device, dtype=compute_dt) if return_xy else None
            out_cf = torch.ones((B, max_seq), device=device, dtype=compute_dt) if out_conf_traces is not None else None
            min_conf = torch.ones(B, device=device, dtype=torch.float32)
            active_orig = torch.arange(B, device=device, dtype=torch.long)
            need_cc = return_xy or return_conf or (out_cf is not None)

            logits, cc = self._decode_step_static(
                out_ids[:, :2], 0, self_k, self_v, pref_ck, pref_cv, pref_am, beam_k=1, need_coord_head=need_cc
            )
            c_prob0 = torch.sigmoid(cc[:, 2].float()) if (need_cc and cc is not None) else None
            if return_conf:
                max_p, nxt = F.softmax(logits.float(), dim=-1).max(dim=-1)
                assert c_prob0 is not None
                min_conf = torch.minimum(max_p, c_prob0)
            else:
                nxt = logits.argmax(dim=-1)
            out_ids[:, 2] = nxt
            if out_xy is not None:
                out_xy[:, 2, :] = torch.sigmoid(cc[:, :2]).to(compute_dt)  # type: ignore[index]
            if out_cf is not None and c_prob0 is not None:
                out_cf[:, 2] = c_prob0.to(compute_dt)
            cur_fin = nxt.eq(eos_id)

            eff_sync = max(1, min(sync_every, 4 if B <= 4 else sync_every))
            max_written = 2
            for step in range(1, max_new_tokens):
                pos = step + 1
                end_pos = pos + 1
                n_act = active_orig.shape[0]
                if graph_active:
                    assert runner is not None
                    if end_pos > runner.cap:
                        # Seamless fallback to eager for rare sequences > 128 tokens (no truncation, no 362-len graphs)
                        new_cap = min(max_seq, max(end_pos, runner.cap * 2))
                        self_k = [
                            torch.empty((n_act, nh, new_cap, Hd), device=device, dtype=compute_dt)
                            for _ in range(self.n_layers)
                        ]
                        self_v = [
                            torch.empty((n_act, nh, new_cap, Hd), device=device, dtype=compute_dt)
                            for _ in range(self.n_layers)
                        ]
                        for li in range(self.n_layers):
                            self_k[li][:, :, :pos, :] = runner.ws_self_k[li][:n_act, :, :pos, :]
                            self_v[li][:, :, :pos, :] = runner.ws_self_v[li][:n_act, :, :pos, :]
                        cross_k = [t[:n_act].clone() for t in runner.ws_cross_k]
                        cross_v = [t[:n_act].clone() for t in runner.ws_cross_v]
                        attn_mask = runner.ws_vis_mask[:n_act].clone() if has_vis_mask else None
                        cap = new_cap
                        graph_active = False

                if graph_active:
                    assert runner is not None
                    logits, cc = runner.step(nxt.unsqueeze(1), pos, n_act, 1, has_vis_mask)
                else:
                    if end_pos > cap:
                        new_cap = min(max_seq, max(end_pos, cap * 2))
                        self._grow_kv_buffers(self_k, self_v, pos, new_cap)
                        cap = new_cap
                    logits, cc = self._decode_step_static(
                        nxt.unsqueeze(1), pos, self_k, self_v, cross_k, cross_v, attn_mask, beam_k=1, need_coord_head=need_cc
                    )

                c_prob_s = torch.sigmoid(cc[:, 2].float()) if (need_cc and cc is not None) else None
                if return_conf:
                    max_p, nxt = F.softmax(logits.float(), dim=-1).max(dim=-1)
                    assert c_prob_s is not None
                    step_conf = torch.minimum(max_p, c_prob_s)
                    prev_mc = min_conf[active_orig]
                    min_conf[active_orig] = torch.where(cur_fin, prev_mc, torch.minimum(prev_mc, step_conf))
                else:
                    nxt = logits.argmax(dim=-1)

                out_ids[active_orig, pos + 1] = torch.where(cur_fin, eos_id, nxt)
                if out_xy is not None:
                    out_xy[active_orig, pos + 1, :] = torch.sigmoid(cc[:, :2]).to(compute_dt)  # type: ignore[index]
                if out_cf is not None and c_prob_s is not None:
                    out_cf[active_orig, pos + 1] = c_prob_s.to(compute_dt)
                max_written = pos + 1
                cur_fin = cur_fin | nxt.eq(eos_id)

                if (step % eff_sync) == 0:
                    n_alive = int((~cur_fin).sum().item())
                    if n_alive == 0:
                        break
                    if compact_batch and n_act > 4 and n_alive <= (n_act * 2) // 3:
                        keep = (~cur_fin).nonzero(as_tuple=True)[0]
                        if graph_active:
                            assert runner is not None
                            done = cur_fin.nonzero(as_tuple=True)[0]
                            order = torch.cat([keep, done], dim=0)
                            self._permute_in_place_layers(runner.ws_cross_k, n_act, order)
                            self._permute_in_place_layers(runner.ws_cross_v, n_act, order)
                            if has_vis_mask:
                                runner.ws_vis_mask[:n_act].copy_(runner.ws_vis_mask[:n_act].index_select(0, order))
                            all_orig[:n_act] = all_orig[:n_act].index_select(0, order)
                            for li in range(self.n_layers):
                                tmp_k = runner.ws_self_k[li][:n_act, :, :end_pos, :].index_select(0, keep)
                                runner.ws_self_k[li][:n_alive, :, :end_pos, :].copy_(tmp_k)
                                del tmp_k
                                tmp_v = runner.ws_self_v[li][:n_act, :, :end_pos, :].index_select(0, keep)
                                runner.ws_self_v[li][:n_alive, :, :end_pos, :].copy_(tmp_v)
                                del tmp_v
                            active_orig = active_orig[keep]
                            nxt = nxt[keep]
                            cur_fin = cur_fin[keep]
                        else:
                            active_orig = active_orig[keep]
                            nxt = nxt[keep]
                            cur_fin = cur_fin[keep]
                            if attn_mask is not None:
                                attn_mask = attn_mask[keep].contiguous()
                            for li in range(self.n_layers):
                                cross_k[li] = cross_k[li][keep].contiguous()
                                cross_v[li] = cross_v[li][keep].contiguous()
                                self_k[li] = self_k[li][keep].contiguous()
                                self_v[li] = self_v[li][keep].contiguous()

            if out_slot_map is not None:
                inv = [0] * B
                for slot_i, orig_i in enumerate(all_orig.cpu().tolist()):
                    inv[orig_i] = slot_i
                out_slot_map[:] = inv

            rows = out_ids[:, : max_written + 1].cpu().tolist()
            xy_rows = out_xy[:, : max_written + 1, :].float().cpu().tolist() if out_xy is not None else None
            cf_rows = out_cf[:, : max_written + 1].float().cpu().tolist() if out_cf is not None else None
            seqs: List[List[int]] = []
            xy_traces: List[List[Tuple[float, float]]] = []
            if out_conf_traces is not None:
                out_conf_traces.clear()
            for b in range(B):
                r = rows[b]
                try:
                    end_i = r.index(eos_id, 2) + 1
                except ValueError:
                    end_i = len(r)
                seqs.append(r[:end_i])
                if xy_rows is not None:
                    xy_traces.append([(float(p[0]), float(p[1])) for p in xy_rows[b][:end_i]])
                else:
                    xy_traces.append([])
                if out_conf_traces is not None and cf_rows is not None:
                    out_conf_traces.append([float(v) for v in cf_rows[b][:end_i]])

        return seqs, xy_traces, min_conf, pred_counts, pred_presence

    @torch.inference_mode()
    def generate_beam(
        self,
        pixel_values: torch.Tensor,
        bos_id: int,
        prefix_id: Union[int, torch.Tensor],
        eos_id: int,
        pad_id: int,
        beam_size: int = 8,
        max_new_tokens: int = 384,
        length_penalty: float = 0.65,
        valid_grid_hw: Optional[torch.Tensor] = None,
        encoder_out: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]] = None,
        sync_every: int = 8,
        compact_batch: bool = True,
        early_stopping: bool = False,
        encoder_chunk_size: int = 32,
        early_stop_k: Optional[int] = None,
        early_stop_patience: int = 24,
        precomputed_cross_kv: Optional[Tuple[List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]] = None,
        use_cuda_graph: bool = True,
        out_slot_map: Optional[List[int]] = None,
    ) -> Tuple[List[List[Tuple[float, List[int], float]]], torch.Tensor, torch.Tensor]:
        """Exact GPU-resident A* Beam Search with shared un-repeated cross-KV and Shared-Pool CUDA Graphs.

        Optimizations (100% mathematically faithful to `length_penalty` + `min_conf`):
        - Un-repeated `(B, nh, N_vis, Hd)` cross-attention K/V shared across all `K` beams via `(B, nh, K, Hd)` queries.
        - Shared-pool CUDA Graphs (`cap=128`) with automatic eager fallback for sequences > 128 tokens.
        - Optional `early_stop_k` stops beam search once `early_stop_k` finished hypotheses exist (cuts looping tails).
        - Active-batch compaction drops completed crops from `B_act` on the fly.
        """
        K = int(beam_size)
        if K <= 1:
            seqs, _, min_conf, pred_counts, pred_presence = self.generate_greedy(
                pixel_values,
                bos_id,
                prefix_id,
                eos_id,
                max_new_tokens=max_new_tokens,
                valid_grid_hw=valid_grid_hw,
                encoder_out=encoder_out,
                return_xy=False,
                return_conf=True,
                sync_every=sync_every,
                compact_batch=compact_batch,
                encoder_chunk_size=encoder_chunk_size,
                precomputed_cross_kv=precomputed_cross_kv,
                use_cuda_graph=use_cuda_graph,
                out_slot_map=out_slot_map,
            )
            mc_l = min_conf.float().cpu().tolist()
            return [[(0.0, sq, float(cf))] for sq, cf in zip(seqs, mc_l)], pred_counts, pred_presence

        stop_k = max(1, min(K, int(early_stop_k))) if early_stop_k is not None else K
        device = self.embed_tokens.weight.device
        amp_ctx, compute_dt = self._inference_amp_and_dtype(device)
        with amp_ctx:
            if precomputed_cross_kv is not None:
                cross_k, cross_v, attn_mask = precomputed_cross_kv
                cross_k = list(cross_k)
                cross_v = list(cross_v)
                B, nh, N_vis, Hd = cross_k[0].shape
                if encoder_out is not None:
                    _, _, _, pred_counts, pred_presence = encoder_out
                else:
                    pred_counts = torch.empty((B, 0), device=device)
                    pred_presence = torch.empty((B, 0), device=device)
            else:
                if encoder_out is None:
                    vis_tokens, vis_pos, vis_pad_mask, pred_counts, pred_presence = self.encode_chunked(
                        pixel_values, valid_grid_hw, chunk_size=encoder_chunk_size
                    )
                else:
                    vis_tokens, vis_pos, vis_pad_mask, pred_counts, pred_presence = encoder_out
                B, N_vis, D = vis_tokens.shape
                nh = D // self.head_dim
                Hd = self.head_dim
                attn_mask = self._build_cross_attn_mask(vis_pad_mask, B, N_vis, compute_dt)
                cross_k, cross_v = self._precompute_cross_kv(vis_tokens, vis_pos, compute_dt)
                vis_tokens = vis_pos = vis_pad_mask = None  # type: ignore[assignment]

            max_seq = max_new_tokens + 2
            pref_vec = self._resolve_prefix_ids(prefix_id, B, device)
            pref_cpu = pref_vec.cpu().tolist()

            runner = (
                self._get_decode_graph_runner(B, N_vis, compute_dt, bk_needed=max(64, B * K))
                if (use_cuda_graph and device.type == "cuda" and B <= _SharedDecodeGraphRunner.BUCKETS_BEAM[-1])
                else None
            )
            graph_active = (runner is not None) and runner.can_fit(B, K, N_vis)
            has_vis_mask = attn_mask is not None
            all_orig = torch.arange(B, device=device, dtype=torch.long)

            if graph_active:
                assert runner is not None
                if cross_k[0].data_ptr() != runner.ws_cross_k[0].data_ptr():
                    for li in range(self.n_layers):
                        runner.ws_cross_k[li][:B].copy_(cross_k[li])
                        runner.ws_cross_v[li][:B].copy_(cross_v[li])
                if has_vis_mask:
                    assert attn_mask is not None
                    if attn_mask.data_ptr() != runner.ws_vis_mask.data_ptr():
                        runner.ws_vis_mask[:B].copy_(attn_mask)
                    if B < runner.b_max:
                        runner.ws_vis_mask[B:].zero_()
                pref_ck = [t[:B] for t in runner.ws_cross_k]
                pref_cv = [t[:B] for t in runner.ws_cross_v]
                pref_am = runner.ws_vis_mask[:B] if has_vis_mask else None
            else:
                pref_ck, pref_cv, pref_am = cross_k, cross_v, attn_mask

            # Prefill on `B` (not `B*K`), then expand ONLY the 2-token self-KV to `B*K`!
            pref_k = [torch.empty((B, nh, 2, Hd), device=device, dtype=compute_dt) for _ in range(self.n_layers)]
            pref_v = [torch.empty((B, nh, 2, Hd), device=device, dtype=compute_dt) for _ in range(self.n_layers)]
            cur0 = torch.stack([torch.full((B,), bos_id, dtype=torch.long, device=device), pref_vec], dim=1)
            logits0, cc0 = self._decode_step_static(
                cur0, 0, pref_k, pref_v, pref_ck, pref_cv, pref_am, beam_k=1, need_coord_head=True
            )

            if graph_active:
                assert runner is not None
                cap = runner.cap
                for li in range(self.n_layers):
                    runner.ws_self_k[li][: B * K, :, :2, :].copy_(pref_k[li].repeat_interleave(K, dim=0))
                    runner.ws_self_v[li][: B * K, :, :2, :].copy_(pref_v[li].repeat_interleave(K, dim=0))
                del pref_k, pref_v
                self_k: List[torch.Tensor] = []
                self_v: List[torch.Tensor] = []
                scratch_k: Optional[torch.Tensor] = None
                scratch_v: Optional[torch.Tensor] = None
            else:
                cap = min(max_seq, 96)
                self_k = []
                self_v = []
                for li in range(self.n_layers):
                    sk = torch.empty((B * K, nh, cap, Hd), device=device, dtype=compute_dt)
                    sv = torch.empty((B * K, nh, cap, Hd), device=device, dtype=compute_dt)
                    sk[:, :, :2, :] = pref_k[li].repeat_interleave(K, dim=0)
                    sv[:, :, :2, :] = pref_v[li].repeat_interleave(K, dim=0)
                    self_k.append(sk)
                    self_v.append(sv)
                del pref_k, pref_v
                scratch_k = torch.empty((B * K, nh, cap, Hd), device=device, dtype=compute_dt)
                scratch_v = torch.empty((B * K, nh, cap, Hd), device=device, dtype=compute_dt)

            lp0 = F.log_softmax(logits0.float(), dim=-1)  # (B, V)
            c_prob0 = torch.sigmoid(cc0[:, 2].float()).unsqueeze(1)  # type: ignore[index]  # (B, 1)
            V = lp0.shape[-1]
            hist_dt = torch.int16 if (V < 32767 and max_new_tokens < 32767 and K < 32767) else torch.int32

            top_sc0, tok_idx = lp0.topk(K, dim=-1)  # (B, K)
            tok_p0 = top_sc0.clamp_min(-30.0).exp()
            beam_conf = torch.minimum(c_prob0.expand(B, K), tok_p0)

            # Compact global backpointer tables indexed by original batch index `b`
            token_hist = torch.empty((B, max_new_tokens, K), device=device, dtype=hist_dt)
            parent_hist = torch.zeros((B, max_new_tokens, K), device=device, dtype=hist_dt)
            token_hist[:, 0, :] = tok_idx.to(hist_dt)
            last_step_written = torch.zeros(B, device=device, dtype=torch.int32)

            neg_inf = -1e9
            is_eos0 = tok_idx.eq(eos_id)
            denom0 = float(3.0 ** length_penalty)
            fin_sc = torch.where(is_eos0, top_sc0 / denom0, torch.full_like(top_sc0, neg_inf))
            fin_conf = torch.where(is_eos0, beam_conf, torch.zeros_like(beam_conf))
            fin_step = torch.zeros((B, K), device=device, dtype=hist_dt)
            fin_slot = torch.arange(K, device=device, dtype=hist_dt).unsqueeze(0).expand(B, K).clone()
            fin_sc, f0_ord = fin_sc.topk(K, dim=1)
            fin_conf = fin_conf.gather(1, f0_ord)
            fin_step = fin_step.gather(1, f0_ord)
            fin_slot = fin_slot.gather(1, f0_ord)

            beam_lp = torch.where(is_eos0, torch.full_like(top_sc0, neg_inf), top_sc0)
            tok_idx = torch.where(is_eos0, torch.full_like(tok_idx, pad_id), tok_idx)

            out_fin_sc = torch.full((B, K), neg_inf, device=device, dtype=torch.float32)
            out_fin_conf = torch.zeros((B, K), device=device, dtype=torch.float32)
            out_fin_step = torch.zeros((B, K), device=device, dtype=hist_dt)
            out_fin_slot = torch.zeros((B, K), device=device, dtype=hist_dt)
            out_act_lp = torch.full((B, K), neg_inf, device=device, dtype=torch.float32)
            out_act_conf = torch.zeros((B, K), device=device, dtype=torch.float32)

            active_orig = torch.arange(B, device=device, dtype=torch.long)
            b_off = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1) * K
            max_denom = float((max_new_tokens + 1) ** length_penalty)
            eff_sync = max(1, min(sync_every, 4 if B <= 4 else sync_every))
            max_t = 0
            k_two = min(K * 2, K * V)

            for step_t in range(2, max_new_tokens + 1):
                t = step_t - 1
                pos = step_t
                end_pos = pos + 1
                n_act = active_orig.shape[0]
                if graph_active:
                    assert runner is not None
                    if end_pos > runner.cap:
                        new_cap = min(max_seq, max(end_pos, runner.cap * 2))
                        self_k = [
                            torch.empty((n_act * K, nh, new_cap, Hd), device=device, dtype=compute_dt)
                            for _ in range(self.n_layers)
                        ]
                        self_v = [
                            torch.empty((n_act * K, nh, new_cap, Hd), device=device, dtype=compute_dt)
                            for _ in range(self.n_layers)
                        ]
                        for li in range(self.n_layers):
                            self_k[li][:, :, :pos, :] = runner.ws_self_k[li][: n_act * K, :, :pos, :]
                            self_v[li][:, :, :pos, :] = runner.ws_self_v[li][: n_act * K, :, :pos, :]
                        cross_k = [t[:n_act].clone() for t in runner.ws_cross_k]
                        cross_v = [t[:n_act].clone() for t in runner.ws_cross_v]
                        attn_mask = runner.ws_vis_mask[:n_act].clone() if has_vis_mask else None
                        scratch_k = torch.empty((n_act * K, nh, new_cap, Hd), device=device, dtype=compute_dt)
                        scratch_v = torch.empty((n_act * K, nh, new_cap, Hd), device=device, dtype=compute_dt)
                        cap = new_cap
                        graph_active = False

                if graph_active:
                    assert runner is not None
                    logits, cc = runner.step(tok_idx.view(n_act * K, 1), pos, n_act, K, has_vis_mask)
                else:
                    if end_pos > cap:
                        new_cap = min(max_seq, max(end_pos, cap * 2))
                        self._grow_kv_buffers(self_k, self_v, pos, new_cap)
                        scratch_k = torch.empty((n_act * K, nh, new_cap, Hd), device=device, dtype=compute_dt)
                        scratch_v = torch.empty((n_act * K, nh, new_cap, Hd), device=device, dtype=compute_dt)
                        cap = new_cap
                    logits, cc = self._decode_step_static(
                        tok_idx.view(n_act * K, 1),
                        pos,
                        self_k,
                        self_v,
                        cross_k,
                        cross_v,
                        attn_mask,
                        beam_k=K,
                        need_coord_head=True,
                    )

                lprobs_flat = F.log_softmax(logits.float(), dim=-1).view(n_act, K * V)
                c_prob = torch.sigmoid(cc[:, 2].float()).view(n_act, K)  # type: ignore[index]

                cand_scores = (beam_lp.unsqueeze(-1) + lprobs_flat.view(n_act, K, V)).view(n_act, K * V)
                top_sc, top_id = cand_scores.topk(k_two, dim=-1)
                cand_par = top_id // V
                cand_tok = top_id % V
                cand_tok_p = lprobs_flat.gather(1, top_id).clamp_min(-30.0).exp()
                cand_upd_conf = torch.minimum(
                    torch.minimum(beam_conf.gather(1, cand_par), c_prob.gather(1, cand_par)),
                    cand_tok_p,
                )

                # 1. Exact top-K EOS merge
                eos_sc0 = top_sc[:, :K]
                eos_tok0 = cand_tok[:, :K]
                eos_par0 = cand_par[:, :K]
                eos_cf0 = cand_upd_conf[:, :K]
                is_valid_eos = eos_tok0.eq(eos_id) & eos_sc0.gt(-1e8)
                cur_denom = float((step_t + 2) ** length_penalty)
                new_fin_sc = torch.where(is_valid_eos, eos_sc0 / cur_denom, neg_inf)

                fin_sc, f_idx = torch.cat([fin_sc, new_fin_sc], dim=1).topk(K, dim=1)
                fin_conf = torch.cat([fin_conf, eos_cf0], dim=1).gather(1, f_idx)
                new_fin_step = torch.full((n_act, K), t, device=device, dtype=hist_dt)
                fin_step = torch.cat([fin_step, new_fin_step], dim=1).gather(1, f_idx)
                fin_slot = torch.cat([fin_slot, eos_par0.to(hist_dt)], dim=1).gather(1, f_idx)

                # 2. Exact top-K non-EOS active continuations
                is_non_eos = cand_tok.ne(eos_id) & top_sc.gt(-1e8)
                act_rank_sc = torch.where(is_non_eos, top_sc, neg_inf)
                new_lp, a_idx = act_rank_sc.topk(K, dim=1)
                alive_slot = new_lp.gt(-1e8)
                new_par = torch.where(alive_slot, cand_par.gather(1, a_idx), 0)
                new_tok = torch.where(alive_slot, cand_tok.gather(1, a_idx), pad_id)
                new_conf = torch.where(alive_slot, cand_upd_conf.gather(1, a_idx), 0.0)

                token_hist[active_orig, t, :] = new_tok.to(hist_dt)
                parent_hist[active_orig, t, :] = new_par.to(hist_dt)
                last_step_written[active_orig] = t
                max_t = t

                # 3. KV cache reorder (in-place copy for CUDA graph workspace to preserve buffer addresses)
                flat_par = (b_off + new_par).view(-1)
                if graph_active:
                    assert runner is not None
                    nk = n_act * K
                    for li in range(self.n_layers):
                        torch.index_select(
                            runner.ws_self_k[li][:nk, :, :end_pos, :], 0, flat_par,
                            out=runner.ws_scratch_k[:nk, :, :end_pos, :],
                        )
                        runner.ws_self_k[li][:nk, :, :end_pos, :].copy_(runner.ws_scratch_k[:nk, :, :end_pos, :])
                        torch.index_select(
                            runner.ws_self_v[li][:nk, :, :end_pos, :], 0, flat_par,
                            out=runner.ws_scratch_v[:nk, :, :end_pos, :],
                        )
                        runner.ws_self_v[li][:nk, :, :end_pos, :].copy_(runner.ws_scratch_v[:nk, :, :end_pos, :])
                else:
                    assert scratch_k is not None and scratch_v is not None
                    for li in range(self.n_layers):
                        torch.index_select(self_k[li][:, :, :end_pos, :], 0, flat_par, out=scratch_k[:, :, :end_pos, :])
                        self_k[li], scratch_k = scratch_k, self_k[li]
                        torch.index_select(self_v[li][:, :, :end_pos, :], 0, flat_par, out=scratch_v[:, :, :end_pos, :])
                        self_v[li], scratch_v = scratch_v, self_v[li]

                beam_lp = new_lp
                beam_conf = new_conf
                tok_idx = new_tok

                # 4. Periodic GPU stopping check + active-batch compaction
                if (t % eff_sync) == 0:
                    best_act = beam_lp.max(dim=1).values
                    worst_all = fin_sc[:, K - 1]
                    if early_stopping:
                        if stop_k < K and early_stop_patience > 0:
                            kth_max_step = fin_step[:, :stop_k].max(dim=1).values.to(torch.int32)
                            tail_done = fin_sc[:, stop_k - 1].gt(-1e8) & ((t - kth_max_step) >= early_stop_patience)
                            done_mask = best_act.le(-1e8) | worst_all.gt(-1e8) | tail_done
                        else:
                            done_mask = best_act.le(-1e8) | fin_sc[:, stop_k - 1].gt(-1e8)
                    else:
                        worst_fin = fin_sc[:, stop_k - 1]
                        done_mask = best_act.le(-1e8) | (worst_fin.gt(-1e8) & worst_fin.ge(best_act / max_denom))
                    n_alive = int((~done_mask).sum().item())
                    if n_alive == 0:
                        break
                    if compact_batch and n_act > 2 and n_alive <= (n_act * 3) // 4:
                        done_idx = done_mask.nonzero(as_tuple=True)[0]
                        done_orig = active_orig[done_idx]
                        out_fin_sc[done_orig] = fin_sc[done_idx]
                        out_fin_conf[done_orig] = fin_conf[done_idx]
                        out_fin_step[done_orig] = fin_step[done_idx]
                        out_fin_slot[done_orig] = fin_slot[done_idx]
                        out_act_lp[done_orig] = beam_lp[done_idx]
                        out_act_conf[done_orig] = beam_conf[done_idx]

                        keep = (~done_mask).nonzero(as_tuple=True)[0]
                        keep_bk = (keep.unsqueeze(1) * K + torch.arange(K, device=device).unsqueeze(0)).view(-1)
                        active_orig = active_orig[keep]
                        tok_idx = tok_idx[keep]
                        beam_lp = beam_lp[keep]
                        beam_conf = beam_conf[keep]
                        fin_sc = fin_sc[keep]
                        fin_conf = fin_conf[keep]
                        fin_step = fin_step[keep]
                        fin_slot = fin_slot[keep]
                        b_off = torch.arange(n_alive, device=device, dtype=torch.long).unsqueeze(1) * K
                        if graph_active:
                            assert runner is not None
                            order = torch.cat([keep, done_idx], dim=0)
                            self._permute_in_place_layers(runner.ws_cross_k, n_act, order)
                            self._permute_in_place_layers(runner.ws_cross_v, n_act, order)
                            if has_vis_mask:
                                runner.ws_vis_mask[:n_act].copy_(runner.ws_vis_mask[:n_act].index_select(0, order))
                            all_orig[:n_act] = all_orig[:n_act].index_select(0, order)
                            nk_old = n_act * K
                            nk_new = n_alive * K
                            for li in range(self.n_layers):
                                torch.index_select(
                                    runner.ws_self_k[li][:nk_old, :, :end_pos, :], 0, keep_bk,
                                    out=runner.ws_scratch_k[:nk_new, :, :end_pos, :],
                                )
                                runner.ws_self_k[li][:nk_new, :, :end_pos, :].copy_(
                                    runner.ws_scratch_k[:nk_new, :, :end_pos, :]
                                )
                                torch.index_select(
                                    runner.ws_self_v[li][:nk_old, :, :end_pos, :], 0, keep_bk,
                                    out=runner.ws_scratch_v[:nk_new, :, :end_pos, :],
                                )
                                runner.ws_self_v[li][:nk_new, :, :end_pos, :].copy_(
                                    runner.ws_scratch_v[:nk_new, :, :end_pos, :]
                                )
                        else:
                            if attn_mask is not None:
                                attn_mask = attn_mask[keep].contiguous()
                            for li in range(self.n_layers):
                                cross_k[li] = cross_k[li][keep].contiguous()
                                cross_v[li] = cross_v[li][keep].contiguous()
                                self_k[li] = self_k[li][keep_bk].contiguous()
                                self_v[li] = self_v[li][keep_bk].contiguous()
                            scratch_k = torch.empty((n_alive * K, nh, cap, Hd), device=device, dtype=compute_dt)
                            scratch_v = torch.empty((n_alive * K, nh, cap, Hd), device=device, dtype=compute_dt)

            if out_slot_map is not None:
                inv = [0] * B
                for slot_i, orig_i in enumerate(all_orig.cpu().tolist()):
                    inv[orig_i] = slot_i
                out_slot_map[:] = inv

            # Flush remaining active items to global outputs
            out_fin_sc[active_orig] = fin_sc
            out_fin_conf[active_orig] = fin_conf
            out_fin_step[active_orig] = fin_step
            out_fin_slot[active_orig] = fin_slot
            out_act_lp[active_orig] = beam_lp
            out_act_conf[active_orig] = beam_conf

            # Single CPU transfer + instant backpointer trace reconstruction
            f_sc_c = out_fin_sc.cpu().tolist()
            f_cf_c = out_fin_conf.cpu().tolist()
            f_st_c = out_fin_step.cpu().tolist()
            f_sl_c = out_fin_slot.cpu().tolist()
            a_lp_c = out_act_lp.cpu().tolist()
            a_cf_c = out_act_conf.cpu().tolist()
            last_t_c = last_step_written.cpu().tolist()
            th_c = token_hist[:, : max_t + 1, :].cpu().tolist()
            ph_c = parent_hist[:, : max_t + 1, :].cpu().tolist()

            def _trace_prefix(b_i: int, end_t_incl: int, start_slot: int) -> List[int]:
                rev: List[int] = []
                th_b = th_c[b_i]
                ph_b = ph_c[b_i]
                cur_k = start_slot
                for s in range(end_t_incl, -1, -1):
                    rev.append(int(th_b[s][cur_k]))
                    cur_k = int(ph_b[s][cur_k])
                rev.reverse()
                return rev

            results: List[List[Tuple[float, List[int], float]]] = []
            for b in range(B):
                p_id = int(pref_cpu[b])
                cands: List[Tuple[float, List[int], float]] = []
                for k in range(K):
                    sc_v = f_sc_c[b][k]
                    if sc_v > -1e8:
                        st_e = int(f_st_c[b][k])
                        sl_e = int(f_sl_c[b][k])
                        body = _trace_prefix(b, st_e - 1, sl_e) if st_e > 0 else []
                        cands.append((float(sc_v), [bos_id, p_id] + body + [eos_id], float(f_cf_c[b][k])))
                if len(cands) < K:
                    lt = int(last_t_c[b])
                    denom_a = float((lt + 3) ** length_penalty)
                    for k in range(K):
                        lp_v = a_lp_c[b][k]
                        if lp_v > -1e8:
                            body = _trace_prefix(b, lt, k)
                            cands.append((float(lp_v / denom_a), [bos_id, p_id] + body, float(a_cf_c[b][k])))
                cands.sort(key=lambda x: x[0], reverse=True)
                results.append(cands[:K] if cands else [(-1e9, [bos_id, p_id, eos_id], 0.0)])
            return results, pred_counts, pred_presence

    @torch.inference_mode()
    def score_ring_grounding_xy(
        self,
        vis_tokens_1: Optional[torch.Tensor],
        vis_pos_1: Optional[torch.Tensor],
        vis_pad_mask_1: Optional[torch.Tensor],
        cand_seqs: List[List[int]],
        pad_id: int,
        precomputed_cross_kv: Optional[Tuple[List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> List[List[Tuple[float, float]]]:
        """Fast single-pass teacher-forced `CoordConfHead` XY trace extraction for `<r>` ring beams (`< 1 ms`)."""
        if not cand_seqs:
            return []
        device = self.embed_tokens.weight.device
        K = len(cand_seqs)
        max_len = max(len(s) for s in cand_seqs)
        inp = torch.full((K, max_len), pad_id, dtype=torch.long, device=device)
        for i, s in enumerate(cand_seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        amp_ctx, _ = self._inference_amp_and_dtype(device)
        with amp_ctx:
            if precomputed_cross_kv is not None:
                ck1, cv1, am1 = precomputed_cross_kv
                ck = [t.expand(K, -1, -1, -1) for t in ck1]
                cv = [t.expand(K, -1, -1, -1) for t in cv1]
                am = am1.expand(K, -1, -1, -1) if am1 is not None else None
                _, pred_xy, _ = self.forward_decoder_from_cross_kv(inp[:, :-1], ck, cv, am)
            else:
                assert vis_tokens_1 is not None and vis_pos_1 is not None
                vt = vis_tokens_1.expand(K, -1, -1)
                vp = vis_pos_1.expand(K, -1, -1)
                vm = vis_pad_mask_1.expand(K, -1) if vis_pad_mask_1 is not None else None
                _, pred_xy, _ = self.forward_decoder(inp[:, :-1], vt, vp, vm, start_pos=0, kv_caches=None)
        xy_cpu = pred_xy.float().tolist()
        traces: List[List[Tuple[float, float]]] = []
        for i, s in enumerate(cand_seqs):
            tr = [(0.0, 0.0)] + [(float(xy_cpu[i][t][0]), float(xy_cpu[i][t][1])) for t in range(len(s) - 1)]
            traces.append(tr)
        return traces

    @torch.inference_mode()
    def extract_batch_xy_conf(
        self,
        vis_tokens: Optional[torch.Tensor],
        vis_pos: Optional[torch.Tensor],
        vis_pad_mask: Optional[torch.Tensor],
        seqs: List[List[int]],
        pad_id: int,
        precomputed_cross_kv: Optional[Tuple[List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> Tuple[List[List[Tuple[float, float]]], List[List[float]]]:
        """Single batched teacher-forced pass through `CoordConfHead` for one sequence per image (`< 1 ms`).

        Returns `(xy_traces, conf_traces)` aligned 1-to-1 with `seqs` (`trace[pos]` predicts token `seq[pos]`).
        """
        B = len(seqs)
        if B == 0:
            return [], []
        max_len = max((len(s) for s in seqs), default=0)
        if max_len < 2:
            return [[(0.0, 0.0)] * len(s) for s in seqs], [[0.0] * len(s) for s in seqs]
        device = self.embed_tokens.weight.device
        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            if s:
                inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        amp_ctx, _ = self._inference_amp_and_dtype(device)
        with amp_ctx:
            if precomputed_cross_kv is not None:
                ck, cv, am = precomputed_cross_kv
                _, pred_xy, pred_conf_logit = self.forward_decoder_from_cross_kv(inp[:, :-1], ck, cv, am)
            else:
                assert vis_tokens is not None and vis_pos is not None
                _, pred_xy, pred_conf_logit = self.forward_decoder(
                    inp[:, :-1], vis_tokens, vis_pos, vis_pad_mask, start_pos=0, kv_caches=None
                )
        xy_cpu = pred_xy.float().cpu().tolist()
        conf_cpu = torch.sigmoid(pred_conf_logit.float()).cpu().tolist()
        xy_traces: List[List[Tuple[float, float]]] = []
        conf_traces: List[List[float]] = []
        for i, s in enumerate(seqs):
            n_s = len(s)
            if n_s == 0:
                xy_traces.append([])
                conf_traces.append([])
            else:
                xy_traces.append([(0.0, 0.0)] + [(float(xy_cpu[i][t][0]), float(xy_cpu[i][t][1])) for t in range(n_s - 1)])
                conf_traces.append([1.0] + [float(conf_cpu[i][t]) for t in range(n_s - 1)])
        return xy_traces, conf_traces
