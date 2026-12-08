"""High-Throughput Low-VRAM Batch Inference Engine for ODAN-OCSR (Beta / Gamma).

Combines all verified zero-regression speedups across `beam=1`, `beam=4/8`, and `adaptive`:
1. Native `bf16` weights (`~108 MB` vs `216 MB` fp32) + `channels_last` ConvNeXt encoder.
2. Async multi-threaded CPU image decoding & exact `PIL.BICUBIC` isotropic padding into reusable
   pinned `uint8` `(B, H, W, 3)` buffers (`4×` less RAM / PCIe traffic), overlapped with GPU decoding.
3. Fused GPU `uint8 -> bf16` ImageNet normalization (`permute(0, 3, 1, 2)` is natively `channels_last` zero-copy).
4. Single-pass chunked vision encoder (`enc_chunk_size=32` keeps peak VRAM `~2.1–3.5 GiB` even at `B=128..192`)
   + per-item `<ord:canon>` / `<ord:spatial>` auto-routing (eliminates double image read & double encode!).
5. Static doubling self-KV cache, zero per-token GPU->CPU syncs, active-batch compaction, and shared
   un-repeated cross-KV in beam search (`K×` less VRAM & HBM reads, exact `length_penalty` + `min_conf`).
6. Adaptive escalation (`greedy -> beam-K`) reuses already-encoded `vis_tokens` for uncertain / metal / `<r>` crops.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import io
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .beta_esmiles import (
    OdanBetaTokenizer,
    compute_ring_r_xy_distance,
    expand_odan_beta_esmiles,
    pure_chem_head_score,
    select_order_prefix,
)
from .beta_model import OdanBetaOCSRModel
from .image_io import isotropic_pad_to_uint8, normalize_uint8_batch_gpu
from .spatial_esmiles import PREFIX_CANON, PREFIX_SPATIAL

ImageSource = Union[str, Path, Image.Image, np.ndarray, bytes, dict]


def open_image_source(src: ImageSource) -> Image.Image:
    """Load an image from a path, `PIL.Image`, RGB `np.ndarray`, raw bytes, or panel record dict."""
    if isinstance(src, Image.Image):
        return src if src.mode == "RGB" else src.convert("RGB")
    if isinstance(src, np.ndarray):
        arr = np.ascontiguousarray(src)
        if arr.ndim == 2:
            return Image.fromarray(arr).convert("RGB")
        if arr.ndim == 3 and arr.shape[2] == 4:
            return Image.fromarray(arr[:, :, :3].astype(np.uint8), mode="RGB")
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if isinstance(src, (str, Path)):
        with Image.open(src) as im:
            return im.convert("RGB")
    if isinstance(src, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(src)) as im:
            return im.convert("RGB")
    if isinstance(src, dict):
        p = src.get("image_path")
        if p:
            with Image.open(p) as im:
                return im.convert("RGB")
        tp = src.get("tar_path")
        if tp:
            with open(tp, "rb") as f:
                f.seek(int(src["byte_offset"]))
                raw = f.read(int(src["byte_len"]))
            with Image.open(io.BytesIO(raw)) as im:
                return im.convert("RGB")
        raise FileNotFoundError(f"Panel item {src.get('id')} has neither image_path nor tar_path")
    raise TypeError(f"Unsupported image source type: {type(src)!r}")


def prepare_uint8_chunk(
    items: Sequence[Any],
    canvas_h: int,
    canvas_w: int,
    pool: Optional[ThreadPoolExecutor] = None,
    loader: Callable[[Any], Image.Image] = open_image_source,
    pin_memory: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[int], List[int]]:
    """Decode & isotropically pad `items` in parallel into a single `(N_ok, H, W, 3)` `uint8` tensor.

    Returns `(u8_nhwc, valid_grid_hw, ok_indices, failed_indices)`.
    Uses exact `PIL.Image.Resampling.BICUBIC` geometry matching training (releases GIL across threads).
    """
    n = len(items)
    if n == 0:
        return None, None, [], []

    def _one(idx: int) -> Tuple[int, Optional[np.ndarray], Optional[Tuple[int, int]]]:
        try:
            im = loader(items[idx])
            arr, vhw, _ = isotropic_pad_to_uint8(im, canvas_h, canvas_w)
            return idx, arr, vhw
        except Exception:
            return idx, None, None

    if pool is not None and n >= 4:
        done = list(pool.map(_one, range(n)))
    else:
        done = [_one(i) for i in range(n)]

    ok_idx: List[int] = []
    bad_idx: List[int] = []
    arrs: List[np.ndarray] = []
    vhws: List[Tuple[int, int]] = []
    for idx, arr, vhw in done:
        if arr is not None and vhw is not None:
            ok_idx.append(idx)
            arrs.append(arr)
            vhws.append(vhw)
        else:
            bad_idx.append(idx)

    if not ok_idx:
        return None, None, [], bad_idx

    # Single contiguous uint8 tensor (optional pinned memory for async PCIe DMA)
    if pin_memory and torch.cuda.is_available():
        u8_t = torch.empty((len(ok_idx), canvas_h, canvas_w, 3), dtype=torch.uint8, pin_memory=True)
        np_view = u8_t.numpy()
        for k, a in enumerate(arrs):
            np_view[k] = a
    else:
        u8_t = torch.from_numpy(np.stack(arrs, axis=0))
    vhw_t = torch.tensor(vhws, dtype=torch.long)
    return u8_t, vhw_t, ok_idx, bad_idx


def recommended_batch_sizes(
    vram_budget_gb: float = 5.0,
    canvas_h: int = 448,
    canvas_w: int = 576,
    beam_size: int = 1,
) -> Tuple[int, int]:
    """Return `(batch_size, encoder_chunk_size)` tailored to stay comfortably inside `vram_budget_gb`."""
    # Scale relative to native 448x576 (1008 tokens); leave ~0.9 GiB for CUDA ctx + weights (108 MB)
    usable_mib = max(512.0, vram_budget_gb * 1024.0 - 950.0)
    px_scale = (canvas_h * canvas_w) / float(448 * 576)
    enc_chunk = max(8, min(48, int(round(32.0 / max(0.5, px_scale)))))
    if beam_size <= 1:
        # ~12.4 MB cross-KV + ~2.5 MB self-KV (lazy 96->192) per image at 448x576
        per_img = 16.5 * px_scale
        bs = int(usable_mib // per_img)
        bs = max(16, min(256, (bs // 8) * 8))
    else:
        # Shared un-repeated cross-KV (~12.4 MB/img) + K * ~1.5 MB self-KV/img
        per_img = (13.5 + 1.8 * beam_size) * px_scale
        bs = int(usable_mib // per_img)
        bs = max(8, min(96, (bs // 4) * 4))
    return bs, enc_chunk


def _default_prefix_for_item(it: dict) -> str:
    pref_raw = it.get("pref")
    if pref_raw in (PREFIX_CANON, "canon"):
        return PREFIX_CANON
    if pref_raw in (PREFIX_SPATIAL, "spatial"):
        return PREFIX_SPATIAL
    return PREFIX_CANON if it.get("is_metal") else PREFIX_SPATIAL


def _check_escalate_adaptive(
    raw_g: str,
    conf_g: float,
    route: str,
    c16: Optional[List[float]],
    p98: Optional[List[float]],
    q3: Optional[List[float]],
    conf_thresh: float = 0.82,
    head_pen_thresh: float = 0.85,
    w_carbon: float = 1.0,
) -> Tuple[bool, Optional[str], bool]:
    """Return `(should_escalate, expanded_cxsmiles, head_veto)` so non-escalated items reuse `exp_g`."""
    if not raw_g or conf_g < conf_thresh or "<r>" in raw_g or route == PREFIX_CANON:
        return True, None, False
    exp_g = expand_odan_beta_esmiles(raw_g)
    if not exp_g:
        return True, None, False
    pen_g, vt_g = pure_chem_head_score(exp_g, c16, p98, w_carbon=w_carbon, head_ion_charge_probs=q3)
    return bool(vt_g or pen_g > head_pen_thresh), exp_g, bool(vt_g)


def _should_escalate_adaptive(
    raw_g: str,
    conf_g: float,
    route: str,
    c16: Optional[List[float]],
    p98: Optional[List[float]],
    q3: Optional[List[float]],
    conf_thresh: float = 0.82,
    head_pen_thresh: float = 0.85,
    w_carbon: float = 1.0,
) -> bool:
    esc, _, _ = _check_escalate_adaptive(
        raw_g, conf_g, route, c16, p98, q3,
        conf_thresh=conf_thresh, head_pen_thresh=head_pen_thresh, w_carbon=w_carbon,
    )
    return esc


@torch.inference_mode()
def run_fast_panel_inference(
    model: OdanBetaOCSRModel,
    tok: OdanBetaTokenizer,
    panel: Sequence[dict],
    canvas_h: int = 448,
    canvas_w: int = 576,
    beam_size: int = 1,
    batch_size: Optional[int] = None,
    auto_route: bool = False,
    adaptive: bool = False,
    max_new_tokens: int = 360,
    length_penalty: float = 0.65,
    encoder_chunk_size: int = 32,
    num_workers: int = 6,
    early_stopping: bool = False,
    sync_every: int = 8,
    compact_batch: bool = True,
    conf_thresh: float = 0.82,
    head_pen_thresh: float = 0.85,
    pin_memory: bool = True,
    grammar_fallback: bool = False,
    loader: Callable[[dict], Image.Image] = open_image_source,
) -> Tuple[Dict[str, dict], float]:
    """Single-pass, prefetch-pipelined, static-KV batch inference returning `({id: record}, ms_per_crop)`.

    Works seamlessly with BOTH:
    - native `bf16` models prepared via `model.prepare_for_fast_inference()` (maximum speed, lowest VRAM), AND
    - `fp32` training EMA models (runs transparently under `torch.autocast("cuda", bf16)` without mutating weights).

    Output dict format matches `train_odan_gamma.run_inference_on_panel`:
      `{id: {"beams": [(raw_s, conf, norm_lp), ...], "c16": [...], "p98": [...], "q3": [...] | None,
             "ring_xy_dists": [...], "route": "<ord:spatial>" | "<ord:canon>"}}`
    """
    model.eval()
    n_total = len(panel)
    if n_total == 0:
        return {}, 0.0

    device = model.embed_tokens.weight.device
    is_cuda = device.type == "cuda"
    amp_ctx, compute_dt = model._inference_amp_and_dtype(device)
    use_cl = is_cuda and model.encoder.s8_down[0].weight.is_contiguous(memory_format=torch.channels_last)

    if batch_size is None:
        eff_k = 1 if (beam_size <= 1 or adaptive) else beam_size
        batch_size, rec_enc = recommended_batch_sizes(5.0, canvas_h, canvas_w, beam_size=eff_k)
        encoder_chunk_size = min(encoder_chunk_size, rec_enc) if encoder_chunk_size > 0 else rec_enc
    bs = max(1, int(batch_size))

    chunks: List[Sequence[dict]] = [panel[s : s + bs] for s in range(0, n_total, bs)]
    preds: Dict[str, dict] = {}
    t0 = time.perf_counter()

    # Overlap CPU decoding/BICUBIC-resize of chunk `i+1` while GPU decodes chunk `i`!
    workers = max(0, int(num_workers))
    io_pool = ThreadPoolExecutor(max_workers=workers) if (workers > 0 and n_total >= 4) else None
    prefetch_pool = ThreadPoolExecutor(max_workers=1) if (workers > 0 and len(chunks) > 1) else None

    def _load_chunk(ch: Sequence[dict]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[int], List[int]]:
        return prepare_uint8_chunk(ch, canvas_h, canvas_w, pool=io_pool, loader=loader, pin_memory=(pin_memory and is_cuda))

    try:
        next_fut: Optional[Future] = prefetch_pool.submit(_load_chunk, chunks[0]) if prefetch_pool is not None else None

        for ci, chunk in enumerate(chunks):
            if next_fut is not None:
                u8_t, vhw_cpu, ok_idx, bad_idx = next_fut.result()
                if ci + 1 < len(chunks) and prefetch_pool is not None:
                    next_fut = prefetch_pool.submit(_load_chunk, chunks[ci + 1])
                else:
                    next_fut = None
            else:
                u8_t, vhw_cpu, ok_idx, bad_idx = _load_chunk(chunk)

            for bi in bad_idx:
                preds[chunk[bi]["id"]] = {"beams": [], "c16": None, "p98": None, "q3": None, "ring_xy_dists": []}
            if u8_t is None or vhw_cpu is None or not ok_idx:
                continue

            ok_items = [chunk[i] for i in ok_idx]
            B_ok = len(ok_items)

            # Single-pass chunked vision encoding: normalize uint8 chunk-by-chunk on GPU so pixel tensor stays tiny!
            with amp_ctx:
                if encoder_chunk_size > 0 and B_ok > encoder_chunk_size:
                    vts, vps, vms, c16s, p98s, q_chunks = [], [], [], [], [], []
                    for s in range(0, B_ok, encoder_chunk_size):
                        px_mb = normalize_uint8_batch_gpu(
                            u8_t[s : s + encoder_chunk_size], device=device, dtype=compute_dt, channels_last=use_cl
                        )
                        vhw_mb = vhw_cpu[s : s + encoder_chunk_size].to(device=device, non_blocking=True)
                        vt_m, vp_m, vm_m, c16_m, p98_m, q_m = model.encoder.forward_with_charge(px_mb, vhw_mb)
                        vts.append(vt_m)
                        vps.append(vp_m)
                        vms.append(vm_m)
                        c16s.append(c16_m)
                        p98s.append(p98_m)
                        if q_m is not None:
                            q_chunks.append(q_m.detach())
                    vt = torch.cat(vts, dim=0)
                    vp = torch.cat(vps, dim=0)
                    vm = torch.cat(vms, dim=0) if vms[0] is not None else None
                    c16_t = torch.cat(c16s, dim=0)
                    p98_l = torch.cat(p98s, dim=0)
                    q_logits = torch.cat(q_chunks, dim=0) if q_chunks else None
                    model.encoder.chem_graph_head.last_ion_charge_logits = q_logits
                    vhw_t = vhw_cpu.to(device=device, non_blocking=True)
                else:
                    px_t = normalize_uint8_batch_gpu(u8_t, device=device, dtype=compute_dt, channels_last=use_cl)
                    vhw_t = vhw_cpu.to(device=device, non_blocking=True)
                    vt, vp, vm, c16_t, p98_l, q_logits = model.encoder.forward_with_charge(px_t, vhw_t)
                    model.encoder.chem_graph_head.last_ion_charge_logits = q_logits.detach() if q_logits is not None else None
                    del px_t
            del u8_t
            enc_out = (vt, vp, vm, c16_t, p98_l)

            q3_cpu = F.softmax(q_logits.float(), dim=-1).cpu().tolist() if q_logits is not None else [None] * B_ok
            c16_cpu = c16_t.float().cpu().tolist()
            p98_cpu = torch.sigmoid(p98_l.float()).cpu().tolist()

            if auto_route:
                routes = [select_order_prefix(c16_v, p98_v) for c16_v, p98_v in zip(c16_cpu, p98_cpu)]
            else:
                routes = [_default_prefix_for_item(it) for it in ok_items]
            pref_ids = torch.tensor(
                [tok.canon_token_id if r in (PREFIX_CANON, "canon") else tok.spatial_token_id for r in routes],
                dtype=torch.long,
                device=device,
            )
            # Dummy 0-byte placeholder since `encoder_out` is always supplied
            dummy_px = vt

            if beam_size <= 1 or adaptive:
                # Skip allocating full (B, T, 2) XY tensor; compute XY lazily ONLY for `<r>` hits!
                seqs, _, min_conf, _, _ = model.generate_greedy(
                    dummy_px,
                    tok.bos_token_id,
                    pref_ids,
                    tok.eos_token_id,
                    max_new_tokens=max_new_tokens,
                    valid_grid_hw=vhw_t,
                    encoder_out=enc_out,
                    return_xy=False,
                    return_conf=True,
                    sync_every=sync_every,
                    compact_batch=compact_batch,
                )
                mc_cpu = min_conf.float().cpu().tolist()
                esc_indices: List[int] = []

                for b_i, (it, sq, mc, c16_v, p98_v, q3_v, rt) in enumerate(
                    zip(ok_items, seqs, mc_cpu, c16_cpu, p98_cpu, q3_cpu, routes)
                ):
                    raw_s = tok.decode(sq, skip_special=True)
                    if adaptive and beam_size > 1 and _should_escalate_adaptive(
                        raw_s, float(mc), rt, c16_v, p98_v, q3_v, conf_thresh=conf_thresh, head_pen_thresh=head_pen_thresh
                    ):
                        esc_indices.append(b_i)
                        continue
                    rxy = 0.0
                    if "<r>" in raw_s:
                        tr = model.score_ring_grounding_xy(
                            vt[b_i : b_i + 1],
                            vp[b_i : b_i + 1],
                            vm[b_i : b_i + 1] if vm is not None else None,
                            [sq],
                            tok.pad_token_id,
                        )[0]
                        rxy = compute_ring_r_xy_distance(raw_s, sq, tr, tok)
                    preds[it["id"]] = {
                        "beams": [(raw_s, float(mc), 0.0)],
                        "c16": c16_v,
                        "p98": p98_v,
                        "q3": q3_v,
                        "ring_xy_dists": [rxy],
                        "route": rt,
                    }

                # Escalate ONLY uncertain/metal/`<r>` subset into shared-cross-KV Beam-K reusing cached `vt, vp, vm`!
                if esc_indices:
                    esc_bs = max(8, min(32, len(esc_indices)))
                    for es in range(0, len(esc_indices), esc_bs):
                        sub_i = esc_indices[es : es + esc_bs]
                        idx_t = torch.tensor(sub_i, dtype=torch.long, device=device)
                        sub_enc = (
                            vt.index_select(0, idx_t),
                            vp.index_select(0, idx_t),
                            vm.index_select(0, idx_t) if vm is not None else None,
                            c16_t.index_select(0, idx_t),
                            p98_l.index_select(0, idx_t),
                        )
                        b_res, _, _ = model.generate_beam(
                            sub_enc[0],
                            tok.bos_token_id,
                            pref_ids.index_select(0, idx_t),
                            tok.eos_token_id,
                            tok.pad_token_id,
                            beam_size=beam_size,
                            max_new_tokens=max_new_tokens,
                            length_penalty=length_penalty,
                            valid_grid_hw=vhw_t.index_select(0, idx_t),
                            encoder_out=sub_enc,
                            sync_every=sync_every,
                            compact_batch=compact_batch,
                            early_stopping=early_stopping,
                        )
                        for b_i, cands_b in zip(sub_i, b_res):
                            it = ok_items[b_i]
                            decoded = [(tok.decode(sq, skip_special=True), float(cf), float(sc)) for sc, sq, cf in cands_b]
                            if grammar_fallback and not any(expand_odan_beta_esmiles(d[0]) for d in decoded):
                                from .smiles_grammar import generate_beam_grammar_constrained
                                enc1 = (
                                    vt[b_i : b_i + 1], vp[b_i : b_i + 1],
                                    vm[b_i : b_i + 1] if vm is not None else None,
                                    c16_t[b_i : b_i + 1], p98_l[b_i : b_i + 1],
                                )
                                cands_fb = generate_beam_grammar_constrained(
                                    model, tok, enc1, int(pref_ids[b_i].item()),
                                    beam_size=beam_size, max_new_tokens=max_new_tokens, length_penalty=length_penalty,
                                )
                                dec_fb = [(tok.decode(sq, skip_special=True), float(cf), float(sc)) for sc, sq, cf in cands_fb]
                                if any(expand_odan_beta_esmiles(d[0]) for d in dec_fb):
                                    cands_b, decoded = cands_fb, dec_fb
                            rxy_dists = [0.0] * len(decoded)
                            if any("<r>" in d[0] for d in decoded):
                                traces = model.score_ring_grounding_xy(
                                    vt[b_i : b_i + 1],
                                    vp[b_i : b_i + 1],
                                    vm[b_i : b_i + 1] if vm is not None else None,
                                    [sq for _, sq, _ in cands_b],
                                    tok.pad_token_id,
                                )
                                for ci_b, ((raw_s, _, _), (_, sq, _), tr) in enumerate(zip(decoded, cands_b, traces)):
                                    if "<r>" in raw_s:
                                        rxy_dists[ci_b] = compute_ring_r_xy_distance(raw_s, sq, tr, tok)
                            preds[it["id"]] = {
                                "beams": decoded,
                                "c16": c16_cpu[b_i],
                                "p98": p98_cpu[b_i],
                                "q3": q3_cpu[b_i],
                                "ring_xy_dists": rxy_dists,
                                "route": routes[b_i],
                            }
            else:
                b_res, _, _ = model.generate_beam(
                    dummy_px,
                    tok.bos_token_id,
                    pref_ids,
                    tok.eos_token_id,
                    tok.pad_token_id,
                    beam_size=beam_size,
                    max_new_tokens=max_new_tokens,
                    length_penalty=length_penalty,
                    valid_grid_hw=vhw_t,
                    encoder_out=enc_out,
                    sync_every=sync_every,
                    compact_batch=compact_batch,
                    early_stopping=early_stopping,
                )
                for b_i, (it, cands_b, c16_v, p98_v, q3_v, rt) in enumerate(
                    zip(ok_items, b_res, c16_cpu, p98_cpu, q3_cpu, routes)
                ):
                    decoded = [(tok.decode(sq, skip_special=True), float(cf), float(sc)) for sc, sq, cf in cands_b]
                    if grammar_fallback and not any(expand_odan_beta_esmiles(d[0]) for d in decoded):
                        from .smiles_grammar import generate_beam_grammar_constrained
                        enc1 = (
                            vt[b_i : b_i + 1], vp[b_i : b_i + 1],
                            vm[b_i : b_i + 1] if vm is not None else None,
                            c16_t[b_i : b_i + 1], p98_l[b_i : b_i + 1],
                        )
                        cands_fb = generate_beam_grammar_constrained(
                            model, tok, enc1, int(pref_ids[b_i].item()),
                            beam_size=beam_size, max_new_tokens=max_new_tokens, length_penalty=length_penalty,
                        )
                        dec_fb = [(tok.decode(sq, skip_special=True), float(cf), float(sc)) for sc, sq, cf in cands_fb]
                        if any(expand_odan_beta_esmiles(d[0]) for d in dec_fb):
                            cands_b, decoded = cands_fb, dec_fb
                    rxy_dists = [0.0] * len(decoded)
                    if any("<r>" in d[0] for d in decoded):
                        traces = model.score_ring_grounding_xy(
                            vt[b_i : b_i + 1],
                            vp[b_i : b_i + 1],
                            vm[b_i : b_i + 1] if vm is not None else None,
                            [sq for _, sq, _ in cands_b],
                            tok.pad_token_id,
                        )
                        for ci_b, ((raw_s, _, _), (_, sq, _), tr) in enumerate(zip(decoded, cands_b, traces)):
                            if "<r>" in raw_s:
                                rxy_dists[ci_b] = compute_ring_r_xy_distance(raw_s, sq, tr, tok)
                    preds[it["id"]] = {
                        "beams": decoded,
                        "c16": c16_v,
                        "p98": p98_v,
                        "q3": q3_v,
                        "ring_xy_dists": rxy_dists,
                        "route": rt,
                    }
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=False)
        if io_pool is not None:
            io_pool.shutdown(wait=False)

    ms_per_crop = 1000.0 * (time.perf_counter() - t0) / max(1, n_total)
    return preds, ms_per_crop


@dataclass
class BatchPrediction:
    raw_esmiles: str
    smiles: Optional[str]
    confidence: float
    route: str
    beams: List[Tuple[str, float, float]]
    c16: Optional[List[float]] = None
    p98: Optional[List[float]] = None
    q3: Optional[List[float]] = None
    ring_xy_dists: Optional[List[float]] = None


class OdanBatchPredictor:
    """Turnkey native-`bf16` batch predictor for ODAN-OCSR Beta / Gamma checkpoints."""

    def __init__(
        self,
        model: OdanBetaOCSRModel,
        tok: OdanBetaTokenizer,
        canvas_h: int = 448,
        canvas_w: int = 576,
        num_workers: int = 6,
        vram_budget_gb: float = 5.0,
    ) -> None:
        self.model = model
        self.tok = tok
        self.canvas_h = int(canvas_h)
        self.canvas_w = int(canvas_w)
        self.num_workers = int(num_workers)
        self.vram_budget_gb = float(vram_budget_gb)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Union[str, Path],
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        channels_last: bool = True,
        canvas_hw: Optional[Tuple[int, int]] = None,
        num_workers: int = 6,
        vram_budget_gb: float = 5.0,
    ) -> "OdanBatchPredictor":
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ck.get("ema") or ck.get("model") or ck
        use_q = bool(ck.get("use_ion_charge_head", any("charge_patch" in k for k in sd)))
        tok = OdanBetaTokenizer()
        model = OdanBetaOCSRModel(
            vocab_size=len(tok),
            d_model=384,
            n_layers=8,
            n_heads=8,
            ffn_dim=1024,
            use_ion_charge_head=use_q,
        )
        model.load_state_dict(sd, strict=True)
        model.to(device)
        model.prepare_for_fast_inference(dtype=dtype, channels_last=channels_last)
        if canvas_hw is None:
            res = ck.get("resolution")
            if isinstance(res, (list, tuple)) and len(res) == 2:
                canvas_hw = (int(res[0]), int(res[1]))
            else:
                canvas_hw = (448, 576)
        return cls(
            model=model,
            tok=tok,
            canvas_h=canvas_hw[0],
            canvas_w=canvas_hw[1],
            num_workers=num_workers,
            vram_budget_gb=vram_budget_gb,
        )

    @torch.inference_mode()
    def predict_batch(
        self,
        images: Sequence[ImageSource],
        mode: str = "adaptive",
        beam_size: int = 8,
        batch_size: Optional[int] = None,
        auto_route: bool = True,
        default_prefix: str = PREFIX_SPATIAL,
        max_new_tokens: int = 360,
        length_penalty: float = 0.65,
        early_stopping: bool = False,
        grammar_fallback: bool = True,
        expand_smiles: bool = True,
    ) -> Tuple[List[BatchPrediction], float]:
        """Predict SMILES for a list of image paths, `PIL.Image`s, raw bytes, or panel dicts.

        `mode`:
          - `"greedy"`: fastest (`beam_size=1`).
          - `"adaptive"`: greedy first, reuses encoder features to escalate uncertain / metal / `<r>` to `beam_size`.
          - `"beam"`: full shared-cross-KV A* `beam_size` search for every image.
        """
        assert mode in ("greedy", "adaptive", "beam"), f"Unknown mode: {mode!r}"
        eff_k = 1 if mode == "greedy" else int(beam_size)
        is_adapt = mode == "adaptive" and eff_k > 1
        rec_bs, enc_chunk = recommended_batch_sizes(
            self.vram_budget_gb, self.canvas_h, self.canvas_w, beam_size=(1 if is_adapt else eff_k)
        )
        bs = rec_bs if batch_size is None else int(batch_size)

        panel = [{"id": str(i), "_src": src, "pref": default_prefix} for i, src in enumerate(images)]
        raw_preds, ms_per_img = run_fast_panel_inference(
            self.model,
            self.tok,
            panel,
            canvas_h=self.canvas_h,
            canvas_w=self.canvas_w,
            beam_size=eff_k,
            batch_size=bs,
            auto_route=auto_route,
            adaptive=is_adapt,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            encoder_chunk_size=enc_chunk,
            num_workers=self.num_workers,
            early_stopping=early_stopping,
            grammar_fallback=grammar_fallback,
            loader=lambda d: open_image_source(d["_src"]),
        )
        out: List[BatchPrediction] = []
        for i in range(len(images)):
            ent = raw_preds.get(str(i), {})
            beams = ent.get("beams") or []
            raw_s, conf, _ = beams[0] if beams else ("", 0.0, -1e9)
            smi = expand_odan_beta_esmiles(raw_s) if (expand_smiles and raw_s) else None
            out.append(
                BatchPrediction(
                    raw_esmiles=raw_s,
                    smiles=smi,
                    confidence=float(conf),
                    route=ent.get("route", default_prefix),
                    beams=beams,
                    c16=ent.get("c16"),
                    p98=ent.get("p98"),
                    q3=ent.get("q3"),
                    ring_xy_dists=ent.get("ring_xy_dists"),
                )
            )
        return out, ms_per_img
