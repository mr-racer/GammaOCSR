"""Production Inference Interface for GammaOCSR (`ODAN-OCSR Gamma v1.1`).

Single-pass low-VRAM batch engine combining:
  - Native `bf16` weights + fused SwiGLU + `channels_last` ConvNeXt-Small FPN encoder (chunked to cap VRAM).
  - Auto-routing `<ord:spatial>` / `<ord:canon>` via `ChemGraphHead`.
  - Single-pass `cross-KV` precomputation shared across greedy, beam, ring-XY, and `CoordConfHead` passes.
  - Shared-pool CUDA Graphs (`cap=128`, zero `g++` / extra deps) with automatic eager fallback for `>128` tokens.
  - Adaptive escalation (`greedy -> beam-K` with configurable `early_stop_k`) + direct `(xy, conf)` reuse
    for non-escalated greedy crops (eliminates redundant second decoder pass for ~80-85% of crops).
  - Clean two-stage API (`preprocess_image` -> `predict_prepared_gpu` -> `postprocess_item`) so both
    standalone `predict_images()` and external thread-pool servers overlap CPU I/O/RDKit with GPU inference.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .beta_esmiles import (
    OdanBetaTokenizer,
    compute_ring_r_xy_distance,
    expand_odan_beta_esmiles,
    select_order_prefix,
)
from .beta_model import OdanBetaOCSRModel, _SharedDecodeGraphRunner
from .chem_plausibility import AdaptedOSPrior, _default_prior
from .fast_inference import ImageSource, _check_escalate_adaptive, open_image_source
from .graph import cxsmiles_to_smiles_and_molfile, extract_graph_from_esmiles
from .image_io import isotropic_pad_to_uint8, normalize_uint8_batch_gpu
from .reranker import DEFAULT_RERANKER_CFG, RerankedPrediction, rerank_beams
from .smiles_grammar import generate_beam_grammar_constrained
from .spatial_esmiles import PREFIX_CANON, PREFIX_SPATIAL

_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def _resolve_dtype(dtype: Union[torch.dtype, str]) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


@dataclass
class PreprocessedCrop:
    """CPU-side resized uint8 canvas + original geometry, ready for batched GPU normalization."""

    arr_u8: np.ndarray
    vhw: Tuple[int, int]
    orig_wh: Tuple[int, int]
    rxry: Tuple[float, float]


@dataclass
class GpuBatchItem:
    """Pure-CPU output of the GPU stage for one crop, ready for thread-safe `postprocess_item()`."""

    cxsmiles: str
    raw_esmiles: str
    token_ids: List[int]
    confidence: float
    xy_trace: Optional[List[Tuple[float, float]]]
    conf_trace: Optional[List[float]]
    orig_wh: Tuple[int, int]
    rxry: Tuple[float, float]


def _prepare_one_image(src: ImageSource, canvas_h: int, canvas_w: int) -> Optional[PreprocessedCrop]:
    try:
        im = open_image_source(src)
        orig_w, orig_h = im.size
        arr, vhw, (rx, ry, _, _) = isotropic_pad_to_uint8(im, canvas_h, canvas_w)
        return PreprocessedCrop(arr_u8=arr, vhw=(int(vhw[0]), int(vhw[1])), orig_wh=(orig_w, orig_h), rxry=(rx, ry))
    except Exception:
        return None


def _pack_prepared_crops(
    crops: Sequence[Optional[PreprocessedCrop]],
    canvas_h: int,
    canvas_w: int,
    pin_memory: bool = False,
) -> Tuple[
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    List[int],
    List[Tuple[int, int]],
    List[Tuple[float, float]],
]:
    ok_idx: List[int] = []
    arrs: List[np.ndarray] = []
    vhws: List[Tuple[int, int]] = []
    orig_whs: List[Tuple[int, int]] = []
    rxrys: List[Tuple[float, float]] = []

    for idx, c in enumerate(crops):
        if c is not None:
            ok_idx.append(idx)
            arrs.append(c.arr_u8)
            vhws.append(c.vhw)
            orig_whs.append(c.orig_wh)
            rxrys.append(c.rxry)

    if not ok_idx:
        return None, None, [], [], []

    if pin_memory and torch.cuda.is_available():
        u8_t = torch.empty((len(ok_idx), canvas_h, canvas_w, 3), dtype=torch.uint8, pin_memory=True)
        np_view = u8_t.numpy()
        for k, a in enumerate(arrs):
            np_view[k] = a
    else:
        u8_t = torch.from_numpy(np.stack(arrs, axis=0))
    vhw_t = torch.tensor(vhws, dtype=torch.long)
    return u8_t, vhw_t, ok_idx, orig_whs, rxrys


def _prepare_chunk_with_geom(
    items: Sequence[ImageSource],
    canvas_h: int,
    canvas_w: int,
    pool: Optional[ThreadPoolExecutor] = None,
    pin_memory: bool = False,
) -> Tuple[
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    List[int],
    List[int],
    List[Tuple[int, int]],
    List[Tuple[float, float]],
]:
    """Backwards-compatible helper: decode & isotropically pad images into a uint8 batch."""
    n = len(items)
    if n == 0:
        return None, None, [], [], [], []
    if pool is not None and n >= 4:
        prepped = list(pool.map(lambda src: _prepare_one_image(src, canvas_h, canvas_w), items))
    else:
        prepped = [_prepare_one_image(src, canvas_h, canvas_w) for src in items]
    u8_t, vhw_t, ok_idx, orig_whs, rxrys = _pack_prepared_crops(prepped, canvas_h, canvas_w, pin_memory=pin_memory)
    ok_set = set(ok_idx)
    bad_idx = [i for i in range(n) if i not in ok_set]
    return u8_t, vhw_t, ok_idx, bad_idx, orig_whs, rxrys


class GammaOCSR:
    """Turnkey production OCSR engine for ODAN-OCSR Gamma checkpoints."""

    def __init__(
        self,
        model_path: Union[str, Path],
        device: Union[str, torch.device] = "cuda",
        dtype: Union[torch.dtype, str] = "bf16",
        mode: str = "adaptive",
        beam_size: int = 8,
        early_stopping: bool = True,
        grammar_fallback: bool = True,
        auto_route: bool = True,
        encoder_chunk_size: int = 16,
        max_new_tokens: int = 360,
        length_penalty: float = 0.65,
        conf_thresh: float = 0.82,
        head_pen_thresh: float = 0.85,
        num_workers: int = 4,
        canvas_hw: Optional[Tuple[int, int]] = None,
        channels_last: bool = True,
        reranker_cfg: Optional[Dict[str, float]] = None,
        prior: Optional[AdaptedOSPrior] = None,
        early_stop_k: Optional[int] = None,
        early_stop_patience: int = 24,
        use_cuda_graph: bool = True,
        max_graph_batch: Optional[int] = None,
        per_item_timeout_s: float = 5.0,
    ) -> None:
        if mode not in ("greedy", "adaptive", "beam"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'greedy', 'adaptive', or 'beam'")

        self.device = torch.device(device)
        self.mode = mode
        self.beam_size = int(beam_size)
        self.early_stopping = bool(early_stopping)
        self.early_stop_k = (
            int(early_stop_k)
            if early_stop_k is not None
            else (6 if (self.early_stopping and self.beam_size >= 8) else self.beam_size)
        )
        self.early_stop_patience = max(0, int(early_stop_patience))
        self.grammar_fallback = bool(grammar_fallback)
        self.auto_route = bool(auto_route)
        self.encoder_chunk_size = int(encoder_chunk_size)
        self.max_new_tokens = int(max_new_tokens)
        self.length_penalty = float(length_penalty)
        self.conf_thresh = float(conf_thresh)
        self.head_pen_thresh = float(head_pen_thresh)
        self.num_workers = int(num_workers)
        self.use_cuda_graph = bool(use_cuda_graph) and (self.device.type == "cuda")
        self.per_item_timeout_s = float(per_item_timeout_s)
        self.reranker_cfg = {**DEFAULT_RERANKER_CFG, **(reranker_cfg or {})}
        self.prior = prior if prior is not None else _default_prior()
        self._lock = threading.RLock()

        ck = torch.load(str(model_path), map_location="cpu", weights_only=False)
        sd = ck.get("ema") or ck.get("model") or ck
        use_q = bool(ck.get("use_ion_charge_head", any("charge_patch" in k for k in sd)))

        self.tok = OdanBetaTokenizer()
        self.model = OdanBetaOCSRModel(
            vocab_size=len(self.tok),
            d_model=384,
            n_layers=8,
            n_heads=8,
            ffn_dim=1024,
            use_ion_charge_head=use_q,
        )
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device)
        self.model.prepare_for_fast_inference(dtype=_resolve_dtype(dtype), channels_last=channels_last)

        if canvas_hw is None:
            res = ck.get("resolution")
            if isinstance(res, (list, tuple)) and len(res) == 2:
                canvas_hw = (int(res[0]), int(res[1]))
            else:
                canvas_hw = (448, 576)
        self.canvas_h, self.canvas_w = int(canvas_hw[0]), int(canvas_hw[1])
        self._io_pool = ThreadPoolExecutor(max_workers=self.num_workers) if self.num_workers > 0 else None

        # Optionally pre-size shared CUDA graph workspace up front so prod never resizes lazily
        if self.use_cuda_graph and max_graph_batch is not None and max_graph_batch > 0:
            n_vis_est = (self.canvas_h // 16) * (self.canvas_w // 16)
            _, compute_dt = self.model._inference_amp_and_dtype(self.device)
            b_cap = min(int(max_graph_batch), _SharedDecodeGraphRunner.BUCKETS_GREEDY[-1])
            bk_cap = max(64, b_cap, min(8, b_cap) * self.beam_size)
            self.model._get_decode_graph_runner(b_cap, n_vis_est, compute_dt, bk_needed=bk_cap)

    def close(self) -> None:
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=False)
            self._io_pool = None

    def _empty_result(self, return_atoms_bonds: bool, return_confidence: bool) -> Dict[str, Any]:
        out: Dict[str, Any] = {"smiles": "", "molfile": ""}
        if return_confidence:
            out["confidence"] = 0.0
        if return_atoms_bonds:
            out["atoms"] = []
            out["bonds"] = []
        return out

    def preprocess_image(self, image: ImageSource) -> Optional[PreprocessedCrop]:
        """Thread-safe pure-CPU image decode & isotropic resize (safe to call outside GPU lock)."""
        return _prepare_one_image(image, self.canvas_h, self.canvas_w)

    def postprocess_item(
        self,
        item: Optional[GpuBatchItem],
        return_atoms_bonds: bool = False,
        return_confidence: bool = False,
    ) -> Dict[str, Any]:
        """Thread-safe pure-CPU SMILES/molfile/2D-graph finalization (safe to call outside GPU lock)."""
        if item is None:
            return self._empty_result(return_atoms_bonds, return_confidence)
        smi, molfile, _ = cxsmiles_to_smiles_and_molfile(item.cxsmiles)
        entry: Dict[str, Any] = {"smiles": smi, "molfile": molfile}
        if return_confidence:
            entry["confidence"] = float(item.confidence)
        if return_atoms_bonds:
            if item.xy_trace is not None and item.conf_trace is not None:
                w_orig, h_orig = item.orig_wh
                rx, ry = item.rxry
                atoms, bonds = extract_graph_from_esmiles(
                    item.raw_esmiles,
                    item.token_ids,
                    item.xy_trace,
                    item.conf_trace,
                    w_orig,
                    h_orig,
                    rx,
                    ry,
                    self.tok,
                )
                entry["atoms"] = atoms
                entry["bonds"] = bonds
            else:
                entry["atoms"] = []
                entry["bonds"] = []
        return entry

    def _slice_cross_kv(
        self,
        cross_k: List[torch.Tensor],
        cross_v: List[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
        slots: List[int],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]:
        idx_t = torch.tensor(slots, dtype=torch.long, device=self.device)
        sk = [t.index_select(0, idx_t) for t in cross_k]
        sv = [t.index_select(0, idx_t) for t in cross_v]
        sm = attn_mask.index_select(0, idx_t) if attn_mask is not None else None
        return sk, sv, sm

    def _run_beam_subset(
        self,
        indices: List[int],
        slot_map: List[int],
        cross_k: List[torch.Tensor],
        cross_v: List[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
        vt: Optional[torch.Tensor],
        vp: Optional[torch.Tensor],
        vm: Optional[torch.Tensor],
        c16_t: torch.Tensor,
        p98_l: torch.Tensor,
        vhw_t: torch.Tensor,
        pref_ids: torch.Tensor,
        beam_size: int,
        item_beams: List[List[Tuple[str, float, float, List[int]]]],
        item_rxy: List[List[float]],
        esc_saved_kv: Dict[int, Tuple[List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]],
        need_coords: bool,
    ) -> None:
        # Chunk escalated subset to <= 8 so B_esc * K <= 64 always fits Shared-Pool CUDA Graph buckets!
        esc_bs = _SharedDecodeGraphRunner.BUCKETS_BEAM[-1] if self.use_cuda_graph else max(8, min(32, len(indices)))
        # When len(indices) > esc_bs and cross_k points into ws_cross_k, snapshot the full escalated slice first
        # so chunk 0's in-place beam workspace writes never overwrite chunk 1's cross-KV!
        runner = self.model._decode_graph_runner
        ck_is_ws = (runner is not None) and (cross_k[0].data_ptr() == runner.ws_cross_k[0].data_ptr())
        if ck_is_ws and len(indices) > esc_bs:
            all_slots = [slot_map[i] for i in indices]
            snap_k, snap_v, snap_m = self._slice_cross_kv(cross_k, cross_v, attn_mask, all_slots)
            pos_of_b = {b_i: p for p, b_i in enumerate(indices)}
        else:
            snap_k = snap_v = snap_m = None
            pos_of_b = {}

        for es in range(0, len(indices), esc_bs):
            sub_i = indices[es : es + esc_bs]
            idx_t = torch.tensor(sub_i, dtype=torch.long, device=self.device)
            if snap_k is not None:
                sub_pos = [pos_of_b[b_i] for b_i in sub_i]
                sub_ck, sub_cv, sub_am = self._slice_cross_kv(snap_k, snap_v, snap_m, sub_pos)
            else:
                sub_slots = [slot_map[b_i] for b_i in sub_i]
                sub_ck, sub_cv, sub_am = self._slice_cross_kv(cross_k, cross_v, attn_mask, sub_slots)

            sub_enc = (
                sub_ck[0],
                sub_cv[0],
                None,
                c16_t.index_select(0, idx_t),
                p98_l.index_select(0, idx_t),
            )
            b_res, _, _ = self.model.generate_beam(
                sub_ck[0],
                self.tok.bos_token_id,
                pref_ids.index_select(0, idx_t),
                self.tok.eos_token_id,
                self.tok.pad_token_id,
                beam_size=beam_size,
                max_new_tokens=self.max_new_tokens,
                length_penalty=self.length_penalty,
                valid_grid_hw=vhw_t.index_select(0, idx_t),
                encoder_out=sub_enc,
                sync_every=8,
                compact_batch=True,
                early_stopping=self.early_stopping,
                early_stop_k=self.early_stop_k,
                early_stop_patience=self.early_stop_patience,
                precomputed_cross_kv=(sub_ck, sub_cv, sub_am),
                use_cuda_graph=self.use_cuda_graph,
            )

            for local_j, (b_i, cands_b) in enumerate(zip(sub_i, b_res)):
                decoded = [
                    (self.tok.decode(sq, skip_special=True), float(cf), float(sc), list(sq))
                    for sc, sq, cf in cands_b
                ]
                if self.grammar_fallback and vt is not None and vp is not None and not any(
                    expand_odan_beta_esmiles(d[0]) for d in decoded
                ):
                    enc1 = (
                        vt[b_i : b_i + 1],
                        vp[b_i : b_i + 1],
                        vm[b_i : b_i + 1] if vm is not None else None,
                        c16_t[b_i : b_i + 1],
                        p98_l[b_i : b_i + 1],
                    )
                    cands_fb = generate_beam_grammar_constrained(
                        self.model,
                        self.tok,
                        enc1,
                        int(pref_ids[b_i].item()),
                        beam_size=beam_size,
                        max_new_tokens=self.max_new_tokens,
                        length_penalty=self.length_penalty,
                    )
                    dec_fb = [
                        (self.tok.decode(sq, skip_special=True), float(cf), float(sc), list(sq))
                        for sc, sq, cf in cands_fb
                    ]
                    if any(expand_odan_beta_esmiles(d[0]) for d in dec_fb):
                        cands_b, decoded = cands_fb, dec_fb

                kv1 = (
                    [t[local_j : local_j + 1] for t in sub_ck],
                    [t[local_j : local_j + 1] for t in sub_cv],
                    sub_am[local_j : local_j + 1] if sub_am is not None else None,
                )
                rxy_dists = [0.0] * len(decoded)
                if any("<r>" in d[0] for d in decoded):
                    traces = self.model.score_ring_grounding_xy(
                        None,
                        None,
                        None,
                        [d[3] for d in decoded],
                        self.tok.pad_token_id,
                        precomputed_cross_kv=kv1,
                    )
                    for ci_b, (d_ent, tr) in enumerate(zip(decoded, traces)):
                        if "<r>" in d_ent[0]:
                            rxy_dists[ci_b] = compute_ring_r_xy_distance(d_ent[0], d_ent[3], tr, self.tok)

                item_beams[b_i] = decoded
                item_rxy[b_i] = rxy_dists
                if need_coords:
                    esc_saved_kv[b_i] = kv1

    @torch.inference_mode()
    def predict_prepared_gpu(
        self,
        crops: Sequence[Optional[PreprocessedCrop]],
        return_atoms_bonds: bool = False,
        return_confidence: bool = False,
    ) -> List[Optional[GpuBatchItem]]:
        """Run the GPU stage on pre-resized crops and return pure-CPU `GpuBatchItem`s for `postprocess_item()`."""
        n = len(crops)
        out_items: List[Optional[GpuBatchItem]] = [None] * n
        if n == 0:
            return out_items

        is_cuda = self.device.type == "cuda"
        u8_t, vhw_cpu, ok_idx, orig_whs, rxrys = _pack_prepared_crops(
            crops, self.canvas_h, self.canvas_w, pin_memory=is_cuda
        )
        if u8_t is None or vhw_cpu is None or not ok_idx:
            return out_items

        B_ok = len(ok_idx)
        with self._lock:
            amp_ctx, compute_dt = self.model._inference_amp_and_dtype(self.device)
            use_cl = is_cuda and self.model.encoder.s8_down[0].weight.is_contiguous(memory_format=torch.channels_last)
            enc_chunk = self.encoder_chunk_size

            with amp_ctx:
                n_vis_est = (self.canvas_h // 16) * (self.canvas_w // 16)
                runner = (
                    self.model._get_decode_graph_runner(
                        B_ok, n_vis_est, compute_dt, bk_needed=max(64, B_ok)
                    )
                    if (self.use_cuda_graph and (self.canvas_h % 16 == 0) and (self.canvas_w % 16 == 0))
                    else None
                )
                stream_to_ws = (
                    (not self.grammar_fallback)
                    and (runner is not None)
                    and runner.can_fit(B_ok, 1, n_vis_est)
                )

                if stream_to_ws:
                    assert runner is not None
                    step_c = enc_chunk if enc_chunk > 0 else B_ok
                    c16s, p98s, q_chunks = [], [], []
                    has_any_pad = False
                    for s in range(0, B_ok, step_c):
                        e = min(B_ok, s + step_c)
                        px_mb = normalize_uint8_batch_gpu(
                            u8_t[s:e], device=self.device, dtype=compute_dt, channels_last=use_cl
                        )
                        vhw_mb = vhw_cpu[s:e].to(device=self.device, non_blocking=True)
                        vt_m, vp_m, vm_m, c16_m, p98_m, q_m = self.model.encoder.forward_with_charge(px_mb, vhw_mb)
                        del px_mb
                        self.model._precompute_cross_kv(
                            vt_m, vp_m, compute_dt, out_k=runner.ws_cross_k, out_v=runner.ws_cross_v, offset=s
                        )
                        m_chunk = self.model._build_cross_attn_mask(vm_m, e - s, vt_m.shape[1], compute_dt)
                        if m_chunk is not None:
                            has_any_pad = True
                            runner.ws_vis_mask[s:e].copy_(m_chunk)
                        else:
                            runner.ws_vis_mask[s:e].zero_()
                        del vt_m, vp_m, vm_m, m_chunk
                        c16s.append(c16_m)
                        p98s.append(p98_m)
                        if q_m is not None:
                            q_chunks.append(q_m.detach())
                    del u8_t
                    c16_t = c16s[0] if len(c16s) == 1 else torch.cat(c16s, dim=0)
                    p98_l = p98s[0] if len(p98s) == 1 else torch.cat(p98s, dim=0)
                    q_logits = (
                        (q_chunks[0] if len(q_chunks) == 1 else torch.cat(q_chunks, dim=0))
                        if q_chunks
                        else None
                    )
                    self.model.encoder.chem_graph_head.last_ion_charge_logits = q_logits
                    vhw_t = vhw_cpu.to(device=self.device, non_blocking=True)
                    cross_k = [t[:B_ok] for t in runner.ws_cross_k]
                    cross_v = [t[:B_ok] for t in runner.ws_cross_v]
                    if has_any_pad:
                        if B_ok < runner.b_max:
                            runner.ws_vis_mask[B_ok:].zero_()
                        attn_mask = runner.ws_vis_mask[:B_ok]
                    else:
                        attn_mask = None
                    vt_keep = vp_keep = vm_keep = None
                else:
                    if enc_chunk > 0 and B_ok > enc_chunk:
                        vts, vps, vms, c16s, p98s, q_chunks = [], [], [], [], [], []
                        for s in range(0, B_ok, enc_chunk):
                            px_mb = normalize_uint8_batch_gpu(
                                u8_t[s : s + enc_chunk], device=self.device, dtype=compute_dt, channels_last=use_cl
                            )
                            vhw_mb = vhw_cpu[s : s + enc_chunk].to(device=self.device, non_blocking=True)
                            vt_m, vp_m, vm_m, c16_m, p98_m, q_m = self.model.encoder.forward_with_charge(px_mb, vhw_mb)
                            del px_mb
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
                        self.model.encoder.chem_graph_head.last_ion_charge_logits = q_logits
                        vhw_t = vhw_cpu.to(device=self.device, non_blocking=True)
                    else:
                        px_t = normalize_uint8_batch_gpu(u8_t, device=self.device, dtype=compute_dt, channels_last=use_cl)
                        vhw_t = vhw_cpu.to(device=self.device, non_blocking=True)
                        vt, vp, vm, c16_t, p98_l, q_logits = self.model.encoder.forward_with_charge(px_t, vhw_t)
                        self.model.encoder.chem_graph_head.last_ion_charge_logits = (
                            q_logits.detach() if q_logits is not None else None
                        )
                        del px_t
                    del u8_t

                    N_vis = vt.shape[1]
                    attn_mask = self.model._build_cross_attn_mask(vm, B_ok, N_vis, compute_dt)
                    if runner is None and self.use_cuda_graph:
                        runner = self.model._get_decode_graph_runner(
                            B_ok, N_vis, compute_dt, bk_needed=max(64, B_ok)
                        )
                    if runner is not None and runner.can_fit(B_ok, 1, N_vis):
                        cross_k, cross_v = self.model._precompute_cross_kv(
                            vt, vp, compute_dt, out_k=runner.ws_cross_k, out_v=runner.ws_cross_v
                        )
                        if attn_mask is not None:
                            runner.ws_vis_mask[:B_ok].copy_(attn_mask)
                            if B_ok < runner.b_max:
                                runner.ws_vis_mask[B_ok:].zero_()
                            attn_mask = runner.ws_vis_mask[:B_ok]
                    else:
                        cross_k, cross_v = self.model._precompute_cross_kv(vt, vp, compute_dt)

                    if not self.grammar_fallback:
                        vt_keep = vp_keep = vm_keep = None
                        del vt, vp, vm
                    else:
                        vt_keep, vp_keep, vm_keep = vt, vp, vm

            q3_cpu = F.softmax(q_logits.float(), dim=-1).cpu().tolist() if q_logits is not None else [None] * B_ok
            c16_cpu = c16_t.float().cpu().tolist()
            p98_cpu = torch.sigmoid(p98_l.float()).cpu().tolist()

            if self.auto_route:
                routes = [select_order_prefix(c16_v, p98_v) for c16_v, p98_v in zip(c16_cpu, p98_cpu)]
            else:
                routes = [PREFIX_SPATIAL] * B_ok

            pref_ids = torch.tensor(
                [self.tok.canon_token_id if r == PREFIX_CANON else self.tok.spatial_token_id for r in routes],
                dtype=torch.long,
                device=self.device,
            )

            eff_k = 1 if self.mode == "greedy" else self.beam_size
            is_adapt = (self.mode == "adaptive") and (eff_k > 1)

            item_beams: List[List[Tuple[str, float, float, List[int]]]] = [[] for _ in range(B_ok)]
            item_rxy: List[List[float]] = [[] for _ in range(B_ok)]
            pre_expanded: List[Optional[str]] = [None] * B_ok
            greedy_xy: Optional[List[List[Tuple[float, float]]]] = None
            greedy_cf: Optional[List[List[float]]] = [] if return_atoms_bonds else None
            esc_set: set[int] = set()
            esc_saved_kv: Dict[int, Tuple[List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]] = {}

            enc_meta = (cross_k[0], cross_v[0], None, c16_t, p98_l)

            if eff_k <= 1 or is_adapt:
                slot_map: List[int] = list(range(B_ok))
                seqs, greedy_xy, min_conf, _, _ = self.model.generate_greedy(
                    cross_k[0],
                    self.tok.bos_token_id,
                    pref_ids,
                    self.tok.eos_token_id,
                    max_new_tokens=self.max_new_tokens,
                    valid_grid_hw=vhw_t,
                    encoder_out=enc_meta,
                    return_xy=return_atoms_bonds,
                    return_conf=True,
                    sync_every=8,
                    compact_batch=True,
                    precomputed_cross_kv=(cross_k, cross_v, attn_mask),
                    out_conf_traces=greedy_cf,
                    use_cuda_graph=self.use_cuda_graph,
                    out_slot_map=slot_map,
                )
                mc_cpu = min_conf.float().cpu().tolist()
                raw_strs = [self.tok.decode(sq, skip_special=True) for sq in seqs]

                if is_adapt:
                    w_carbon = self.reranker_cfg["w_carbon"]

                    def _chk(b_i: int):
                        return _check_escalate_adaptive(
                            raw_strs[b_i],
                            float(mc_cpu[b_i]),
                            routes[b_i],
                            c16_cpu[b_i],
                            p98_cpu[b_i],
                            q3_cpu[b_i],
                            conf_thresh=self.conf_thresh,
                            head_pen_thresh=self.head_pen_thresh,
                            w_carbon=w_carbon,
                        )

                    if self._io_pool is not None and B_ok >= 4:
                        chk_res = list(self._io_pool.map(_chk, range(B_ok)))
                    else:
                        chk_res = [_chk(i) for i in range(B_ok)]
                else:
                    chk_res = [(False, None, False)] * B_ok

                esc_indices: List[int] = []
                for b_i, (do_esc, exp_g, _) in enumerate(chk_res):
                    if do_esc:
                        esc_indices.append(b_i)
                        continue
                    raw_s = raw_strs[b_i]
                    rxy = 0.0
                    if "<r>" in raw_s:
                        sl = slot_map[b_i]
                        kv1 = (
                            [t[sl : sl + 1] for t in cross_k],
                            [t[sl : sl + 1] for t in cross_v],
                            attn_mask[sl : sl + 1] if attn_mask is not None else None,
                        )
                        tr = self.model.score_ring_grounding_xy(
                            None, None, None, [seqs[b_i]], self.tok.pad_token_id, precomputed_cross_kv=kv1
                        )[0]
                        rxy = compute_ring_r_xy_distance(raw_s, seqs[b_i], tr, self.tok)
                    item_beams[b_i] = [(raw_s, float(mc_cpu[b_i]), 0.0, list(seqs[b_i]))]
                    item_rxy[b_i] = [rxy]
                    pre_expanded[b_i] = exp_g

                if esc_indices:
                    esc_set = set(esc_indices)
                    self._run_beam_subset(
                        esc_indices, slot_map, cross_k, cross_v, attn_mask,
                        vt_keep, vp_keep, vm_keep, c16_t, p98_l, vhw_t, pref_ids,
                        eff_k, item_beams, item_rxy, esc_saved_kv, return_atoms_bonds,
                    )
            else:
                all_idx = list(range(B_ok))
                esc_set = set(all_idx)
                self._run_beam_subset(
                    all_idx, list(range(B_ok)), cross_k, cross_v, attn_mask,
                    vt_keep, vp_keep, vm_keep, c16_t, p98_l, vhw_t, pref_ids,
                    eff_k, item_beams, item_rxy, esc_saved_kv, return_atoms_bonds,
                )

            # Rerank: skip redundant pure_chem_head_score on 1-beam non-escalated items; parallelize across threads
            def _rerank_one(b_i: int) -> RerankedPrediction:
                return rerank_beams(
                    item_beams[b_i],
                    self.tok,
                    c16=c16_cpu[b_i],
                    p98=p98_cpu[b_i],
                    q3=q3_cpu[b_i],
                    ring_xy_dists=item_rxy[b_i],
                    prior=self.prior,
                    cfg=self.reranker_cfg,
                    length_penalty=self.length_penalty,
                    pre_expanded=pre_expanded[b_i],
                    compute_veto=False,
                    per_item_timeout_s=self.per_item_timeout_s,
                )

            if self._io_pool is not None and len(esc_set) >= 2:
                ranked = list(self._io_pool.map(_rerank_one, range(B_ok)))
            else:
                ranked = [_rerank_one(b_i) for b_i in range(B_ok)]

            # CoordConfHead: reuse greedy (xy, conf) directly for non-escalated crops; run batched pass ONLY for escalated!
            xy_all: List[Optional[List[Tuple[float, float]]]] = [None] * B_ok
            cf_all: List[Optional[List[float]]] = [None] * B_ok
            if return_atoms_bonds:
                esc_need_xy: List[int] = []
                for b_i in range(B_ok):
                    if b_i in esc_set and b_i in esc_saved_kv:
                        esc_need_xy.append(b_i)
                    elif greedy_xy is not None and greedy_cf is not None:
                        xy_all[b_i] = greedy_xy[b_i]
                        cf_all[b_i] = greedy_cf[b_i]

                if esc_need_xy:
                    esc_seqs = [ranked[b_i].token_ids for b_i in esc_need_xy]
                    cat_ck = [
                        torch.cat([esc_saved_kv[b_i][0][li] for b_i in esc_need_xy], dim=0)
                        for li in range(self.model.n_layers)
                    ]
                    cat_cv = [
                        torch.cat([esc_saved_kv[b_i][1][li] for b_i in esc_need_xy], dim=0)
                        for li in range(self.model.n_layers)
                    ]
                    has_any_am = any(esc_saved_kv[b_i][2] is not None for b_i in esc_need_xy)
                    if has_any_am:
                        n_v = cat_ck[0].shape[2]
                        cat_am = torch.cat(
                            [
                                esc_saved_kv[b_i][2]
                                if esc_saved_kv[b_i][2] is not None
                                else torch.zeros((1, 1, 1, n_v), device=self.device, dtype=compute_dt)
                                for b_i in esc_need_xy
                            ],
                            dim=0,
                        )
                    else:
                        cat_am = None
                    e_xy, e_cf = self.model.extract_batch_xy_conf(
                        None, None, None, esc_seqs, self.tok.pad_token_id,
                        precomputed_cross_kv=(cat_ck, cat_cv, cat_am),
                    )
                    for b_i, x_tr, c_tr in zip(esc_need_xy, e_xy, e_cf):
                        xy_all[b_i] = x_tr
                        cf_all[b_i] = c_tr

        for b_i, orig_i in enumerate(ok_idx):
            rp = ranked[b_i]
            out_items[orig_i] = GpuBatchItem(
                cxsmiles=rp.cxsmiles,
                raw_esmiles=rp.raw_esmiles,
                token_ids=rp.token_ids,
                confidence=float(rp.confidence),
                xy_trace=xy_all[b_i],
                conf_trace=cf_all[b_i],
                orig_wh=orig_whs[b_i],
                rxry=rxrys[b_i],
            )
        return out_items

    def _preprocess_chunk(self, chunk: Sequence[ImageSource]) -> List[Optional[PreprocessedCrop]]:
        if self._io_pool is not None and len(chunk) >= 4:
            return list(self._io_pool.map(self.preprocess_image, chunk))
        return [self.preprocess_image(im) for im in chunk]

    def _postprocess_chunk(
        self,
        items: Sequence[Optional[GpuBatchItem]],
        return_atoms_bonds: bool,
        return_confidence: bool,
    ) -> List[Dict[str, Any]]:
        if self._io_pool is not None and len(items) >= 4:
            return list(
                self._io_pool.map(
                    lambda it: self.postprocess_item(
                        it, return_atoms_bonds=return_atoms_bonds, return_confidence=return_confidence
                    ),
                    items,
                )
            )
        return [
            self.postprocess_item(it, return_atoms_bonds=return_atoms_bonds, return_confidence=return_confidence)
            for it in items
        ]

    @torch.inference_mode()
    def predict_images(
        self,
        images: Sequence[ImageSource],
        batch_size: Optional[int] = None,
        return_atoms_bonds: bool = False,
        return_confidence: bool = False,
    ) -> List[Dict[str, Any]]:
        """Predict chemical structures for a sequence of images (`PIL.Image`, RGB `np.ndarray`, bytes, or paths)."""
        if not images:
            return []
        bs = max(1, int(batch_size)) if batch_size is not None else len(images)
        chunks = [images[s : s + bs] for s in range(0, len(images), bs)]
        if len(chunks) == 1:
            prepped = self._preprocess_chunk(chunks[0])
            gpu_items = self.predict_prepared_gpu(
                prepped, return_atoms_bonds=return_atoms_bonds, return_confidence=return_confidence
            )
            return self._postprocess_chunk(gpu_items, return_atoms_bonds, return_confidence)

        # Multi-batch pipeline overlap: CPU preprocess(i+1) & postprocess(i-1) run while GPU processes batch i!
        out: List[Dict[str, Any]] = []
        pool = self._io_pool
        if pool is None:
            for ch in chunks:
                prepped = self._preprocess_chunk(ch)
                gpu_items = self.predict_prepared_gpu(
                    prepped, return_atoms_bonds=return_atoms_bonds, return_confidence=return_confidence
                )
                out.extend(self._postprocess_chunk(gpu_items, return_atoms_bonds, return_confidence))
            return out

        with ThreadPoolExecutor(max_workers=2) as stage_pool:
            next_prep: Optional[Future] = stage_pool.submit(self._preprocess_chunk, chunks[0])
            prev_post: Optional[Future] = None
            for ci in range(len(chunks)):
                assert next_prep is not None
                prepped = next_prep.result()
                if ci + 1 < len(chunks):
                    next_prep = stage_pool.submit(self._preprocess_chunk, chunks[ci + 1])
                else:
                    next_prep = None
                gpu_items = self.predict_prepared_gpu(
                    prepped, return_atoms_bonds=return_atoms_bonds, return_confidence=return_confidence
                )
                if prev_post is not None:
                    out.extend(prev_post.result())
                prev_post = stage_pool.submit(
                    self._postprocess_chunk, gpu_items, return_atoms_bonds, return_confidence
                )
            if prev_post is not None:
                out.extend(prev_post.result())
        return out

    def predict_image(
        self,
        image: ImageSource,
        return_atoms_bonds: bool = False,
        return_confidence: bool = False,
    ) -> Dict[str, Any]:
        return self.predict_images(
            [image], batch_size=1, return_atoms_bonds=return_atoms_bonds, return_confidence=return_confidence
        )[0]

    def predict_image_file(
        self,
        image_file: Union[str, Path],
        return_atoms_bonds: bool = False,
        return_confidence: bool = False,
    ) -> Dict[str, Any]:
        return self.predict_image(
            image_file, return_atoms_bonds=return_atoms_bonds, return_confidence=return_confidence
        )
