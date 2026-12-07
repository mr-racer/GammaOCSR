"""Production Inference Interface for GammaOCSR (`ODAN-OCSR Gamma v1.1`).

Single-pass low-VRAM batch engine combining:
  - Native `bf16` weights + `channels_last` ConvNeXt-Small FPN encoder (chunked to cap VRAM).
  - Auto-routing `<ord:spatial>` / `<ord:canon>` via `ChemGraphHead`.
  - Adaptive escalation (`greedy -> beam-K` reusing cached vision tokens, with `early_stopping` and
    zero-overhead grammar-constrained fallback).
  - Full Gamma v1.1 reranker (Marginal MAP + `ChemGraphHead` + `IonChargeHead` + `ChemPlausibility` + Ring XY).
  - Single batched `< 1 ms` `CoordConfHead` pass for 2D atom coordinates and RDKit bond graph.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .beta_esmiles import (
    OdanBetaTokenizer,
    compute_ring_r_xy_distance,
    expand_odan_beta_esmiles,
    select_order_prefix,
)
from .beta_model import OdanBetaOCSRModel
from .chem_plausibility import AdaptedOSPrior, _default_prior
from .fast_inference import ImageSource, _should_escalate_adaptive, open_image_source
from .graph import cxsmiles_to_smiles_and_molfile, extract_graph_from_esmiles
from .image_io import isotropic_pad_to_uint8, normalize_uint8_batch_gpu
from .reranker import DEFAULT_RERANKER_CFG, rerank_beams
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
    """Decode & isotropically pad images, returning `(u8_nhwc, vhw, ok_idx, bad_idx, orig_wh, coord_rxry)`."""
    n = len(items)
    if n == 0:
        return None, None, [], [], [], []

    def _one(idx: int):
        try:
            im = open_image_source(items[idx])
            orig_w, orig_h = im.size
            arr, vhw, (rx, ry, _, _) = isotropic_pad_to_uint8(im, canvas_h, canvas_w)
            return idx, arr, vhw, (orig_w, orig_h), (rx, ry)
        except Exception:
            return idx, None, None, None, None

    if pool is not None and n >= 4:
        done = list(pool.map(_one, range(n)))
    else:
        done = [_one(i) for i in range(n)]

    ok_idx: List[int] = []
    bad_idx: List[int] = []
    arrs: List[np.ndarray] = []
    vhws: List[Tuple[int, int]] = []
    orig_whs: List[Tuple[int, int]] = []
    rxrys: List[Tuple[float, float]] = []

    for idx, arr, vhw, wh, rxy in done:
        if arr is not None and vhw is not None and wh is not None and rxy is not None:
            ok_idx.append(idx)
            arrs.append(arr)
            vhws.append(vhw)
            orig_whs.append(wh)
            rxrys.append(rxy)
        else:
            bad_idx.append(idx)

    if not ok_idx:
        return None, None, [], bad_idx, [], []

    if pin_memory and torch.cuda.is_available():
        u8_t = torch.empty((len(ok_idx), canvas_h, canvas_w, 3), dtype=torch.uint8, pin_memory=True)
        np_view = u8_t.numpy()
        for k, a in enumerate(arrs):
            np_view[k] = a
    else:
        u8_t = torch.from_numpy(np.stack(arrs, axis=0))
    vhw_t = torch.tensor(vhws, dtype=torch.long)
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
        encoder_chunk_size: int = 32,
        max_new_tokens: int = 360,
        length_penalty: float = 0.65,
        conf_thresh: float = 0.82,
        head_pen_thresh: float = 0.85,
        num_workers: int = 4,
        canvas_hw: Optional[Tuple[int, int]] = None,
        channels_last: bool = True,
        reranker_cfg: Optional[Dict[str, float]] = None,
        prior: Optional[AdaptedOSPrior] = None,
    ) -> None:
        if mode not in ("greedy", "adaptive", "beam"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'greedy', 'adaptive', or 'beam'")

        self.device = torch.device(device)
        self.mode = mode
        self.beam_size = int(beam_size)
        self.early_stopping = bool(early_stopping)
        self.grammar_fallback = bool(grammar_fallback)
        self.auto_route = bool(auto_route)
        self.encoder_chunk_size = int(encoder_chunk_size)
        self.max_new_tokens = int(max_new_tokens)
        self.length_penalty = float(length_penalty)
        self.conf_thresh = float(conf_thresh)
        self.head_pen_thresh = float(head_pen_thresh)
        self.num_workers = int(num_workers)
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

    @torch.inference_mode()
    def _predict_chunk(
        self,
        images: Sequence[ImageSource],
        return_atoms_bonds: bool,
        return_confidence: bool,
    ) -> List[Dict[str, Any]]:
        n = len(images)
        results: List[Dict[str, Any]] = [self._empty_result(return_atoms_bonds, return_confidence) for _ in range(n)]
        if n == 0:
            return results

        is_cuda = self.device.type == "cuda"
        u8_t, vhw_cpu, ok_idx, _, orig_whs, rxrys = _prepare_chunk_with_geom(
            images,
            self.canvas_h,
            self.canvas_w,
            pool=self._io_pool,
            pin_memory=is_cuda,
        )
        if u8_t is None or vhw_cpu is None or not ok_idx:
            return results

        B_ok = len(ok_idx)
        amp_ctx, compute_dt = self.model._inference_amp_and_dtype(self.device)
        use_cl = is_cuda and self.model.encoder.s8_down[0].weight.is_contiguous(memory_format=torch.channels_last)
        enc_chunk = self.encoder_chunk_size

        with amp_ctx:
            if enc_chunk > 0 and B_ok > enc_chunk:
                vts, vps, vms, c16s, p98s, q_chunks = [], [], [], [], [], []
                for s in range(0, B_ok, enc_chunk):
                    px_mb = normalize_uint8_batch_gpu(
                        u8_t[s : s + enc_chunk], device=self.device, dtype=compute_dt, channels_last=use_cl
                    )
                    vhw_mb = vhw_cpu[s : s + enc_chunk].to(device=self.device, non_blocking=True)
                    vt_m, vp_m, vm_m, c16_m, p98_m, q_m = self.model.encoder.forward_with_charge(px_mb, vhw_mb)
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
                self.model.encoder.chem_graph_head.last_ion_charge_logits = q_logits.detach() if q_logits is not None else None
                del px_t
        del u8_t
        enc_out = (vt, vp, vm, c16_t, p98_l)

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

        # Per-item decoded beams: list of `(raw_s, min_conf, norm_lp, token_ids)` and ring_xy_dists
        item_beams: List[List[Tuple[str, float, float, List[int]]]] = [[] for _ in range(B_ok)]
        item_rxy: List[List[float]] = [[] for _ in range(B_ok)]

        if eff_k <= 1 or is_adapt:
            seqs, _, min_conf, _, _ = self.model.generate_greedy(
                vt,
                self.tok.bos_token_id,
                pref_ids,
                self.tok.eos_token_id,
                max_new_tokens=self.max_new_tokens,
                valid_grid_hw=vhw_t,
                encoder_out=enc_out,
                return_xy=False,
                return_conf=True,
                sync_every=8,
                compact_batch=True,
            )
            mc_cpu = min_conf.float().cpu().tolist()
            esc_indices: List[int] = []

            for b_i, (sq, mc, c16_v, p98_v, q3_v, rt) in enumerate(zip(seqs, mc_cpu, c16_cpu, p98_cpu, q3_cpu, routes)):
                raw_s = self.tok.decode(sq, skip_special=True)
                if is_adapt and _should_escalate_adaptive(
                    raw_s,
                    float(mc),
                    rt,
                    c16_v,
                    p98_v,
                    q3_v,
                    conf_thresh=self.conf_thresh,
                    head_pen_thresh=self.head_pen_thresh,
                    w_carbon=self.reranker_cfg["w_carbon"],
                ):
                    esc_indices.append(b_i)
                    continue
                rxy = 0.0
                if "<r>" in raw_s:
                    tr = self.model.score_ring_grounding_xy(
                        vt[b_i : b_i + 1],
                        vp[b_i : b_i + 1],
                        vm[b_i : b_i + 1] if vm is not None else None,
                        [sq],
                        self.tok.pad_token_id,
                    )[0]
                    rxy = compute_ring_r_xy_distance(raw_s, sq, tr, self.tok)
                item_beams[b_i] = [(raw_s, float(mc), 0.0, list(sq))]
                item_rxy[b_i] = [rxy]

            if esc_indices:
                self._run_beam_subset(esc_indices, vt, vp, vm, c16_t, p98_l, vhw_t, pref_ids, eff_k, item_beams, item_rxy)
        else:
            all_idx = list(range(B_ok))
            self._run_beam_subset(all_idx, vt, vp, vm, c16_t, p98_l, vhw_t, pref_ids, eff_k, item_beams, item_rxy)

        # Full Gamma v1.1 reranker per crop
        ranked = [
            rerank_beams(
                item_beams[b_i],
                self.tok,
                c16=c16_cpu[b_i],
                p98=p98_cpu[b_i],
                q3=q3_cpu[b_i],
                ring_xy_dists=item_rxy[b_i],
                prior=self.prior,
                cfg=self.reranker_cfg,
                length_penalty=self.length_penalty,
            )
            for b_i in range(B_ok)
        ]

        # Single batched CoordConfHead pass on winning sequences (< 1 ms, reuses cached encoder features!)
        xy_traces: Optional[List[List[Tuple[float, float]]]] = None
        conf_traces: Optional[List[List[float]]] = None
        if return_atoms_bonds:
            win_seqs = [r.token_ids for r in ranked]
            xy_traces, conf_traces = self.model.extract_batch_xy_conf(vt, vp, vm, win_seqs, self.tok.pad_token_id)

        for b_i, orig_i in enumerate(ok_idx):
            rp = ranked[b_i]
            smi, molfile, _ = cxsmiles_to_smiles_and_molfile(rp.cxsmiles)
            entry: Dict[str, Any] = {"smiles": smi, "molfile": molfile}
            if return_confidence:
                entry["confidence"] = float(rp.confidence)
            if return_atoms_bonds and xy_traces is not None and conf_traces is not None:
                w_orig, h_orig = orig_whs[b_i]
                rx, ry = rxrys[b_i]
                atoms, bonds = extract_graph_from_esmiles(
                    rp.raw_esmiles,
                    rp.token_ids,
                    xy_traces[b_i],
                    conf_traces[b_i],
                    w_orig,
                    h_orig,
                    rx,
                    ry,
                    self.tok,
                )
                entry["atoms"] = atoms
                entry["bonds"] = bonds
            results[orig_i] = entry

        return results

    def _run_beam_subset(
        self,
        indices: List[int],
        vt: torch.Tensor,
        vp: torch.Tensor,
        vm: Optional[torch.Tensor],
        c16_t: torch.Tensor,
        p98_l: torch.Tensor,
        vhw_t: torch.Tensor,
        pref_ids: torch.Tensor,
        beam_size: int,
        item_beams: List[List[Tuple[str, float, float, List[int]]]],
        item_rxy: List[List[float]],
    ) -> None:
        esc_bs = max(8, min(32, len(indices)))
        for es in range(0, len(indices), esc_bs):
            sub_i = indices[es : es + esc_bs]
            idx_t = torch.tensor(sub_i, dtype=torch.long, device=self.device)
            sub_enc = (
                vt.index_select(0, idx_t),
                vp.index_select(0, idx_t),
                vm.index_select(0, idx_t) if vm is not None else None,
                c16_t.index_select(0, idx_t),
                p98_l.index_select(0, idx_t),
            )
            b_res, _, _ = self.model.generate_beam(
                sub_enc[0],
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
            )
            for b_i, cands_b in zip(sub_i, b_res):
                decoded = [
                    (self.tok.decode(sq, skip_special=True), float(cf), float(sc), list(sq))
                    for sc, sq, cf in cands_b
                ]
                if self.grammar_fallback and not any(expand_odan_beta_esmiles(d[0]) for d in decoded):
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

                rxy_dists = [0.0] * len(decoded)
                if any("<r>" in d[0] for d in decoded):
                    traces = self.model.score_ring_grounding_xy(
                        vt[b_i : b_i + 1],
                        vp[b_i : b_i + 1],
                        vm[b_i : b_i + 1] if vm is not None else None,
                        [d[3] for d in decoded],
                        self.tok.pad_token_id,
                    )
                    for ci_b, (d_ent, tr) in enumerate(zip(decoded, traces)):
                        if "<r>" in d_ent[0]:
                            rxy_dists[ci_b] = compute_ring_r_xy_distance(d_ent[0], d_ent[3], tr, self.tok)

                item_beams[b_i] = decoded
                item_rxy[b_i] = rxy_dists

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
        out: List[Dict[str, Any]] = []
        with self._lock:
            for start in range(0, len(images), bs):
                chunk = images[start : start + bs]
                out.extend(self._predict_chunk(chunk, return_atoms_bonds, return_confidence))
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
