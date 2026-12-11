"""Gamma v1.1 Beam Reranker (Marginal MAP + ChemGraphHead + IonChargeHead + ChemPlausibility + Ring 2D XY).

Implements the exact production reranking recipe from ODAN-OCSR Gamma v1.1:
  - Expands E-SMILES 2.0 (`<a>`, `<r>`, `<c>`, `<d>`) via `expand_odan_beta_esmiles`.
  - Applies `metal-coord-canon-v4` (`canon_v3`, Option A) to metal-containing candidates.
  - Groups canonical equivalents and computes softmax-weighted length-normalized Marginal MAP log-prob.
  - Scores each group with `pure_chem_head_score` (16 counts + 98 presence + 3-class IonChargeHead),
    Tier-1/Tier-2 organometallic plausibility (`chem_plausibility`), and 2D `<r>` ring grounding distance.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

from .beta_esmiles import (
    OdanBetaTokenizer,
    canonical_markush_signature,
    expand_odan_beta_esmiles,
    is_chemically_valid_cxsmiles,
    pure_chem_head_score,
)
from .chem_plausibility import AdaptedOSPrior, _default_prior, evaluate_plausibility
from .metal_canon_v4 import canon_v3, is_metal

RDLogger.DisableLog("rdApp.*")

# Calibrated strictly on cal_* in Gamma v1.1 (gamma_v1_1_final_report.json)
DEFAULT_RERANKER_CFG: Dict[str, float] = {
    "w_head": 0.25,
    "w_carbon": 1.0,
    "w_ion_charge": 0.35,
    "q_conf_thresh": 0.85,
    "w_same": 0.02,
    "w_diff": 0.005,
    "beta_vec": 0.15,
    "lambda_xy": 0.25,
    "w_hard": 2.5,
}


@dataclass
class RerankedPrediction:
    cxsmiles: str
    raw_esmiles: str
    token_ids: List[int]
    confidence: float
    veto: bool
    is_metal: bool
    is_markush: bool


def _has_metal_in_cxsmiles(cx_smi: str) -> bool:
    core = (cx_smi or "").split(" |")[0].strip()
    if not core:
        return False
    mol = Chem.MolFromSmiles(core, sanitize=False)
    if mol is None:
        return False
    return any(is_metal(a) for a in mol.GetAtoms())


def _canonicalize_candidate(
    raw_s: str,
    enable_option_a: bool = True,
    pre_expanded: Optional[str] = None,
    deadline: Optional[float] = None,
) -> Optional[Tuple[str, str, bool, bool]]:
    """Expand & canonicalize one raw E-SMILES beam -> `(rep_cxsmiles, group_key, is_metal, is_markush)`."""
    exp = pre_expanded if pre_expanded is not None else expand_odan_beta_esmiles(raw_s)
    if not exp:
        return None
    is_mk = ("*" in exp.split(" |")[0]) or (" |" in exp)
    if is_mk and not is_chemically_valid_cxsmiles(exp):
        return None
    is_met = _has_metal_in_cxsmiles(exp)
    has_ring_m = (" |" in exp) and (",m:" in exp or " |m:" in exp)

    if is_met and not has_ring_m:
        rep, err = canon_v3(exp, enable_option_a=enable_option_a, keep_stereo=True, deadline=deadline)
        if not rep or err:
            if is_mk:
                rep = exp
            else:
                return None
        gk, err_g = canon_v3(rep, enable_option_a=enable_option_a, keep_stereo=False, deadline=deadline)
        if not gk or err_g:
            gk = canonical_markush_signature(rep, keep_stereo=False) if is_mk else None
        if not gk:
            return None
        return rep, gk, True, is_mk

    if is_mk:
        gk = canonical_markush_signature(exp, keep_stereo=True)
        if not gk:
            return None
        return exp, gk, is_met, True

    mp = Chem.MolFromSmiles(exp)
    if mp is None:
        return None
    rep = Chem.MolToSmiles(mp, isomericSmiles=True)
    return rep, rep, False, False


def rerank_beams(
    beams: Sequence[Tuple[str, float, float, List[int]]],
    tok: OdanBetaTokenizer,
    c16: Optional[Sequence[float]] = None,
    p98: Optional[Sequence[float]] = None,
    q3: Optional[Sequence[float]] = None,
    ring_xy_dists: Optional[Sequence[float]] = None,
    prior: Optional[AdaptedOSPrior] = None,
    cfg: Optional[Dict[str, float]] = None,
    length_penalty: float = 0.65,
    enable_option_a: bool = True,
    pre_expanded: Optional[str] = None,
    compute_veto: bool = True,
    per_item_timeout_s: Optional[float] = 5.0,
) -> RerankedPrediction:
    """Select the best candidate from decoded beams using the full Gamma v1.1 reranker.

    Each element of `beams` is `(raw_esmiles, min_conf, norm_lp, token_ids)`.
    If no valid SMILES exists in any beam, returns an empty `cxsmiles=""` with `veto=True`.
    """
    if not beams:
        return RerankedPrediction("", "", [], 0.0, True, False, False)

    deadline = (
        time.monotonic() + float(per_item_timeout_s)
        if per_item_timeout_s is not None and float(per_item_timeout_s) > 0.0
        else None
    )

    c = {**DEFAULT_RERANKER_CFG, **(cfg or {})}
    w_head = float(c["w_head"])
    w_carbon = float(c["w_carbon"])
    w_q = float(c["w_ion_charge"])
    q_thr = float(c["q_conf_thresh"])
    w_same = float(c["w_same"])
    w_diff = float(c["w_diff"])
    beta_vec = float(c["beta_vec"])
    l_xy = float(c["lambda_xy"])
    w_hard = float(c["w_hard"])

    os_prior = prior if prior is not None else _default_prior()
    rxy_l = ring_xy_dists or []

    # Fast path for single greedy beam (avoids redundant Marginal MAP overhead while preserving canon_v3 & veto)
    if len(beams) == 1:
        raw_s, conf_v, _, tids = beams[0]
        parsed = _canonicalize_candidate(
            raw_s, enable_option_a=enable_option_a, pre_expanded=pre_expanded, deadline=deadline
        )
        if parsed is None:
            return RerankedPrediction("", raw_s, list(tids), float(conf_v), True, False, False)
        rep, _, is_met, is_mk = parsed
        if compute_veto:
            _, vt_h = pure_chem_head_score(
                rep, c16, p98, w_carbon=w_carbon, head_ion_charge_probs=q3, w_ion_charge=w_q, q_conf_thresh=q_thr
            )
            pl = evaluate_plausibility(rep, prior=os_prior) if is_met else None
            veto = bool(vt_h or (pl and pl.tier1_bad) or float(conf_v) < 0.12)
        else:
            veto = bool(float(conf_v) < 0.12)
        return RerankedPrediction(rep, raw_s, list(tids), float(conf_v), veto, is_met, is_mk)

    groups: Dict[str, dict] = {}
    for ri, (raw_s, conf_v, norm_lp, tids) in enumerate(beams):
        if deadline is not None and groups and time.monotonic() >= deadline:
            break
        parsed = _canonicalize_candidate(raw_s, enable_option_a=enable_option_a, deadline=deadline)
        if parsed is None:
            continue
        rep, gk, is_met, is_mk = parsed
        tok_len = max(3, len(tids) if tids else len(tok.encode(raw_s)))
        denom = float(tok_len ** length_penalty)
        raw_lp = float(norm_lp) * denom
        rxy = float(rxy_l[ri]) if ri < len(rxy_l) else 0.0

        if gk not in groups:
            pen, vt_h = pure_chem_head_score(
                rep, c16, p98, w_carbon=w_carbon, head_ion_charge_probs=q3, w_ion_charge=w_q, q_conf_thresh=q_thr
            )
            groups[gk] = {
                "smiles": rep,
                "raw_esmiles": raw_s,
                "token_ids": list(tids),
                "best_beam_lp": float(norm_lp),
                "lps": [(raw_lp, denom)],
                "conf": float(conf_v),
                "head_pen": pen,
                "head_veto": vt_h,
                "rxy": rxy,
                "is_metal": is_met,
                "is_markush": is_mk,
                "pl": evaluate_plausibility(rep, prior=os_prior) if is_met else None,
            }
        else:
            g = groups[gk]
            g["lps"].append((raw_lp, denom))
            g["conf"] = max(g["conf"], float(conf_v))
            if float(norm_lp) > g["best_beam_lp"]:
                g["best_beam_lp"] = float(norm_lp)
                g["raw_esmiles"] = raw_s
                g["token_ids"] = list(tids)
            if rxy > 0.0 and (g["rxy"] == 0.0 or rxy < g["rxy"]):
                g["rxy"] = rxy

    if not groups:
        raw0, conf0, _, tids0 = beams[0]
        return RerankedPrediction("", raw0, list(tids0), float(conf0), True, False, False)

    hf_cnt = Counter(g["pl"].heavy_formula for g in groups.values() if g["pl"] and g["pl"].valid)
    best_s = -1e18
    best_g = None
    for g in groups.values():
        prs = g["lps"]
        mx = max(x[0] for x in prs)
        ww = [math.exp(x[0] - mx) for x in prs]
        z = sum(ww)
        ed = sum(w * x[1] for w, x in zip(ww, prs)) / z
        eff_lp = (mx + math.log(z)) / ed

        pl = g["pl"]
        t1 = (w_hard * pl.tier1_severity) if (pl and pl.tier1_bad) else 0.0
        same_hf = bool(pl and pl.valid and hf_cnt[pl.heavy_formula] >= 2)
        t2 = ((w_same if same_hf else w_diff) * pl.tier2_score(beta_vec=beta_vec)) if (pl and pl.valid and pl.has_metal) else 0.0
        sc = eff_lp - w_head * g["head_pen"] - t1 + t2 - l_xy * g["rxy"]
        if sc > best_s:
            best_s = sc
            best_g = g

    assert best_g is not None
    veto = bool(best_g["head_veto"] or (best_g["pl"] and best_g["pl"].tier1_bad) or best_g["conf"] < 0.12)
    return RerankedPrediction(
        cxsmiles=best_g["smiles"],
        raw_esmiles=best_g["raw_esmiles"],
        token_ids=best_g["token_ids"],
        confidence=float(best_g["conf"]),
        veto=veto,
        is_metal=bool(best_g["is_metal"]),
        is_markush=bool(best_g["is_markush"]),
    )
