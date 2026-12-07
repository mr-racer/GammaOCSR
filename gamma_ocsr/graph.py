"""2D Graph Extraction (CoordConfHead) & SMILES/Molblock Conversion for GammaOCSR.

Bridges Gamma's E-SMILES 2.0 + `CoordConfHead` outputs to the standard OCSR graph contract:
  - `atoms`: `[{'atom_symbol', 'x', 'y', 'px', 'py', 'confidence'}, ...]` in crop coordinates.
  - `bonds`: `[{'endpoint_atoms': (i, j), 'bond_type', 'confidence'}, ...]`.
  - `smiles`: clean RDKit SMILES (never containing ` |...|` CXSMILES suffix); for ring-Markush (`<r>` / `m:`),
    attaches `*` covalently to a ring atom so downstream dot-splitting (`clean_smiles`) preserves `*` and
    prevents unfinished ring-Markush templates from masquerading as concrete reagents.
  - `molfile`: RDKit V2000/V3000 molblock carrying `A` atom aliases for vertex Markush labels (`R1`, `R'`, `Ar`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

from .beta_esmiles import EXT_TAG_RE, OdanBetaTokenizer, _parse_cxsmiles_parts, normalize_markush_label
from .spatial_esmiles import PREFIX_CANON, PREFIX_SPATIAL, smiles_atom_spans, strip_ord_prefix

RDLogger.DisableLog("rdApp.*")

_RDKIT_BOND_TYPE_MAP = {
    Chem.BondType.SINGLE: "single",
    Chem.BondType.DOUBLE: "double",
    Chem.BondType.TRIPLE: "triple",
    Chem.BondType.AROMATIC: "aromatic",
    Chem.BondType.DATIVE: "single",
    Chem.BondType.DATIVEL: "single",
    Chem.BondType.DATIVER: "single",
}


def _atom_symbol_for_graph(atom: Chem.Atom, star_label: Optional[str]) -> str:
    if atom.GetAtomicNum() == 0:
        if star_label and star_label not in ("<dum>", "*"):
            return f"[{star_label}]"
        return "*"
    sym = atom.GetSymbol()
    q = atom.GetFormalCharge()
    if q == 0:
        return sym
    sign = "+" if q > 0 else "-"
    mag = str(abs(q)) if abs(q) > 1 else ""
    return f"[{sym}{sign}{mag}]"


def _parse_star_labels(ext: str) -> Dict[int, str]:
    """Extract `{star_ord: normalized_label}` from `<sep>` extension tags (`<a>`, `<c>`, `<d>`)."""
    if not ext:
        return {}
    labels: Dict[int, str] = {}
    for m in EXT_TAG_RE.finditer(ext):
        tag = m.group("tag")
        if tag not in ("a", "c", "d"):
            continue
        idx_s = m.group("idx").strip()
        if not idx_s.isdigit():
            continue
        lab = normalize_markush_label(m.group("lab"))
        if lab:
            labels[int(idx_s)] = lab
    return labels


def extract_graph_from_esmiles(
    raw_esmiles: str,
    token_ids: Sequence[int],
    xy_trace: Sequence[Tuple[float, float]],
    conf_trace: Sequence[float],
    width: int,
    height: int,
    rx: float,
    ry: float,
    tok: OdanBetaTokenizer,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Reconstruct `(atoms, bonds)` from `base_smi` + `CoordConfHead` predictions in crop pixel space.

    During training, ground-truth `(x/W, y/H)` coordinates were multiplied by `(rx, ry)` to match the
    padded `valid_grid_hw` canvas, so we invert by `(1/rx, 1/ry)` before scaling by `(width, height)`.
    """
    if not raw_esmiles or not token_ids or not xy_trace or width <= 0 or height <= 0:
        return [], []
    _, body = strip_ord_prefix(raw_esmiles)
    base_smi, _, ext = body.partition("<sep>")
    base_smi = base_smi.strip()
    if not base_smi:
        return [], []

    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = False
    mol = Chem.MolFromSmiles(base_smi, params)
    if mol is None or mol.GetNumAtoms() == 0:
        return [], []

    spans = smiles_atom_spans(base_smi)
    n_atoms = mol.GetNumAtoms()
    if len(spans) != n_atoms:
        return [], []

    star_labels = _parse_star_labels(ext)

    # Align token stream (before <sep>) with character spans in `base_smi`.
    # `encode_with_coords` supervises the CLOSING token of each atom span (`end_char_to_tok_idx[a_end]`),
    # so we overwrite `atom_xy[span_i]` as we step through tokens covering `spans[span_i]`.
    id2t = tok.id2tok
    sep_id = tok.sep_token_id
    atom_xy: List[Optional[Tuple[float, float]]] = [None] * n_atoms
    atom_conf: List[float] = [1.0] * n_atoms

    char_pos = 0
    span_i = 0
    for pos_i, tid in enumerate(token_ids):
        if tid in (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id):
            continue
        t_str = id2t.get(int(tid), "")
        if t_str in (PREFIX_SPATIAL, PREFIX_CANON):
            continue
        if tid == sep_id or t_str == "<sep>":
            break
        t_len = len(t_str)
        if t_len == 0:
            continue
        while span_i < n_atoms and spans[span_i][1] <= char_pos:
            span_i += 1
        if span_i < n_atoms and spans[span_i][0] < char_pos + t_len and char_pos < spans[span_i][1]:
            if pos_i < len(xy_trace):
                atom_xy[span_i] = xy_trace[pos_i]
            if pos_i < len(conf_trace):
                atom_conf[span_i] = float(conf_trace[pos_i])
        char_pos += t_len

    inv_rx = 1.0 / max(rx, 1e-6)
    inv_ry = 1.0 / max(ry, 1e-6)

    atoms: List[Dict[str, Any]] = []
    star_ord = 0
    for idx in range(n_atoms):
        at = mol.GetAtomWithIdx(idx)
        s_lab: Optional[str] = None
        if at.GetAtomicNum() == 0:
            s_lab = star_labels.get(star_ord)
            star_ord += 1
        pt = atom_xy[idx]
        if pt is None or not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
            return [], []
        xn = min(1.0, max(0.0, float(pt[0]) * inv_rx))
        yn = min(1.0, max(0.0, float(pt[1]) * inv_ry))
        atoms.append({
            "atom_symbol": _atom_symbol_for_graph(at, s_lab),
            "x": round(xn, 5),
            "y": round(yn, 5),
            "px": round(xn * float(width), 2),
            "py": round(yn * float(height), 2),
            "confidence": round(float(atom_conf[idx]), 4),
        })

    bonds: List[Dict[str, Any]] = []
    for b in mol.GetBonds():
        u = int(b.GetBeginAtomIdx())
        v = int(b.GetEndAtomIdx())
        if u == v:
            continue
        btype = _RDKIT_BOND_TYPE_MAP.get(b.GetBondType(), "single")
        bconf = min(atom_conf[u], atom_conf[v])
        bonds.append({
            "endpoint_atoms": (u, v),
            "bond_type": btype,
            "confidence": round(float(bconf), 4),
        })

    return atoms, bonds


def _mol_to_molfile(mol: Chem.Mol, atom_labels: Optional[Sequence[str]] = None) -> str:
    """Build an RDKit molblock, preserving vertex Markush labels as standard V2000 `A` alias lines."""
    work = Chem.Mol(mol)
    has_alias = False
    if atom_labels:
        for i, lab in enumerate(atom_labels):
            if i < work.GetNumAtoms() and lab and work.GetAtomWithIdx(i).GetAtomicNum() == 0:
                work.GetAtomWithIdx(i).SetProp("molFileAlias", lab)
                has_alias = True
    try:
        block = Chem.MolToMolBlock(work)
    except Exception:
        return ""
    if has_alias and "\nA " not in block:
        # Fallback if RDKit emitted V3000 (e.g. dative bonds) where `A` lines aren't written
        return block
    return block


def cxsmiles_to_smiles_and_molfile(cx_smiles: str) -> Tuple[str, str, bool]:
    """Convert Gamma's canonical CXSMILES -> `(clean_rdkit_smiles, molfile, is_ring_markush)`.

    - Standard concrete molecules: returns `(smiles, molfile, False)`.
    - Vertex Markush (`|$R1$|`, no `m:`): strips ` |...|`, preserves `*` in SMILES, writes `molFileAlias`
      in `molfile` so downstream tools (`rxnscribe_rows.molfile_cxsmiles`) recover exact labels.
    - Ring-Markush (`<r>` / `m:star:a1.a2...`): removes disconnected virtual `m:` `*` fragments and attaches
      `*` covalently via a single bond to a ring atom with available H (no dot `.` separator), so downstream
      `clean_smiles` never strips `*` and the molecule stays flagged as a non-concrete Markush template.
    """
    if not cx_smiles:
        return "", "", False

    core, atom_labels, m_map = _parse_cxsmiles_parts(cx_smiles)
    if not core:
        return "", "", False

    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(core, params)
    if mol is None:
        params.sanitize = False
        mol = Chem.MolFromSmiles(core, params)
        if mol is None:
            return core, "", bool(m_map)

    if m_map:
        m_stars = {
            st_i
            for st_i in m_map
            if 0 <= st_i < mol.GetNumAtoms()
            and mol.GetAtomWithIdx(st_i).GetAtomicNum() == 0
            and mol.GetAtomWithIdx(st_i).GetDegree() == 0
        }
        if m_stars:
            rw = Chem.RWMol(mol)
            for i in range(rw.GetNumAtoms()):
                rw.GetAtomWithIdx(i).SetIntProp("_orig_i", i)
                if i < len(atom_labels) and atom_labels[i] and rw.GetAtomWithIdx(i).GetAtomicNum() == 0:
                    rw.GetAtomWithIdx(i).SetProp("_lab", atom_labels[i])

            # Attach each floating ring substituent `*` covalently to an available ring atom
            used_targets: Dict[int, int] = {}
            for st_i in sorted(m_stars):
                ring_atoms = m_map[st_i]
                target_orig: Optional[int] = None
                for ri in ring_atoms:
                    if 0 <= ri < mol.GetNumAtoms():
                        avail = mol.GetAtomWithIdx(ri).GetTotalNumHs() - used_targets.get(ri, 0)
                        if avail > 0:
                            target_orig = ri
                            break
                if target_orig is None and ring_atoms:
                    target_orig = ring_atoms[0]
                if target_orig is None:
                    continue
                used_targets[target_orig] = used_targets.get(target_orig, 0) + 1
                # Map original index to current RWMol index
                cur_t = next(
                    (a.GetIdx() for a in rw.GetAtoms() if a.HasProp("_orig_i") and a.GetIntProp("_orig_i") == target_orig),
                    None,
                )
                if cur_t is None:
                    continue
                new_star = Chem.Atom(0)
                if st_i < len(atom_labels) and atom_labels[st_i]:
                    new_star.SetProp("_lab", atom_labels[st_i])
                si = rw.AddAtom(new_star)
                rw.AddBond(cur_t, si, Chem.BondType.SINGLE)

            # Remove disconnected virtual m_stars
            for st_i in sorted(m_stars, reverse=True):
                cur_s = next(
                    (a.GetIdx() for a in rw.GetAtoms() if a.HasProp("_orig_i") and a.GetIntProp("_orig_i") == st_i),
                    None,
                )
                if cur_s is not None:
                    rw.RemoveAtom(cur_s)

            try:
                Chem.SanitizeMol(rw)
                rw_mol = Chem.RemoveHs(rw)
            except Exception:
                rw_mol = rw.GetMol()

            out_labels = [
                a.GetProp("_lab") if a.HasProp("_lab") else ""
                for a in rw_mol.GetAtoms()
            ]
            try:
                smi_out = Chem.MolToSmiles(rw_mol, isomericSmiles=True)
            except Exception:
                smi_out = f"*{core}" if "*" not in core else core
            return smi_out, _mol_to_molfile(rw_mol, out_labels), True

    # Normal concrete molecule or vertex Markush (no m: virtual stars)
    try:
        smi_out = Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        smi_out = core
    return smi_out, _mol_to_molfile(mol, atom_labels), False
