"""Spatial Top-Left SMILES Rooting & True-Drawing <a> Superatom Encoder/Decoder for ODAN-OCSR.

Key capabilities:
1. `expand_odan_esmiles(esmi)`:
   Deterministically expands `<ord:...>` prefix + `SMILES<sep><a>idx:Label</a>...` into full RDKit SMILES,
   supporting n_attach=1 and n_attach=2 abbreviations, homologous chains (C12H25, C6F13, (CH2)9Br), and Markush R-groups.
2. `build_grounded_target(canon_smiles, molscribe_graph, width, height)`:
   Given a validated article crop's canonical SMILES and MolScribe drawn graph `{"atoms": [[sym, x, y], ...], "bonds": ...}`:
   - Keeps multi-atom drawn superatoms (`[C8H17]`, `[(CH2)9Br]`, `[OTBS]`, `[CO2Et]`, `[Boc]`, `[Ph]`, etc.) collapsed as `*` + `<a>idx:Label</a>`
     WHENEVER deterministic expansion is verified 100% lossless against `canon_smiles` (including full stereochemistry!).
   - Roots the SMILES at the top-left-most drawn atom `(band_y, x)` and orders branches spatially (`Spatial DFS`),
     returning `(target_esmiles, atom_token_coords_norm)`.
"""
from __future__ import annotations

from functools import lru_cache
import re
from typing import Dict, List, Optional, Tuple

from rdkit import Chem, RDLogger

from .abbreviations import DATIVE_STAR_1, EXPLICIT_STAR_0, clean_label, resolve_abbreviation_to_star

RDLogger.DisableLog("rdApp.*")

PREFIX_SPATIAL = "<ord:spatial>"
PREFIX_CANON = "<ord:canon>"

A_TAG_RE = re.compile(r"<a>(\d+):([^<]+)</a>")
ATOM_SPAN_RE = re.compile(r"\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops]|\*")


def strip_ord_prefix(text: str) -> Tuple[str, str]:
    s = str(text or "").strip()
    for p in (PREFIX_SPATIAL, PREFIX_CANON):
        if s.startswith(p):
            return p, s[len(p):].strip()
    return "", s


def smiles_atom_spans(smi: str) -> List[Tuple[int, int]]:
    """Exact character spans of atoms in SMILES (0-based atom index in MolFromSmiles(smi, sanitize=False))."""
    spans: List[Tuple[int, int]] = []
    i = 0
    n = len(smi)
    while i < n:
        ch = smi[i]
        if ch == "%":
            i += 3
            continue
        m = ATOM_SPAN_RE.match(smi, i)
        if m:
            spans.append(m.span())
            i = m.end()
        else:
            i += 1
    return spans


def expand_odan_esmiles(esmi: str) -> Optional[str]:
    """Deterministically expand E-SMILES (`[<ord:*>]SMILES<sep><a>idx:Label</a>...`) into RDKit isomeric SMILES."""
    _, body = strip_ord_prefix(esmi)
    if not body:
        return None
    base_smi, sep, ext = body.partition("<sep>")
    base_smi = base_smi.strip()
    if not base_smi:
        return None
    if not sep or not ext.strip():
        mol = Chem.MolFromSmiles(base_smi)
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else base_smi

    tags = [(int(m.group(1)), m.group(2).strip()) for m in A_TAG_RE.finditer(ext)]
    if not tags:
        mol = Chem.MolFromSmiles(base_smi)
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else base_smi

    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(base_smi, params)
    if mol is None:
        return None

    # Process dummy '*' atoms annotated with Star-Order `<a>star_ord:Label</a>`
    # `star_ord = 0, 1, 2, ...` indexes the j-th '*' placeholder atom in left-to-right SMILES appearance order!
    rw = Chem.RWMol(mol)
    star_orig_indices = [i for i in range(rw.GetNumAtoms()) if rw.GetAtomWithIdx(i).GetAtomicNum() == 0]
    for s_ord, atom_i in enumerate(star_orig_indices):
        rw.GetAtomWithIdx(atom_i).SetIntProp("_star_ord", s_ord)

    # Fallback resilience: if model emitted as many tags as '*' atoms, map by tag order if any explicit index is out of range
    if len(tags) == len(star_orig_indices) and any(k >= len(star_orig_indices) for k, _ in tags):
        tags = [(pos, raw_lab) for pos, (_, raw_lab) in enumerate(tags)]

    unresolved_labels: Dict[int, str] = {}
    for star_ord, raw_lab in tags:
        cur_idx = next(
            (a.GetIdx() for a in rw.GetAtoms() if a.HasProp("_star_ord") and a.GetIntProp("_star_ord") == star_ord),
            None,
        )
        if cur_idx is None:
            continue
        at = rw.GetAtomWithIdx(cur_idx)
        if at.GetAtomicNum() != 0:
            continue
        nbrs = [(b.GetOtherAtomIdx(cur_idx), b.GetBondType()) for b in at.GetBonds()]
        n_att = len(nbrs)
        is_dat = (n_att == 1 and nbrs[0][1] == Chem.BondType.DATIVE)
        if n_att == 1 and nbrs[0][1] not in (Chem.BondType.SINGLE, Chem.BondType.DATIVE):
            unresolved_labels[star_ord] = raw_lab
            continue
        if n_att == 2 and any(bt != Chem.BondType.SINGLE for _, bt in nbrs):
            unresolved_labels[star_ord] = raw_lab
            continue
        star_frag = resolve_abbreviation_to_star(raw_lab, n_attach=n_att, is_dative=is_dat)
        if star_frag is None:
            unresolved_labels[star_ord] = raw_lab
            continue

        fmol = Chem.MolFromSmiles(star_frag)
        if fmol is None:
            unresolved_labels[star_ord] = raw_lab
            continue
        f_stars = [a.GetIdx() for a in fmol.GetAtoms() if a.GetAtomicNum() == 0]
        if len(f_stars) != n_att:
            unresolved_labels[star_ord] = raw_lab
            continue

        # Attach fragment in place of cur_idx.
        if n_att == 0:
            # Disconnected counterion / solvate (`*.[Ru+2]...<sep><a>0:PF6-</a>`)
            f_map0: Dict[int, int] = {}
            for fa in fmol.GetAtoms():
                na = Chem.Atom(fa.GetAtomicNum())
                na.SetFormalCharge(fa.GetFormalCharge())
                na.SetIsAromatic(fa.GetIsAromatic())
                na.SetChiralTag(fa.GetChiralTag())
                na.SetNumExplicitHs(fa.GetNumExplicitHs())
                na.SetNoImplicit(fa.GetNoImplicit())
                na.SetIsotope(fa.GetIsotope())
                f_map0[fa.GetIdx()] = rw.AddAtom(na)
            for fb in fmol.GetBonds():
                u_f, v_f = fb.GetBeginAtomIdx(), fb.GetEndAtomIdx()
                rw.AddBond(f_map0[u_f], f_map0[v_f], fb.GetBondType())
                rw.GetBondBetweenAtoms(f_map0[u_f], f_map0[v_f]).SetIsAromatic(fb.GetIsAromatic())
            rw.RemoveAtom(cur_idx)
        elif n_att == 1:
            # CRITICAL STEREO & DATIVE INVARIANT: Mutate `cur_idx` IN PLACE into `fn0` so the bond slot index
            # and dative arrow (`donor -> M`) on `nbrs[0][0]` NEVER change!
            if is_dat:
                nb_i = nbrs[0][0]
                b_dat = rw.GetBondBetweenAtoms(cur_idx, nb_i)
                if b_dat is not None and b_dat.GetBeginAtomIdx() == nb_i:
                    rw.RemoveBond(cur_idx, nb_i)
                    rw.AddBond(cur_idx, nb_i, Chem.BondType.DATIVE)
            fs0 = f_stars[0]
            fn0 = fmol.GetAtomWithIdx(fs0).GetNeighbors()[0].GetIdx()
            fn_atom = fmol.GetAtomWithIdx(fn0)
            at.SetAtomicNum(fn_atom.GetAtomicNum())
            at.SetFormalCharge(fn_atom.GetFormalCharge())
            at.SetIsAromatic(fn_atom.GetIsAromatic())
            at.SetChiralTag(fn_atom.GetChiralTag())
            at.SetNumExplicitHs(fn_atom.GetNumExplicitHs())
            at.SetNoImplicit(fn_atom.GetNoImplicit())
            at.SetIsotope(fn_atom.GetIsotope())
            at.ClearProp("_star_ord")

            f_map: Dict[int, int] = {fn0: cur_idx}
            for fa in fmol.GetAtoms():
                fi = fa.GetIdx()
                if fi in (fs0, fn0):
                    continue
                na = Chem.Atom(fa.GetAtomicNum())
                na.SetFormalCharge(fa.GetFormalCharge())
                na.SetIsAromatic(fa.GetIsAromatic())
                na.SetChiralTag(fa.GetChiralTag())
                na.SetNumExplicitHs(fa.GetNumExplicitHs())
                na.SetNoImplicit(fa.GetNoImplicit())
                na.SetIsotope(fa.GetIsotope())
                f_map[fi] = rw.AddAtom(na)
            for fb in fmol.GetBonds():
                u_f, v_f = fb.GetBeginAtomIdx(), fb.GetEndAtomIdx()
                if u_f in f_map and v_f in f_map:
                    rw.AddBond(f_map[u_f], f_map[v_f], fb.GetBondType())
                    rw.GetBondBetweenAtoms(f_map[u_f], f_map[v_f]).SetIsAromatic(fb.GetIsAromatic())
        elif n_att == 2:
            fs0, fs1 = f_stars[0], f_stars[1]
            fn0 = fmol.GetAtomWithIdx(fs0).GetNeighbors()[0].GetIdx()
            fn1 = fmol.GetAtomWithIdx(fs1).GetNeighbors()[0].GetIdx()
            offset = rw.GetNumAtoms()
            comb = Chem.RWMol(Chem.CombineMols(rw, fmol))
            if fn0 == fn1:
                comb.AddBond(nbrs[0][0], offset + fn0, Chem.BondType.SINGLE)
                comb.AddBond(nbrs[1][0], offset + fn0, Chem.BondType.SINGLE)
            else:
                comb.AddBond(nbrs[0][0], offset + fn0, Chem.BondType.SINGLE)
                comb.AddBond(nbrs[1][0], offset + fn1, Chem.BondType.SINGLE)
            for rm_i in sorted([cur_idx, offset + fs0, offset + fs1], reverse=True):
                comb.RemoveAtom(rm_i)
            rw = comb
        else:
            unresolved_labels[star_ord] = raw_lab
            continue

    # Re-apply any Markush / unresolved labels onto remaining '*' atoms as CXSMILES atomLabel
    for a in rw.GetAtoms():
        if a.HasProp("_star_ord"):
            so = a.GetIntProp("_star_ord")
            if so in unresolved_labels:
                a.SetProp("atomLabel", unresolved_labels[so])
            a.ClearProp("_star_ord")

    try:
        Chem.SanitizeMol(rw)
        rw_no_h = Chem.RemoveHs(rw)
        if any(a.HasProp("atomLabel") for a in rw_no_h.GetAtoms()):
            return Chem.MolToCXSmiles(rw_no_h, isomericSmiles=True)
        return Chem.MolToSmiles(rw_no_h, isomericSmiles=True)
    except Exception:
        return None


def spatial_root_and_serialize(
    mol: Chem.Mol,
    coords_norm: List[Tuple[float, float]],
    star_labels: Optional[Dict[int, str]] = None,
) -> Tuple[str, List[Tuple[float, float]]]:
    """Renumber `mol` by top-left spatial reading order `(band_y, x)` and emit spatial E-SMILES + per-emitted-atom coords."""
    n = mol.GetNumAtoms()
    assert len(coords_norm) == n
    star_labels = star_labels or {}

    work = Chem.RWMol(mol)
    for i in range(n):
        work.GetAtomWithIdx(i).SetIntProp("_src_i", i)

    # Quantize y into 16 horizontal bands (~32px at 512px) so slight 2-3px vertical tilt on a horizontal chain doesn't flip left-to-right order!
    order = sorted(range(n), key=lambda i: (int(min(0.999, max(0.0, coords_norm[i][1])) * 16), coords_norm[i][0], i))
    renum = Chem.RenumberAtoms(work, order)

    # Handle multi-component molecules (salts/counterions): root each fragment or whole mol at atom 0 (which is global top-left!)
    smi = Chem.MolToSmiles(renum, canonical=False, rootedAtAtom=0, isomericSmiles=True)
    out_order = list(renum.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])

    ordered_coords: List[Tuple[float, float]] = []
    a_tags: List[str] = []
    star_ord = 0
    for renum_idx in out_order:
        rem_at = renum.GetAtomWithIdx(renum_idx)
        src_i = rem_at.GetIntProp("_src_i")
        ordered_coords.append(coords_norm[src_i])
        if rem_at.GetAtomicNum() == 0:
            if src_i in star_labels:
                a_tags.append(f"<a>{star_ord}:{star_labels[src_i]}</a>")
            star_ord += 1

    esmi = f"{PREFIX_SPATIAL}{smi}<sep>{''.join(a_tags)}"
    return esmi, ordered_coords


def _is_element_symbol(s: str) -> bool:
    if not s or not s[0].isupper():
        return False
    try:
        return Chem.GetPeriodicTable().GetAtomicNumber(s) > 0
    except Exception:
        return False


def build_grounded_target_from_molscribe(
    canon_smiles: str,
    graph: Optional[dict],
    width: int,
    height: int,
) -> Tuple[str, Optional[List[Tuple[float, float]]], str]:
    """Convert `(canon_smiles, molscribe_graph, width, height)` into `(target_esmiles, coords_norm, mode)`.

    Modes returned:
      - `'spatial_superatom'`: true drawn multi-atom superatoms kept in `<a>` + exact spatial `(x, y)` + 100% stereo roundtrip verified!
      - `'spatial_skeletal'` : all heavy atoms drawn skeletally + exact spatial `(x, y)` + 100% stereo roundtrip verified!
      - `'canon_fallback'`   : graph missing or unaligned -> `<ord:canon>{canon_smiles}<sep>` with `coords=None` (100% roundtrip!).
    """
    ref_mol = Chem.MolFromSmiles(canon_smiles.split(" |")[0])
    if ref_mol is None:
        return f"{PREFIX_CANON}{canon_smiles}<sep>", None, "canon_fallback"
    ref_iso = Chem.MolToSmiles(ref_mol, isomericSmiles=True)

    if not graph or not graph.get("atoms") or width <= 0 or height <= 0:
        return f"{PREFIX_CANON}{ref_iso}<sep>", None, "canon_fallback"

    g_atoms = graph["atoms"]
    g_bonds = graph.get("bonds") or []
    g_adj: Dict[int, List[int]] = {i: [] for i in range(len(g_atoms))}
    for u, v, *_ in g_bonds:
        ui, vi = int(u), int(v)
        if 0 <= ui < len(g_atoms) and 0 <= vi < len(g_atoms) and ui != vi:
            if vi not in g_adj[ui]:
                g_adj[ui].append(vi)
                g_adj[vi].append(ui)

    # Build expanded probe molecule from graph["atoms"], tracking which probe atoms belong to which drawn superatom node
    probe = Chem.RWMol()
    node_to_probe_atoms: Dict[int, List[int]] = {}
    node_super_label: Dict[int, str] = {}
    node_attach_ports: Dict[int, List[int]] = {}  # probe atom indices that connect to external graph neighbors

    possible = True
    for g_i, (raw_sym, gx, gy) in enumerate(g_atoms):
        s_clean = clean_label(str(raw_sym))
        deg = len(g_adj[g_i])
        # Simple single-atom element or explicit H/chiral bracket like [C@H], [NH], [OH], [O-], [N+]
        m_elem = re.fullmatch(r"([A-Z][a-z]?)(?:@+|H\d*|[+-]\d*)*", s_clean)
        if _is_element_symbol(s_clean):
            el = s_clean
        elif m_elem and _is_element_symbol(m_elem.group(1)) and s_clean not in ("Ac", "Pr", "Am", "Nb", "In", "At", "Ts", "Ms", "Ns"):
            el = m_elem.group(1)
        else:
            el = ""

        if el == "H":
            # Explicit drawn hydrogen (e.g. aldehyde H or wedge H) — skip in heavy-atom skeleton probe if degree==1?
            # Wait: ref_mol has implicit Hs removed (`RemoveHs`), so explicit drawn [H] in graph["atoms"] isn't in ref_mol!
            node_to_probe_atoms[g_i] = []
            continue

        if el:
            p_idx = probe.AddAtom(Chem.Atom(Chem.GetPeriodicTable().GetAtomicNumber(el)))
            node_to_probe_atoms[g_i] = [p_idx]
            node_attach_ports[g_i] = [p_idx] * max(1, deg)
        else:
            # Multi-atom superatom! Resolve deterministically for degree `deg`
            star_sm = resolve_abbreviation_to_star(s_clean, n_attach=deg)
            if not star_sm:
                possible = False
                break
            fmol = Chem.MolFromSmiles(star_sm)
            if fmol is None:
                possible = False
                break
            f_stars = [a.GetIdx() for a in fmol.GetAtoms() if a.GetAtomicNum() == 0]
            if len(f_stars) != deg:
                possible = False
                break
            # Map non-star atoms of fmol into probe
            f_to_p: Dict[int, int] = {}
            p_list: List[int] = []
            for fa in fmol.GetAtoms():
                if fa.GetAtomicNum() == 0:
                    continue
                np_idx = probe.AddAtom(Chem.Atom(fa.GetAtomicNum()))
                f_to_p[fa.GetIdx()] = np_idx
                p_list.append(np_idx)
            for fb in fmol.GetBonds():
                u_f, v_f = fb.GetBeginAtomIdx(), fb.GetEndAtomIdx()
                if u_f in f_to_p and v_f in f_to_p:
                    probe.AddBond(f_to_p[u_f], f_to_p[v_f], Chem.BondType.SINGLE)
            ports = [f_to_p[fmol.GetAtomWithIdx(fs).GetNeighbors()[0].GetIdx()] for fs in f_stars]
            node_to_probe_atoms[g_i] = p_list
            node_attach_ports[g_i] = ports
            if len(p_list) >= 2:
                node_super_label[g_i] = s_clean

    if not possible or probe.GetNumAtoms() != ref_mol.GetNumAtoms():
        return f"{PREFIX_CANON}{ref_iso}<sep>", None, "canon_fallback"

    # Connect external drawn bonds between nodes (ignoring bonds to explicit H nodes)
    used_port_count: Dict[int, int] = {g_i: 0 for g_i in range(len(g_atoms))}
    added_pairs = set()
    for u, v, *_ in g_bonds:
        ui, vi = int(u), int(v)
        if ui == vi or (min(ui, vi), max(ui, vi)) in added_pairs:
            continue
        added_pairs.add((min(ui, vi), max(ui, vi)))
        if not node_to_probe_atoms.get(ui) or not node_to_probe_atoms.get(vi):
            continue
        pu_list = node_attach_ports[ui]
        pv_list = node_attach_ports[vi]
        pu = pu_list[min(used_port_count[ui], len(pu_list) - 1)]
        pv = pv_list[min(used_port_count[vi], len(pv_list) - 1)]
        used_port_count[ui] += 1
        used_port_count[vi] += 1
        if probe.GetBondBetweenAtoms(pu, pv) is None and pu != pv:
            probe.AddBond(pu, pv, Chem.BondType.SINGLE)

    # Compare single-bond skeleton of `probe` with single-bond skeleton of `ref_mol`
    skel = Chem.RWMol(ref_mol)
    for b in skel.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in skel.GetAtoms():
        a.SetIsAromatic(False)
        a.SetIsotope(0)
        a.SetFormalCharge(0)

    if probe.GetNumBonds() != skel.GetNumBonds():
        return f"{PREFIX_CANON}{ref_iso}<sep>", None, "canon_fallback"

    probe.UpdatePropertyCache(strict=False)
    skel.UpdatePropertyCache(strict=False)
    match = probe.GetSubstructMatch(skel, useChirality=False)  # match[ref_idx] = probe_idx
    if len(match) != ref_mol.GetNumAtoms():
        return f"{PREFIX_CANON}{ref_iso}<sep>", None, "canon_fallback"

    probe_to_ref = {p_i: r_i for r_i, p_i in enumerate(match)}

    # Assign normalized (x, y) to every atom in ref_mol from its parent drawn node
    ref_coords: List[Tuple[float, float]] = [(0.5, 0.5)] * ref_mol.GetNumAtoms()
    for g_i, p_list in node_to_probe_atoms.items():
        nx = round(min(1.0, max(0.0, float(g_atoms[g_i][1]) / width)), 4)
        ny = round(min(1.0, max(0.0, float(g_atoms[g_i][2]) / height)), 4)
        for p_i in p_list:
            ref_coords[probe_to_ref[p_i]] = (nx, ny)

    # If there are multi-atom superatoms, try collapsing them into '*' + <a> and verify 100% exact stereo roundtrip!
    if node_super_label:
        collapsed_mol = Chem.RWMol(ref_mol)
        for i in range(collapsed_mol.GetNumAtoms()):
            collapsed_mol.GetAtomWithIdx(i).SetIntProp("_ref_i", i)

        star_labels: Dict[int, str] = {}
        star_coords: Dict[int, Tuple[float, float]] = {}
        next_virtual_id = 100000

        for g_i, lab in sorted(node_super_label.items()):
            ref_group_set = {probe_to_ref[p_i] for p_i in node_to_probe_atoms[g_i]}
            # Skip collapsing if any atom in the group has specified chirality or E/Z stereo bond to outside
            if any(ref_mol.GetAtomWithIdx(ri).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for ri in ref_group_set):
                continue
            cur_group = [a.GetIdx() for a in collapsed_mol.GetAtoms() if a.HasProp("_ref_i") and a.GetIntProp("_ref_i") in ref_group_set]
            if len(cur_group) != len(ref_group_set):
                continue
            cur_set = set(cur_group)
            ext_bonds = []
            valid_collapse = True
            for ci in cur_group:
                for b in collapsed_mol.GetAtomWithIdx(ci).GetBonds():
                    other = b.GetOtherAtomIdx(ci)
                    if other not in cur_set:
                        if b.GetBondType() != Chem.BondType.SINGLE or b.GetStereo() != Chem.BondStereo.STEREONONE:
                            valid_collapse = False
                        ext_bonds.append(other)
            if not valid_collapse or len(ext_bonds) not in (1, 2) or len(set(ext_bonds)) != len(ext_bonds):
                continue
            # Also skip if neighbor is a chiral atom (replacing group with '*' could alter CIP priority before expansion if RDKit drops '@'! Wait: RDKit preserves '@' on neighbor when replacing substituent with '*'!)
            vid = next_virtual_id
            next_virtual_id += 1
            d_idx = collapsed_mol.AddAtom(Chem.Atom(0))
            collapsed_mol.GetAtomWithIdx(d_idx).SetIntProp("_ref_i", vid)
            for ext_nb in ext_bonds:
                collapsed_mol.AddBond(d_idx, ext_nb, Chem.BondType.SINGLE)
            for rm_ci in sorted(cur_group, reverse=True):
                collapsed_mol.RemoveAtom(rm_ci)
            nx = round(min(1.0, max(0.0, float(g_atoms[g_i][1]) / width)), 4)
            ny = round(min(1.0, max(0.0, float(g_atoms[g_i][2]) / height)), 4)
            star_labels[vid] = lab
            star_coords[vid] = (nx, ny)

        if star_labels:
            try:
                Chem.SanitizeMol(collapsed_mol)
                c_coords = []
                c_labels: Dict[int, str] = {}
                for idx_now in range(collapsed_mol.GetNumAtoms()):
                    ri = collapsed_mol.GetAtomWithIdx(idx_now).GetIntProp("_ref_i")
                    if ri in star_coords:
                        c_coords.append(star_coords[ri])
                        c_labels[idx_now] = star_labels[ri]
                    else:
                        c_coords.append(ref_coords[ri])
                esmi_cand, ord_coords = spatial_root_and_serialize(collapsed_mol, c_coords, c_labels)
                expanded = expand_odan_esmiles(esmi_cand)
                if expanded == ref_iso:
                    return esmi_cand, ord_coords, "spatial_superatom"
            except Exception:
                pass

    # Pure spatial skeletal serialization (verified 100% stereo-exact!)
    esmi_skel, ord_coords = spatial_root_and_serialize(ref_mol, ref_coords, None)
    if expand_odan_esmiles(esmi_skel) == ref_iso:
        return esmi_skel, ord_coords, "spatial_skeletal"

    return f"{PREFIX_CANON}{ref_iso}<sep>", None, "canon_fallback"


# ---------------------------------------------------------------------------
# Deterministic Organometallic `<a>` Macro-Folder (`<ord:canon>...<sep><a>k:Lab</a>`)
# ---------------------------------------------------------------------------
_NONMETAL_SYMS = {
    "H", "He", "B", "C", "N", "O", "F", "Ne",
    "Si", "P", "S", "Cl", "Ar", "As", "Se", "Br", "Kr", "Te", "I", "Xe",
}

# Surgical permutation-safe organometallic `<ord:canon>` macro tables:
# Do NOT fold short/drawn covalent rings (`Ph`, `tBu`, `CF3`, `TMS`, `Cy`, `Mes`, `Dipp`, `Bn`) in `<ord:canon>`,
# which save 0-1 tokens while breaking RDKit canonical traversal and causing `*` index swaps on asymmetric ligands!
_CANON_DATIVE_LABELS = [
    "PoTol3", "PpTol3", "POPh3", "PPh3", "PCy3", "AsPh3", "PPh2Me", "PnBu3", "PtBu3",
    "PiPr3", "POEt3", "PMe2Ph", "POMe3", "PEt3",
]

_CANON_COUNTERION_LABELS = [
    "BArF-", "BC6F5_4-", "BPh4-", "NTf2-", "OTf-", "PF6-", "SbF6-", "AsF6-", "BF4-", "ClO4-",
]


@lru_cache(maxsize=1)
def _metallo_macro_tables() -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Return `(counterion_smi2lab, dative_smi2lab, long_chain_smi2lab)` canonical lookup tables."""
    c0: Dict[str, str] = {}
    for lab in _CANON_COUNTERION_LABELS:
        sm = EXPLICIT_STAR_0.get(lab)
        m = Chem.MolFromSmiles(sm) if sm else None
        if m is not None:
            c0[Chem.MolToSmiles(m, isomericSmiles=True)] = lab

    d1: Dict[str, str] = {}
    for lab in _CANON_DATIVE_LABELS:
        sm = DATIVE_STAR_1.get(lab)
        m = Chem.MolFromSmiles(sm) if sm else None
        if m is not None:
            d1[Chem.MolToSmiles(m, isomericSmiles=True)] = lab

    s1: Dict[str, str] = {}
    # Fold long homologous linear alkyl chains C6H13 .. C24H49 and perfluoroalkyl C4F9 .. C16F33
    for n_c in range(6, 25):
        lab = f"C{n_c}H{2 * n_c + 1}"
        sm = resolve_abbreviation_to_star(lab, n_attach=1, is_dative=False)
        m = Chem.MolFromSmiles(sm) if sm else None
        if m is not None:
            s1.setdefault(Chem.MolToSmiles(m, isomericSmiles=True), lab)
    for n_f in range(4, 17):
        lab = f"C{n_f}F{2 * n_f + 1}"
        sm = resolve_abbreviation_to_star(lab, n_attach=1, is_dative=False)
        m = Chem.MolFromSmiles(sm) if sm else None
        if m is not None:
            s1.setdefault(Chem.MolToSmiles(m, isomericSmiles=True), lab)
    return c0, d1, s1


def _bfs_component_without_bond(mol: Chem.Mol, start_idx: int, blocked_u: int, blocked_v: int) -> set[int]:
    vis = {start_idx}
    q = [start_idx]
    while q:
        curr = q.pop()
        for b in mol.GetAtomWithIdx(curr).GetBonds():
            nxt = b.GetOtherAtomIdx(curr)
            if (curr == blocked_u and nxt == blocked_v) or (curr == blocked_v and nxt == blocked_u):
                continue
            if nxt not in vis:
                vis.add(nxt)
                q.append(nxt)
    return vis


def _extract_submol_with_star(mol: Chem.Mol, comp_indices: set[int], attach_idx: int, bond_type: Chem.BondType) -> Optional[str]:
    rw = Chem.RWMol()
    idx_map: Dict[int, int] = {}
    for ai in sorted(comp_indices):
        src = mol.GetAtomWithIdx(ai)
        na = Chem.Atom(src.GetAtomicNum())
        na.SetFormalCharge(src.GetFormalCharge())
        na.SetIsAromatic(src.GetIsAromatic())
        na.SetChiralTag(src.GetChiralTag())
        na.SetIsotope(src.GetIsotope())
        if ai == attach_idx and bond_type == Chem.BondType.SINGLE and src.GetSymbol() in ("O", "N", "S", "C", "Si", "B", "P"):
            # Normalize metal-bound `[O]S(=O)(=O)CF3` -> standard `*OS(=O)(=O)CF3` when probing covalent substituent table
            na.SetNoImplicit(False)
            na.SetNumExplicitHs(0)
        else:
            na.SetNoImplicit(src.GetNoImplicit())
            na.SetNumExplicitHs(src.GetNumExplicitHs())
        idx_map[ai] = rw.AddAtom(na)

    for ai in sorted(comp_indices):
        for b in mol.GetAtomWithIdx(ai).GetBonds():
            bi = b.GetOtherAtomIdx(ai)
            if bi in comp_indices and ai < bi:
                rw.AddBond(idx_map[ai], idx_map[bi], b.GetBondType())
                rw.GetBondBetweenAtoms(idx_map[ai], idx_map[bi]).SetIsAromatic(b.GetIsAromatic())

    star_i = rw.AddAtom(Chem.Atom(0))
    rw.AddBond(idx_map[attach_idx], star_i, bond_type)
    try:
        m_out = rw.GetMol()
        Chem.SanitizeMol(m_out)
        return Chem.MolToSmiles(m_out, isomericSmiles=True)
    except Exception:
        return None


def fold_metallo_a_tags(canon_smi: str) -> str:
    """Deterministically fold bulky ligands, substituents (>=4 atoms), and counterions into `<ord:canon>...<sep><a>k:Lab</a>`.

    100% verified roundtrip: guarantees `expand_odan_esmiles(result)` reproduces the exact input structure
    (fallback to `<ord:canon>{ref_iso}<sep>` if any exotic valence edge case differs).
    """
    core = (canon_smi or "").split(" |")[0].strip()
    ref_mol = Chem.MolFromSmiles(core)
    if ref_mol is None:
        return f"{PREFIX_CANON}{core}<sep>"
    ref_iso = Chem.MolToSmiles(ref_mol, isomericSmiles=True)

    c0_tbl, d1_tbl, s1_tbl = _metallo_macro_tables()

    # Step 1: Split fragments and fold matching standalone counterions (`n_attach == 0`)
    frags = Chem.GetMolFrags(ref_mol, asMols=True, sanitizeFrags=False)
    work = Chem.RWMol()
    fold_labels: Dict[int, str] = {}
    next_fid = 1

    for fr in frags:
        has_metal = any(a.GetAtomicNum() > 0 and a.GetSymbol() not in _NONMETAL_SYMS for a in fr.GetAtoms())
        if not has_metal:
            try:
                fr_smi = Chem.MolToSmiles(fr, isomericSmiles=True)
            except Exception:
                fr_smi = ""
            if fr_smi in c0_tbl:
                st = Chem.Atom(0)
                fid = next_fid
                next_fid += 1
                st.SetIntProp("_fold_id", fid)
                work.AddAtom(st)
                fold_labels[fid] = c0_tbl[fr_smi]
                continue

        # Append fragment atoms & bonds into `work`
        off = work.GetNumAtoms()
        for a in fr.GetAtoms():
            na = Chem.Atom(a.GetAtomicNum())
            na.SetFormalCharge(a.GetFormalCharge())
            na.SetIsAromatic(a.GetIsAromatic())
            na.SetChiralTag(a.GetChiralTag())
            na.SetNumExplicitHs(a.GetNumExplicitHs())
            na.SetNoImplicit(a.GetNoImplicit())
            na.SetIsotope(a.GetIsotope())
            work.AddAtom(na)
        for b in fr.GetBonds():
            u, v = off + b.GetBeginAtomIdx(), off + b.GetEndAtomIdx()
            work.AddBond(u, v, b.GetBondType())
            nb_obj = work.GetBondBetweenAtoms(u, v)
            nb_obj.SetIsAromatic(b.GetIsAromatic())
            nb_obj.SetStereo(b.GetStereo())

    # Step 2: Fold bulky monodentate dative donor ligands (`D -> M`, permutation-safe!)
    n_metals_total = sum(
        1 for a in work.GetAtoms() if a.GetAtomicNum() > 0 and a.GetSymbol() not in _NONMETAL_SYMS
    )
    locked_dat_lab: Optional[str] = None
    folded_any_dative = False
    while True:
        cur_m = work.GetMol()
        best_dat = None
        for b in cur_m.GetBonds():
            if b.GetBondType() != Chem.BondType.DATIVE:
                continue
            d_idx, m_idx = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            d_at, m_at = cur_m.GetAtomWithIdx(d_idx), cur_m.GetAtomWithIdx(m_idx)
            if d_at.GetAtomicNum() == 0 or d_at.GetSymbol() not in _NONMETAL_SYMS:
                continue
            if m_at.GetAtomicNum() == 0 or m_at.GetSymbol() in _NONMETAL_SYMS:
                continue
            if m_at.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
                continue
            comp = _bfs_component_without_bond(cur_m, d_idx, d_idx, m_idx)
            if m_idx in comp or len(comp) < 6:
                continue
            if any(
                cur_m.GetAtomWithIdx(i).GetAtomicNum() == 0
                or cur_m.GetAtomWithIdx(i).GetSymbol() not in _NONMETAL_SYMS
                or cur_m.GetAtomWithIdx(i).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                for i in comp
            ):
                continue
            sig = _extract_submol_with_star(cur_m, comp, d_idx, Chem.BondType.DATIVE)
            if sig and sig in d1_tbl:
                lab_cand = d1_tbl[sig]
                # On multinuclear complexes (`n_metals_total > 1`), lock to a single dative label so `*` order is 100% invariant
                if n_metals_total > 1 and locked_dat_lab is not None and lab_cand != locked_dat_lab:
                    continue
                cand = (len(comp), -min(comp), comp, d_idx, m_idx, lab_cand)
                if best_dat is None or cand[:2] > best_dat[:2]:
                    best_dat = cand
        if best_dat is None:
            break
        _, _, comp, d_idx, m_idx, lab = best_dat
        if locked_dat_lab is None:
            locked_dat_lab = lab
        folded_any_dative = True
        fid = next_fid
        next_fid += 1
        st = Chem.Atom(0)
        st.SetIntProp("_fold_id", fid)
        st_idx = work.AddAtom(st)
        work.AddBond(st_idx, m_idx, Chem.BondType.DATIVE)
        for rm_i in sorted(comp, reverse=True):
            work.RemoveAtom(rm_i)
        fold_labels[fid] = lab

    # Step 3: Fold long homologous chains (`C6H13..C24H49`, `C4F9..C16F33`), homogeneous & disjoint from Step 2!
    locked_cov_lab: Optional[str] = None
    while not folded_any_dative:
        cur_m = work.GetMol()
        try:
            cur_m.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(cur_m)
        except Exception:
            break
        best_cov = None
        for b in cur_m.GetBonds():
            if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing() or b.GetStereo() != Chem.BondStereo.STEREONONE:
                continue
            a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            comp1 = _bfs_component_without_bond(cur_m, a1, a1, a2)
            if a2 in comp1:
                continue
            comp2 = _bfs_component_without_bond(cur_m, a2, a1, a2)

            for p_idx, c_idx, p_comp, s_comp in [(a1, a2, comp1, comp2), (a2, a1, comp2, comp1)]:
                if len(s_comp) < 6:
                    continue
                p_at = cur_m.GetAtomWithIdx(p_idx)
                c_at = cur_m.GetAtomWithIdx(c_idx)
                if p_at.GetAtomicNum() == 0 or p_at.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
                    continue
                if p_at.GetSymbol() not in _NONMETAL_SYMS and c_at.GetNoImplicit():
                    continue
                p_has_m = any(cur_m.GetAtomWithIdx(i).GetAtomicNum() > 0 and cur_m.GetAtomWithIdx(i).GetSymbol() not in _NONMETAL_SYMS for i in p_comp)
                s_has_m = any(cur_m.GetAtomWithIdx(i).GetAtomicNum() > 0 and cur_m.GetAtomWithIdx(i).GetSymbol() not in _NONMETAL_SYMS for i in s_comp)
                if s_has_m or (not p_has_m and len(s_comp) >= len(p_comp)):
                    continue
                if any(
                    cur_m.GetAtomWithIdx(i).GetAtomicNum() == 0
                    or cur_m.GetAtomWithIdx(i).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                    for i in s_comp
                ):
                    continue
                has_ez = any(
                    bb.GetStereo() != Chem.BondStereo.STEREONONE
                    for i in s_comp
                    for bb in cur_m.GetAtomWithIdx(i).GetBonds()
                )
                if has_ez:
                    continue
                sig = _extract_submol_with_star(cur_m, s_comp, c_idx, Chem.BondType.SINGLE)
                if sig and sig in s1_tbl:
                    lab_cand = s1_tbl[sig]
                    if locked_cov_lab is not None and lab_cand != locked_cov_lab:
                        continue
                    cand = (len(s_comp), -min(s_comp), s_comp, p_idx, lab_cand)
                    if best_cov is None or cand[:2] > best_cov[:2]:
                        best_cov = cand

        if best_cov is None:
            break
        _, _, s_comp, p_idx, lab = best_cov
        if locked_cov_lab is None:
            locked_cov_lab = lab
        fid = next_fid
        next_fid += 1
        st = Chem.Atom(0)
        st.SetIntProp("_fold_id", fid)
        st_idx = work.AddAtom(st)
        work.AddBond(p_idx, st_idx, Chem.BondType.SINGLE)
        for rm_i in sorted(s_comp, reverse=True):
            work.RemoveAtom(rm_i)
        fold_labels[fid] = lab

    if not fold_labels:
        return f"{PREFIX_CANON}{ref_iso}<sep>"

    try:
        final_mol = work.GetMol()
        Chem.SanitizeMol(final_mol)
        smi_fold = Chem.MolToSmiles(final_mol, isomericSmiles=True)
        out_ord = list(final_mol.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])
        a_tags: List[str] = []
        star_ord = 0
        for ai in out_ord:
            at = final_mol.GetAtomWithIdx(ai)
            if at.GetAtomicNum() == 0:
                fid = at.GetIntProp("_fold_id")
                a_tags.append(f"<a>{star_ord}:{fold_labels[fid]}</a>")
                star_ord += 1
        esmi_cand = f"{PREFIX_CANON}{smi_fold}<sep>{''.join(a_tags)}"
        expanded = expand_odan_esmiles(esmi_cand)
        if expanded == ref_iso:
            return esmi_cand
    except Exception:
        pass
    return f"{PREFIX_CANON}{ref_iso}<sep>"
