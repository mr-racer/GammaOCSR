"""Unified organometallic coordination canonicalizer & chemical hygiene (CANON_VERSION = 3, metal-coord-canon-v4).

Single source of truth shared across:
  - Dataset curation (`organometallics/finalize.py`, `build_gamma_v1_data.py`, `audit_gamma_metallo_stats.py`)
  - On-policy DPOP mining (`train_odan_gamma.py`)
  - Inference & evaluation (`Marginal MAP`, Markush-metal equivalence, `chem_plausibility.py`)

Upgrades over `metal-coord-canon-v3` (`metal_postprocess.py`) + `tools/canon_smiles.py` (`CANON_VERSION = 2`):
  1. Reversed dative flip `M->L` -> `L->M` for non-metal donors (preserving Z-acceptors B/Al/Ga/In/Si/Ge/Sn/Sb/Bi).
  2. Terminal `sp` cyanide `[C-]#N->M` and acetylide `RC#[C-]->M` -> covalent `N#C-M` / `RC#C-M`.
  3. Cyclometalated `C,C`-chelating NHC `M=C` (checks internal ring bonds instead of `not mb.IsInRing()`).
  4. Uncompensated covalent `[P+]-M` / `[As+/N+/O+/S+]-M` -> neutral dative `D->M`.
  5. Six-membered aromatic pyridyl-type `[n]-M` -> `[n]->M` (strictly excluding 5-ring pyrrolyl/indolyl X-donors).
  6. `mu`-bridging donors (`len(m_bonds) >= 2`): `mu-Hal`, `mu-OR/SR/NR2/PR2`, `mu-CO`.
  7. `Option A` charge balancing for all-dative anionic ligands (`Cp-`, `Cp*-`, `indenyl-`, `allyl-`, `Tp-`, `Bp-`,
     `dmgH-`, `dmgBF2-`) matching `tools/canon_smiles.py` ferrocene/allyl tests (`net_q == 0` for neutral complexes).
  8. CAAC `[CH]-M` repair in `sanitize_molfile_lm_bugs_v4` (1 ring N + 1 quaternary alpha-C in 5/6-ring).
  9. Full CXSMILES `*`-label (`|$...$|`) support through `repair_v4` + `canonical_resonance` (fixes `is_mk and is_met`!)
     with the C++ `ResonanceMolSupplier` explosion guard (`len(single)<=6 & n_atoms<=95 & n_rings<=9`).
 10. Fixed `is_coord_singlet_carbene()` preventing the 10.37% NHC/CAAC/Grubbs carbene deletion bug!
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations, product
import re
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

RULE_VERSION = "metal-coord-canon-v4"
CANON_VERSION = 3
RESONANCE_MAX = 256
# Жесткие пороги на изолированный фрагмент перед RDKit ResonanceMolSupplier:
# отсекают C++ экспоненциальный взрыв на MOF-лигандах (напр. триазинтрибензоат: 33 ат., 36 conj_bonds),
# многозарядных полиазидах/гексакарбоксилатах и замещённых порфиринах, сохраняя все хелаты (<50 мс).
RESONANCE_MAX_FRAG_ATOMS = 44
RESONANCE_MAX_FRAG_RINGS = 5
RESONANCE_MAX_FRAG_AROM = 24
RESONANCE_MAX_CONJ_BONDS = 28
RESONANCE_MAX_CONJ_CHARGED = 4
FIXPOINT_PASSES = 3
LABEL_ISO = 9000

NONMETALS: Set[str] = {
    "H", "He", "B", "C", "N", "O", "F", "Ne",
    "Si", "P", "S", "Cl", "Ar",
    "Ge", "As", "Se", "Br", "Kr",
    "Sb", "Te", "I", "Xe",
    "At", "Rn", "*",
}
Z_ACCEPTORS: Set[str] = {"B", "Al", "Ga", "In", "Si", "Ge", "Sn", "Sb", "Bi"}
DONOR_NONMETALS: Set[str] = {"N", "O", "P", "S", "F", "Cl", "Br", "I", "As", "Se", "Te"}
USUAL_VALENCE: Dict[str, int] = {
    "B": 3, "C": 4, "N": 3, "O": 2, "P": 3, "S": 2,
    "As": 3, "Se": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1,
}
RING_HETERO: Set[str] = {"N", "O", "S", "P", "Se"}
ALKALI_ALKALINE: Set[str] = {"Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba"}
LATE_METALS_NO_NEG2: Set[str] = {"Au", "Ag", "Cu", "Pd", "Pt", "Ni", "Rh", "Ir", "Ru", "Zn", "Cd", "Hg"}

# Periodic group for Option-A d>=0 safety guard (transition metals)
_TM_GROUP: Dict[str, int] = {
    "Sc": 3, "Y": 3,
    "Ti": 4, "Zr": 4, "Hf": 4,
    "V": 5, "Nb": 5, "Ta": 5,
    "Cr": 6, "Mo": 6, "W": 6,
    "Mn": 7, "Tc": 7, "Re": 7,
    "Fe": 8, "Ru": 8, "Os": 8,
    "Co": 9, "Rh": 9, "Ir": 9,
    "Ni": 10, "Pd": 10, "Pt": 10,
    "Cu": 11, "Ag": 11, "Au": 11,
    "Zn": 12, "Cd": 12, "Hg": 12,
}

BT = Chem.BondType


def is_metal(atom: Chem.Atom) -> bool:
    return atom.GetAtomicNum() > 0 and atom.GetSymbol() not in NONMETALS


def has_metal_atom(mol: Chem.Mol) -> bool:
    return any(is_metal(a) for a in mol.GetAtoms())


def is_coord_singlet_carbene(atom: Chem.Atom) -> bool:
    """True for coordinated singlet carbenes: NHC, CAAC, Fischer carbene, Grubbs `[CH]->Ru`, `[CH2]->Ru`, `mu-C(R2)`.

    RDKit represents dative singlet carbenes `[C]->[M]` with `GetNumRadicalElectrons() == 2`.
    """
    if atom.GetSymbol() != "C" or atom.GetFormalCharge() != 0 or atom.GetNumRadicalElectrons() != 2:
        return False
    m_dat = [
        b for b in atom.GetBonds()
        if b.GetBondType() == BT.DATIVE
        and b.GetBeginAtomIdx() == atom.GetIdx()
        and is_metal(b.GetOtherAtom(atom))
    ]
    if not (1 <= len(m_dat) <= 2):
        return False
    cov_val = atom.GetTotalNumHs() + sum(
        b.GetBondTypeAsDouble() for b in atom.GetBonds() if b.GetBondType() != BT.DATIVE
    )
    return abs(cov_val - 2.0) < 1e-6


_CBC_L_TYPE_RE = re.compile(
    r"^(?:L(?:[0-9nmkxy']|'[0-9]?)?|NHC|CAAC|Solv?|PR3|PAr3|Py|py|THF|MeCN|NCMe|DMSO|DMF|DME|COD|NBD|bpy|phen|CO|CNR)$"
)
_CBC_X_TYPE_RE = re.compile(
    r"^(?:X(?:[0-9']|'[0-9]?)?|Hal|R(?:[0-9fF']|'[0-9]?)?|Ar(?:[0-9']|'[0-9]?)?|Alk|Y(?:[0-9'])?)$"
)
_CARBENE_STAB_HET = frozenset({"N", "O", "S", "P", "Se", "Si", "B"})
_METATHESIS_METALS = frozenset({"Ru", "Os", "Mo", "W", "Re", "Ta"})


def is_unstabilized_dialkyl_carbene(atom: Chem.Atom) -> bool:
    """True ONLY for chemically dubious non-bridging naked divalent `[C](R)(R')->M` with no heteroatom
    stabilization, no adjacent carbonyl/imine/double/triple bond, not in a heterocycle (rNHC), and not on a
    metathesis metal (`Ru/Os/Mo/W/Re/Ta`).

    Strictly preserves 100% of:
      - NHC / CAAC / Fischer carbenes (`N/O/S/P/Se/Si/B` neighbor)
      - Schrock / Grubbs `M=C` alkylidenes & `M#C` alkylidynes (`DOUBLE`/`TRIPLE`)
      - Hoveyda-Grubbs dative `[CH]->Ru/Os` (`H >= 1`) & indenylidenes on metathesis metals
      - alpha-carbonyl / dicarbonyl carbenes, vinylidenes, allenylidenes, CO/CNR
      - mu2-bridging carbenes (`M<-C->M`), Piers PC(carbene)P diaryl pincers, remote NHCs (pyridylidenes)
    """
    if not is_coord_singlet_carbene(atom):
        return False
    if atom.GetTotalNumHs() >= 1:
        return False
    m_bond_idxs = {b.GetIdx() for b in atom.GetBonds() if is_metal(b.GetOtherAtom(atom))}
    if len(m_bond_idxs) != 1:
        return False  # preserve mu2-bridging carbenes
    mol = atom.GetOwningMol()
    mb0 = mol.GetBondWithIdx(next(iter(m_bond_idxs)))
    m_sym = mb0.GetOtherAtom(atom).GetSymbol()
    if m_sym in _METATHESIS_METALS:
        return False
    int_bonds = [b for b in atom.GetBonds() if b.GetIdx() not in m_bond_idxs]
    if len(int_bonds) != 2:
        return False
    if any(b.GetBondType() in (BT.DOUBLE, BT.TRIPLE) for b in int_bonds):
        return False
    nbs = [b.GetOtherAtom(atom) for b in int_bonds]
    if any(nb.GetSymbol() in _CARBENE_STAB_HET for nb in nbs):
        return False
    # Adjacent carbonyl/imine/thiocarbonyl/cyano EWG stabilization
    for nb in nbs:
        for bb in nb.GetBonds():
            if bb.GetBondType() in (BT.DOUBLE, BT.TRIPLE) and bb.GetOtherAtom(nb).GetSymbol() in ("O", "N", "S"):
                return False
    # Preserve conjugated remote NHCs / pyridylidenes (ring contains N/O/S AND all other ring atoms are sp2/aromatic)
    if atom.IsInRing():
        ri = mol.GetRingInfo()
        ai = atom.GetIdx()
        for r in ri.AtomRings():
            if ai in r and len(r) <= 7:
                others = [mol.GetAtomWithIdx(ri_a) for ri_a in r if ri_a != ai]
                if any(o.GetSymbol() in ("N", "O", "S") for o in others) and all(
                    o.GetIsAromatic() or o.GetHybridization() == Chem.HybridizationType.SP2 for o in others
                ):
                    return False
    # Preserve pure diaryl carbenes (e.g. Piers PC(carbene)P pincers where both neighbors are aromatic C)
    if all(nb.GetIsAromatic() for nb in nbs):
        return False
    return True


def _normalize_markush_metal_lx(edited: Chem.RWMol, back: Dict[int, str]) -> bool:
    """Green's CBC deterministic bond normalization for generic `*` ligands directly bound to a metal:
      - Neutral 2e L-type (`L`, `L1`, `Ln`, `NHC`, `Solv`, `Py`, ...) -> `DATIVE` (`*->M`)
      - Anionic/covalent 1e X-type (`X`, `X1`, `Hal`, `R`, `Ar`, `Rf`, `Y`, ...) -> `SINGLE` (`*-M`)
      - Ambiguous labels (`E`, `Z`, `D`, `A`, `M`, unlabeled) -> unchanged.
    """
    if not back:
        return False
    changed = False
    for a in edited.GetAtoms():
        if a.GetAtomicNum() != 0 or a.GetDegree() != 1:
            continue
        lab = back.get(a.GetIsotope(), "").strip()
        if not lab:
            continue
        b = a.GetBonds()[0]
        oa = b.GetOtherAtom(a)
        if not is_metal(oa):
            continue
        bt = b.GetBondType()
        if bt not in (BT.SINGLE, BT.DATIVE):
            continue
        want = None
        if _CBC_L_TYPE_RE.match(lab):
            want = BT.DATIVE
        elif _CBC_X_TYPE_RE.match(lab):
            want = BT.SINGLE
        if want is None:
            continue
        ai, mi = a.GetIdx(), oa.GetIdx()
        if bt != want or (want == BT.DATIVE and b.GetBeginAtomIdx() != ai):
            edited.RemoveBond(ai, mi)
            edited.AddBond(ai, mi, want)
            changed = True
    return changed


def is_nitroxide_radical(atom: Chem.Atom) -> bool:
    """True for genuine stable nitroxide O-radicals (e.g., TEMPO `R2N-[O]`)."""
    if atom.GetSymbol() == "O" and atom.GetNumRadicalElectrons() == 1 and atom.GetFormalCharge() == 0:
        nbs = atom.GetNeighbors()
        return len(nbs) == 1 and nbs[0].GetSymbol() == "N"
    return False


def is_all_dative_n4_macrocycle_metal(mol: Chem.Mol, metal_atom: Chem.Atom) -> bool:
    """True if `metal_atom` sits inside a single closed conjugated N4 macrocycle (porphyrin/phthalocyanine/corrole)
    where all 4 ring nitrogens are bonded via DATIVE bonds (apparent OS=0 artifact for Zn/Co/Ni/Cu/Fe porphyrins).

    Strictly excludes pairs of separate neutral bidentate ligands like `Ru(bpy)2` or `Ir(ppy)2(bpy)`!
    """
    n_dat = [
        b.GetOtherAtom(metal_atom)
        for b in metal_atom.GetBonds()
        if b.GetBondType() == BT.DATIVE and b.GetOtherAtom(metal_atom).GetSymbol() == "N" and b.GetOtherAtom(metal_atom).IsInRing()
    ]
    if len(n_dat) != 4:
        return False
    n_cov = [
        b for b in metal_atom.GetBonds()
        if b.GetBondType() != BT.DATIVE and b.GetOtherAtom(metal_atom).GetSymbol() == "N"
    ]
    if n_cov:
        return False

    # Verify all 4 N atoms belong to the SAME ligand component when all metals are removed
    # AND each N lies in a 5-membered pyrrole/isoindole ring (porphyrin/phthalocyanine signature).
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    n_idxs = {a.GetIdx() for a in n_dat}
    for ni in n_idxs:
        if not any(ni in r and len(r) == 5 for r in atom_rings):
            return False

    m_set = {a.GetIdx() for a in mol.GetAtoms() if is_metal(a)}
    start = next(iter(n_idxs))
    seen = set(m_set) | {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for nb in mol.GetAtomWithIdx(u).GetNeighbors():
            v = nb.GetIdx()
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return n_idxs.issubset(seen)


def encode_labels(mol: Chem.Mol) -> Dict[int, str]:
    """Encode CXSMILES `*` `atomLabel` properties into temporary isotopes `LABEL_ISO + i`."""
    labs = sorted({
        a.GetProp("atomLabel")
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 0 and a.HasProp("atomLabel") and a.GetProp("atomLabel")
    })
    code = {lab: LABEL_ISO + i for i, lab in enumerate(labs)}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0 and a.HasProp("atomLabel") and a.GetProp("atomLabel"):
            a.SetIsotope(code[a.GetProp("atomLabel")])
            a.ClearProp("atomLabel")
            if a.HasProp("dummyLabel"):
                a.ClearProp("dummyLabel")
    return {v: k for k, v in code.items()}


def _output_order(mol: Chem.Mol) -> List[int]:
    return list(mol.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])


def decode_labels(smiles: str, back: Dict[int, str], keep_stereo: bool = True) -> str:
    """Restore temporary `LABEL_ISO` isotopes on `*` back to CXSMILES `|$...$|` labels."""
    if not back:
        return smiles
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return smiles
    labels: Dict[int, str] = {}
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0 and a.GetIsotope() in back:
            labels[a.GetIdx()] = back[a.GetIsotope()]
            a.SetIsotope(0)
    smi = Chem.MolToSmiles(m, canonical=False, isomericSmiles=keep_stereo)
    order = _output_order(m)
    return f"{smi} |${';'.join(labels.get(i, '') for i in order)}$|"


def _extract_frag_submol(lig: Chem.Mol, frag_atoms: Sequence[int]) -> Tuple[Chem.Mol, List[int], Dict[int, int]]:
    """Построить изолированную подмолекулу одного связного фрагмента `lig` для локального ResonanceMolSupplier."""
    rw = Chem.RWMol()
    orig_by_sub: List[int] = list(frag_atoms)
    sub_by_orig: Dict[int, int] = {}
    for orig_idx in orig_by_sub:
        a = lig.GetAtomWithIdx(orig_idx)
        new_a = Chem.Atom(a)
        sub_idx = rw.AddAtom(new_a)
        sub_by_orig[orig_idx] = sub_idx
    fset = set(orig_by_sub)
    for b in lig.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in fset and v in fset:
            rw.AddBond(sub_by_orig[u], sub_by_orig[v], b.GetBondType())
            nb = rw.GetBondBetweenAtoms(sub_by_orig[u], sub_by_orig[v])
            nb.SetIsAromatic(b.GetIsAromatic())
    sub = rw.GetMol()
    sub.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(sub)
    return sub, orig_by_sub, sub_by_orig


def _has_mixed_conjugated_component(
    sub: Chem.Mol,
    orig_by_sub: Sequence[int],
    contacts: Dict[int, List[int]],
    single: Dict[int, int],
) -> bool:
    """True, если внутри фрагмента есть сопряжённая компонента и с ковалентным, и с дативным контактом."""
    adj: Dict[int, List[int]] = {}
    for b in sub.GetBonds():
        if not b.GetIsConjugated():
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    seen: Set[int] = set()
    for start in adj:
        if start in seen:
            continue
        comp: List[int] = []
        stack = [start]
        seen.add(start)
        while stack:
            u = stack.pop()
            comp.append(u)
            for nxt in adj[u]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        has_s = any(orig_by_sub[idx] in single for idx in comp)
        has_d = any(
            orig_by_sub[idx] in contacts and len(contacts[orig_by_sub[idx]]) > single.get(orig_by_sub[idx], 0)
            for idx in comp
        )
        if has_s and has_d:
            return True
    return False


def canonical_resonance(mol: Chem.Mol, keep_stereo: bool = True, deadline: Optional[float] = None) -> str:
    """Minimal canonical SMILES over metal-ligand resonance forms & `mu`-bridge metal choices (C++-guarded)."""
    base = Chem.MolToSmiles(mol, isomericSmiles=keep_stereo)
    if deadline is not None and time.monotonic() >= deadline:
        return base
    metals = {a.GetIdx() for a in mol.GetAtoms() if is_metal(a)}
    if not metals:
        return base

    contacts: Dict[int, List[int]] = {}
    single: Dict[int, int] = {}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (i in metals) == (j in metals) or b.GetBondType() not in (BT.SINGLE, BT.DATIVE):
            continue
        d, m = (j, i) if i in metals else (i, j)
        contacts.setdefault(d, []).append(m)
        if b.GetBondType() == BT.SINGLE:
            single[d] = single.get(d, 0) + 1
    if not single:
        return base

    q0 = {a.GetIdx(): a.GetFormalCharge() for a in mol.GetAtoms()}
    rad0 = {a.GetIdx(): a.GetNumRadicalElectrons() for a in mol.GetAtoms()}
    lig = Chem.RWMol(mol)
    for d, ms in contacts.items():
        for m in ms:
            lig.RemoveBond(d, m)
        lig.GetAtomWithIdx(d).SetFormalCharge(q0[d] - single.get(d, 0))
    try:
        lig.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(lig)
    except Exception:
        return base

    q_lig = {a.GetIdx(): a.GetFormalCharge() for a in lig.GetAtoms()}
    lig_mol = lig.GetMol()

    # Изолируем каждый связный фрагмент, где в одной сопряжённой компоненте есть и ковалентный, и дативный контакт:
    # чужие фрагменты (PPh3, cod, противоионы, металлы) не попадают в C++ ResonanceMolSupplier.
    # Для каждого фрагмента проверяем строгие пределы по числу сопряжённых связей и зарядов, исключая C++ взрыв.
    frag_variants: List[List[Tuple[Dict[int, int], List[Tuple[int, int, Chem.BondType]]]]] = []
    total_combos = 1
    for fatoms in Chem.GetMolFrags(lig_mol, asMols=False):
        if deadline is not None and time.monotonic() >= deadline:
            return base
        fset = set(fatoms)
        frag_single = [d for d in single if d in fset]
        if not frag_single:
            continue
        if not any(d in fset and len(contacts[d]) > single.get(d, 0) for d in contacts):
            continue
        try:
            sub, orig_by_sub, _ = _extract_frag_submol(lig_mol, fatoms)
        except Exception:
            continue
        if not _has_mixed_conjugated_component(sub, orig_by_sub, contacts, single):
            continue
        sub_rings = sub.GetRingInfo().NumRings()
        sub_arom = sum(1 for a in sub.GetAtoms() if a.GetIsAromatic())
        conj_bonds = [b for b in sub.GetBonds() if b.GetIsConjugated()]
        conj_atoms = {b.GetBeginAtomIdx() for b in conj_bonds} | {b.GetEndAtomIdx() for b in conj_bonds}
        conj_charged = sum(1 for idx in conj_atoms if sub.GetAtomWithIdx(idx).GetFormalCharge() != 0)
        if not (
            len(frag_single) <= 6
            and sub.GetNumAtoms() <= RESONANCE_MAX_FRAG_ATOMS
            and sub_rings <= RESONANCE_MAX_FRAG_RINGS
            and sub_arom <= RESONANCE_MAX_FRAG_AROM
            and len(conj_bonds) <= RESONANCE_MAX_CONJ_BONDS
            and conj_charged <= RESONANCE_MAX_CONJ_CHARGED
        ):
            continue
        try:
            # Kekulize copy before ResonanceMolSupplier so aromatic vs dearomatized inputs
            # (e.g. V(V) pyridine-thiosemicarbazone `pvk_2983540`) yield the EXACT same resonance set!
            sub_res = Chem.Mol(sub)
            try:
                Chem.Kekulize(sub_res, clearAromaticFlags=True)
            except Exception:
                sub_res = sub
            sup = Chem.ResonanceMolSupplier(sub_res, 0, RESONANCE_MAX)
            n = len(sup)
        except Exception:
            continue
        if n <= 0 or n >= RESONANCE_MAX:
            continue
        variants: List[Tuple[Dict[int, int], List[Tuple[int, int, Chem.BondType]]]] = []
        for k in range(n):
            res_sub = sup[k]
            if res_sub is None:
                continue
            ok = True
            q_map: Dict[int, int] = {}
            for a in res_sub.GetAtoms():
                orig_i = orig_by_sub[a.GetIdx()]
                q_new = a.GetFormalCharge()
                if orig_i not in contacts:
                    if q_new != q_lig[orig_i]:
                        ok = False
                        break
                else:
                    s_new = q0[orig_i] - q_new
                    if not (0 <= s_new <= len(contacts[orig_i])):
                        ok = False
                        break
                q_map[orig_i] = q_new
            if not ok:
                continue
            b_list = [
                (orig_by_sub[b.GetBeginAtomIdx()], orig_by_sub[b.GetEndAtomIdx()], b.GetBondType())
                for b in res_sub.GetBonds()
            ]
            variants.append((q_map, b_list))
        if variants and total_combos * len(variants) <= RESONANCE_MAX:
            frag_variants.append(variants)
            total_combos *= len(variants)

    base_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    best, best_key, tried = base, (-base_arom, base), 0
    combo_iter = product(*frag_variants) if frag_variants else [()]
    for combo in combo_iter:
        if deadline is not None and time.monotonic() >= deadline:
            return best
        res = Chem.RWMol(lig_mol)
        for q_map, b_list in combo:
            for orig_i, q_new in q_map.items():
                atom = res.GetAtomWithIdx(orig_i)
                atom.SetIsAromatic(False)
                atom.SetFormalCharge(q_new)
            for u, v, bt in b_list:
                bond = res.GetBondBetweenAtoms(u, v)
                if bond is not None:
                    bond.SetIsAromatic(False)
                    bond.SetBondType(bt)
        cov: Dict[int, int] = {}
        ok = True
        for a in res.GetAtoms():
            i = a.GetIdx()
            if i not in contacts:
                ok = a.GetFormalCharge() == q_lig[i]
            else:
                cov[i] = q0[i] - a.GetFormalCharge()
                ok = 0 <= cov[i] <= len(contacts[i])
            if not ok:
                break
        if not ok:
            continue

        choices = [[(i, set(c)) for c in combinations(contacts[i], s)] for i, s in cov.items()]
        for pick in product(*choices):
            tried += 1
            if tried > RESONANCE_MAX or (deadline is not None and time.monotonic() >= deadline):
                return best
            cand = Chem.RWMol(res)
            for i, covalent in pick:
                cand.GetAtomWithIdx(i).SetFormalCharge(q0[i])
                for m in contacts[i]:
                    cand.AddBond(i, m, BT.SINGLE if m in covalent else BT.DATIVE)
            try:
                cand.UpdatePropertyCache(strict=False)
                Chem.SanitizeMol(cand)
            except Exception:
                continue
            if any(a.GetNumRadicalElectrons() != rad0[a.GetIdx()] for a in cand.GetAtoms()):
                continue
            c_arom = sum(1 for a in cand.GetAtoms() if a.GetIsAromatic())
            smi = Chem.MolToSmiles(cand, isomericSmiles=keep_stereo)
            ckey = (-c_arom, smi)
            if ckey < best_key:
                best_key = ckey
                best = smi
    return best


def _canonicalize_all_dative_anionic_pi(mol: Chem.Mol, keep_stereo: bool = True) -> Chem.Mol:
    """Canonicalize formal `-1` position inside all-dative aromatic 5-membered anionic pi-rings
    (`eta5-Cp-`, `eta5-indenyl-`, `eta5-fluorenyl-`, e.g. `ru_1295900` C1 vs C2 `[cH-]`).

    Purely tries placing the single `-1` charge on each valid aromatic carbon of the 5-ring (<=5 cands, <0.1 ms),
    preserving total charge, H counts, zero new radicals, and selecting minimal canonical SMILES.
    """
    metals = {a.GetIdx() for a in mol.GetAtoms() if is_metal(a)}
    if not metals:
        return mol
    rad0 = [a.GetNumRadicalElectrons() for a in mol.GetAtoms()]
    h0 = [a.GetTotalNumHs() for a in mol.GetAtoms()]
    ri = mol.GetRingInfo()
    cur = mol
    for ring in ri.AtomRings():
        if len(ring) != 5:
            continue
        r_atoms = [cur.GetAtomWithIdx(i) for i in ring]
        if not all(a.GetSymbol() == "C" and a.GetIsAromatic() for a in r_atoms):
            continue
        # Must be coordinated exclusively via DATIVE bonds to a common metal (no covalent C-M bond on ring)
        m_sets = []
        ok_dat = True
        for a in r_atoms:
            m_dat = set()
            for b in a.GetBonds():
                oa = b.GetOtherAtom(a)
                if oa.GetIdx() in metals:
                    if b.GetBondType() != BT.DATIVE:
                        ok_dat = False
                        break
                    m_dat.add(oa.GetIdx())
            if not ok_dat or not m_dat:
                ok_dat = False
                break
            m_sets.append(m_dat)
        if not ok_dat or not set.intersection(*m_sets):
            continue
        negs = [i for i in ring if cur.GetAtomWithIdx(i).GetFormalCharge() == -1]
        if len(negs) != 1 or any(cur.GetAtomWithIdx(i).GetFormalCharge() not in (0, -1) for i in ring):
            continue
        neg_i = negs[0]
        # Candidate sites: carbons in this 5-ring with degree (non-metal) == 2 or 3 (CH or substituted C)
        best_smi = Chem.MolToSmiles(cur, isomericSmiles=keep_stereo)
        best_mol = cur
        for cand_i in ring:
            if cand_i == neg_i:
                continue
            rw = Chem.RWMol(cur)
            rw.GetAtomWithIdx(neg_i).SetFormalCharge(0)
            rw.GetAtomWithIdx(cand_i).SetFormalCharge(-1)
            try:
                rw.UpdatePropertyCache(strict=False)
                Chem.SanitizeMol(rw)
            except Exception:
                continue
            if any(
                rw.GetAtomWithIdx(k).GetNumRadicalElectrons() != rad0[k]
                or rw.GetAtomWithIdx(k).GetTotalNumHs() != h0[k]
                for k in ring
            ):
                continue
            smi = Chem.MolToSmiles(rw, isomericSmiles=keep_stereo)
            if smi < best_smi:
                best_smi = smi
                best_mol = rw.GetMol()
        cur = best_mol
    return cur


def _canon_once(
    smiles: str, keep_stereo: bool = True, deadline: Optional[float] = None
) -> Tuple[Optional[str], str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "rdkit_parse_error"
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    back = encode_labels(mol)
    mol = _canonicalize_all_dative_anionic_pi(mol, keep_stereo=keep_stereo)
    return (
        decode_labels(
            canonical_resonance(mol, keep_stereo=keep_stereo, deadline=deadline),
            back,
            keep_stereo=keep_stereo,
        ),
        "",
    )


def canon_core(
    smiles: Optional[str], keep_stereo: bool = True, deadline: Optional[float] = None
) -> Tuple[Optional[str], str]:
    """Fixpoint resonance-canonical SMILES (supports CXSMILES `|$...$|` labels)."""
    if not smiles or not isinstance(smiles, str):
        return None, "empty"
    cur, err = _canon_once(smiles.strip(), keep_stereo=keep_stereo, deadline=deadline)
    if cur is None:
        return None, err
    for _ in range(FIXPOINT_PASSES):
        if deadline is not None and time.monotonic() >= deadline:
            return cur, ""
        nxt, err = _canon_once(cur, keep_stereo=keep_stereo, deadline=deadline)
        if nxt is None:
            return None, f"non_reparseable: {err}"
        if nxt == cur:
            return cur, ""
        cur = nxt
    return cur, "non_convergent"


def _apply_option_a_charge_balance(edited: Chem.RWMol) -> bool:
    """Option A: balance formal charge for all-dative anionic ligands (`Cp-`, `allyl-`, `Tp-`, `dmgH-`, `dmgBF2-`)
    when the metal fragment has unbalanced negative charge and metal has `q_M <= 0`.
    """
    m_set = {a.GetIdx() for a in edited.GetAtoms() if is_metal(a)}
    if not m_set:
        return False

    frags = Chem.GetMolFrags(edited, asMols=False)
    frag_q: Dict[int, int] = {}
    atom_to_fidx: Dict[int, int] = {}
    for fi, fatoms in enumerate(frags):
        fq = sum(edited.GetAtomWithIdx(i).GetFormalCharge() for i in fatoms)
        frag_q[fi] = fq
        for i in fatoms:
            atom_to_fidx[i] = fi

    seen = set(m_set)
    shifts: Dict[int, int] = Counter()
    for a in edited.GetAtoms():
        ai = a.GetIdx()
        if ai in seen:
            continue
        comp: List[int] = []
        stack = [ai]
        seen.add(ai)
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb in edited.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        cov_to_m = False
        dat_metals: Counter = Counter()
        for u in comp:
            au = edited.GetAtomWithIdx(u)
            for b in au.GetBonds():
                v = b.GetOtherAtomIdx(u)
                if v in m_set:
                    if b.GetBondType() == BT.DATIVE:
                        dat_metals[v] += 1
                    else:
                        cov_to_m = True
        if cov_to_m or not dat_metals:
            continue
        lig_q = sum(edited.GetAtomWithIdx(u).GetFormalCharge() for u in comp)
        if lig_q >= 0:
            continue
        neg_atoms = [edited.GetAtomWithIdx(u) for u in comp if edited.GetAtomWithIdx(u).GetFormalCharge() < 0]
        if not neg_atoms or not all(na.GetSymbol() in ("C", "B", "N", "O", "S") for na in neg_atoms):
            continue
        # Only shift genuine anionic ligands (skip lone 1-atom ions like bare [Cl-]->M which Rule 4 handles)
        if len(comp) == 1:
            continue
        need = -lig_q
        if len(dat_metals) == 1:
            tm = next(iter(dat_metals.keys()))
            shifts[tm] += need
        elif len(dat_metals) > 1 and need % len(dat_metals) == 0:
            per_m = need // len(dat_metals)
            for tm in dat_metals:
                shifts[tm] += per_m

    changed = False
    for mi, sh in sorted(shifts.items()):
        if sh <= 0:
            continue
        fi = atom_to_fidx[mi]
        ma = edited.GetAtomWithIdx(mi)
        qm = ma.GetFormalCharge()
        if frag_q[fi] <= -sh and qm <= 0:
            # Safety guard: for d-block metals, verify new OS does not exceed group (d >= 0)
            sym = ma.GetSymbol()
            if sym in _TM_GROUP:
                cov_m = ma.GetTotalNumHs(includeNeighbors=False) + sum(
                    b.GetBondTypeAsDouble()
                    for b in ma.GetBonds()
                    if b.GetBondType() != BT.DATIVE and not is_metal(b.GetOtherAtom(ma))
                )
                if qm + sh + cov_m > _TM_GROUP[sym]:
                    continue
            ma.SetFormalCharge(qm + sh)
            frag_q[fi] += sh
            changed = True
    return changed


def _has_cx_m_extension(smiles: str) -> bool:
    return " |" in smiles and ",m:" in smiles or (" |m:" in smiles)


def repair_v4(
    smiles: str,
    enable_option_a: bool = True,
    apply_molfile_fixes: bool = False,
    keep_stereo: bool = True,
    canon_after: bool = True,
    normalize_markush_lx: bool = False,
    deadline: Optional[float] = None,
) -> Tuple[str, str]:
    """Normalize coordination SMILES/CXSMILES under `metal-coord-canon-v4` without any reference.

    Returns `(normalized_smiles, status)` where `status ∈ {"changed", "unchanged", "fallback", "unscorable"}`.
    Preserves CXSMILES `|$...$|` vertex labels so Markush-metal complexes get full repair + resonance!
    """
    if not smiles or not isinstance(smiles, str):
        return smiles, "unscorable"
    raw = smiles.strip()
    if _has_cx_m_extension(raw):
        # Preserve `m:` positional ring variation untouched (rare for metals; handled by beta_esmiles)
        return raw, "unchanged"

    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return raw, "unscorable"

    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)

    if not has_metal_atom(mol):
        if canon_after:
            c_out, err = canon_core(raw, keep_stereo=keep_stereo)
            if c_out and not err:
                return c_out, ("changed" if c_out != raw else "unchanged")
        return raw, "unchanged"

    back = encode_labels(mol)
    edited = Chem.RWMol(mol)
    changed = False
    molfile_h_changed: Set[int] = set()

    # Precompute ring info & fragment charge context
    try:
        Chem.GetSymmSSSR(edited)
    except Exception:
        pass
    atom_rings = [set(r) for r in edited.GetRingInfo().AtomRings()]

    frags = Chem.GetMolFrags(edited, asMols=True, sanitizeFrags=False)
    net_q = sum(a.GetFormalCharge() for a in edited.GetAtoms())
    has_cation_counterion = any(
        (not any(is_metal(a) for a in fr.GetAtoms()) or fr.GetNumAtoms() == 1)
        for fr in frags
        if len(frags) > 1 and sum(a.GetFormalCharge() for a in fr.GetAtoms()) > 0
    )
    has_anion_counterion = any(
        (not any(is_metal(a) for a in fr.GetAtoms()) or fr.GetNumAtoms() == 1)
        for fr in frags
        if len(frags) > 1 and sum(a.GetFormalCharge() for a in fr.GetAtoms()) < 0
    )

    # Pass 0: Nitro radical normalization `O=[N+][O-]` (from mecobi/inputs.py) + Reversed dative M->L -> L->M
    for b in list(edited.GetBonds()):
        if b.GetBondType() == BT.DATIVE:
            bi, ei = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            ba, ea = edited.GetAtomWithIdx(bi), edited.GetAtomWithIdx(ei)
            if is_metal(ba) and (not is_metal(ea)) and ea.GetSymbol() in DONOR_NONMETALS and ea.GetSymbol() not in Z_ACCEPTORS:
                edited.RemoveBond(bi, ei)
                edited.AddBond(ei, bi, BT.DATIVE)
                changed = True

    for idx in range(edited.GetNumAtoms()):
        atom = edited.GetAtomWithIdx(idx)
        if atom.GetSymbol() == "N" and atom.GetFormalCharge() == 1 and atom.GetNumRadicalElectrons() == 1 and atom.GetDegree() == 2:
            o_nbs = [nb for nb in atom.GetNeighbors() if nb.GetSymbol() == "O"]
            if len(o_nbs) == 2 and any(nb.GetFormalCharge() == -1 for nb in o_nbs):
                atom.SetFormalCharge(0)
                atom.SetNumRadicalElectrons(0)
                changed = True

    # Main per-donor normalization pass
    for idx in range(edited.GetNumAtoms()):
        atom = edited.GetAtomWithIdx(idx)
        if is_metal(atom) or atom.GetAtomicNum() == 0:
            continue
        m_bonds = [b for b in atom.GetBonds() if is_metal(b.GetOtherAtom(atom))]
        if not m_bonds:
            continue

        sym = atom.GetSymbol()
        q = atom.GetFormalCharge()
        int_bonds = [b for b in atom.GetBonds() if not is_metal(b.GetOtherAtom(atom))]

        # --- Rule 6: mu-bridging donors (len(m_bonds) >= 2) ---
        if len(m_bonds) >= 2:
            # 6a. mu-CO: [O+]#[C-] bridging 2+ metals -> all dative C->M (leaves neutral keto M-C(=O)-M untouched)
            if sym == "C" and q == -1 and atom.GetTotalNumHs() == 0 and len(int_bonds) == 1:
                ib = int_bonds[0]
                other = ib.GetOtherAtom(atom)
                if other.GetSymbol() == "O" and other.GetFormalCharge() == 1 and ib.GetBondType() == BT.TRIPLE:
                    for mb in list(m_bonds):
                        mi = mb.GetOtherAtomIdx(idx)
                        if mb.GetBondType() != BT.DATIVE or mb.GetBeginAtomIdx() != idx:
                            edited.RemoveBond(idx, mi)
                            edited.AddBond(idx, mi, BT.DATIVE)
                            changed = True
                    continue

            # 6b. mu-Hal (F/Cl/Br/I) or mu-OR/SR/NR2/PR2: enforce exactly 1 SINGLE + (k-1) DATIVE
            usual = USUAL_VALENCE.get(sym)
            if (
                usual is not None
                and sym in ("F", "Cl", "Br", "I", "O", "S", "N", "P")
                and q == 0
                and not atom.GetIsAromatic()
                and all(b.GetBondType() in (BT.SINGLE, BT.DOUBLE, BT.TRIPLE) for b in int_bonds)
                and all(b.GetBondType() in (BT.SINGLE, BT.DATIVE) for b in m_bonds)
            ):
                int_val = atom.GetTotalNumHs() + sum(b.GetBondTypeAsDouble() for b in int_bonds)
                if abs(int_val - (usual - 1)) < 1e-6:
                    n_single = sum(1 for b in m_bonds if b.GetBondType() == BT.SINGLE)
                    if n_single != 1:
                        m_idxs = sorted(b.GetOtherAtomIdx(idx) for b in m_bonds)
                        for k_i, mi in enumerate(m_idxs):
                            edited.RemoveBond(idx, mi)
                            edited.AddBond(idx, mi, BT.SINGLE if k_i == 0 else BT.DATIVE)
                        changed = True
            continue

        # --- Single metal contact (len(m_bonds) == 1) ---
        mb = m_bonds[0]
        metal = mb.GetOtherAtom(atom)
        m_idx = metal.GetIdx()
        bt = mb.GetBondType()

        # Optional Molfile LM fixes (for raw ChemDraw/Molfile with_smiles/to_label)
        if apply_molfile_fixes and bt == BT.SINGLE and q == 0:
            nh = atom.GetTotalNumHs()
            # M1. [PH](R1)(R2)(R3)-[M] -> [P](R1)(R2)(R3)->[M]
            if sym == "P" and nh == 1 and len(int_bonds) == 3:
                if all(b.GetBondType() == BT.SINGLE and not is_metal(b.GetOtherAtom(atom)) for b in int_bonds):
                    atom.SetNoImplicit(True)
                    atom.SetNumExplicitHs(0)
                    edited.RemoveBond(idx, m_idx)
                    edited.AddBond(idx, m_idx, BT.DATIVE)
                    molfile_h_changed.add(idx)
                    changed = True
                    continue
            # M2. NHC [CH]1(NR)(NR)-[M] AND CAAC [CH]1(NR)(CR2_quat)-[M] -> [C]1->[M]
            if sym == "C" and nh == 1 and atom.IsInRing() and len(int_bonds) == 2:
                if all(b.GetBondType() == BT.SINGLE for b in int_bonds):
                    nb0, nb1 = int_bonds[0].GetOtherAtom(atom), int_bonds[1].GetOtherAtom(atom)
                    same_56_ring = any(
                        idx in r and nb0.GetIdx() in r and nb1.GetIdx() in r and len(r) in (5, 6)
                        for r in atom_rings
                    )
                    if same_56_ring:
                        ring_hets = [nb for nb in (nb0, nb1) if nb.GetSymbol() in {"N", "O", "S"} and nb.GetFormalCharge() == 0]
                        is_nhc_ch = len(ring_hets) == 2
                        is_caac_ch = False
                        if len(ring_hets) == 1 and ring_hets[0].GetSymbol() == "N":
                            other_nb = nb1 if ring_hets[0].GetIdx() == nb0.GetIdx() else nb0
                            if other_nb.GetSymbol() == "C" and other_nb.GetFormalCharge() == 0 and other_nb.GetDegree() == 4 and other_nb.GetTotalNumHs() == 0:
                                is_caac_ch = True
                        if is_nhc_ch or is_caac_ch:
                            atom.SetNoImplicit(True)
                            atom.SetNumExplicitHs(0)
                            edited.RemoveBond(idx, m_idx)
                            edited.AddBond(idx, m_idx, BT.DATIVE)
                            molfile_h_changed.add(idx)
                            changed = True
                            continue

        # Rule 1: Terminal CO and terminal isocyanide CNR
        if sym == "C" and atom.GetTotalNumHs() == 0 and len(int_bonds) == 1:
            ib = int_bonds[0]
            other = ib.GetOtherAtom(atom)
            osym = other.GetSymbol()
            oq = other.GetFormalCharge()
            ibt = ib.GetBondType()
            if osym == "O" and other.GetDegree() == 1 and other.GetTotalNumHs() == 0:
                is_canon_co = (bt == BT.DATIVE and mb.GetBeginAtomIdx() == idx and ibt == BT.TRIPLE and q == -1 and oq == 1)
                if not is_canon_co and (
                    (bt == BT.DOUBLE and ibt == BT.DOUBLE and q == 0 and oq == 0)
                    or (ibt == BT.TRIPLE and oq == 1 and q in (0, -1))
                ):
                    atom.SetFormalCharge(-1)
                    other.SetFormalCharge(1)
                    ib.SetBondType(BT.TRIPLE)
                    edited.RemoveBond(idx, m_idx)
                    edited.AddBond(idx, m_idx, BT.DATIVE)
                    changed = True
                    continue
            if osym == "N" and other.GetDegree() == 2 and other.GetTotalNumHs() == 0:
                r_nbs = [nb for nb in other.GetNeighbors() if nb.GetIdx() != idx]
                if len(r_nbs) == 1 and not is_metal(r_nbs[0]):
                    r_bond = edited.GetBondBetweenAtoms(other.GetIdx(), r_nbs[0].GetIdx())
                    is_canon_cnr = (bt == BT.DATIVE and mb.GetBeginAtomIdx() == idx and ibt == BT.TRIPLE and q == -1 and oq == 1)
                    if r_bond is not None and r_bond.GetBondType() == BT.SINGLE and not is_canon_cnr and (
                        (bt == BT.DOUBLE and ibt == BT.DOUBLE and q == 0 and oq == 0)
                        or (ibt == BT.TRIPLE and oq == 1 and q in (0, -1))
                    ):
                        atom.SetFormalCharge(-1)
                        other.SetFormalCharge(1)
                        ib.SetBondType(BT.TRIPLE)
                        edited.RemoveBond(idx, m_idx)
                        edited.AddBond(idx, m_idx, BT.DATIVE)
                        changed = True
                        continue

        # Rule 2: Cyclic singlet heteroatom-stabilized carbenes (NHC / CAAC / thiazolylidene)
        # v4 FIX: supports cyclometalated C,C-chelating NHC where `mb.IsInRing()` is True!
        if sym == "C" and atom.GetTotalNumHs() == 0 and atom.IsInRing() and len(int_bonds) == 2:
            nb0, nb1 = int_bonds[0].GetOtherAtom(atom), int_bonds[1].GetOtherAtom(atom)
            in_same_carbene_ring = any(
                idx in r and nb0.GetIdx() in r and nb1.GetIdx() in r and len(r) in (5, 6)
                for r in atom_rings
            )
            if in_same_carbene_ring:
                if q == 0 and bt == BT.DOUBLE:
                    has_ring_het = any(nb.GetSymbol() in RING_HETERO and nb.IsInRing() for nb in (nb0, nb1))
                    if has_ring_het:
                        if atom.GetIsAromatic():
                            try:
                                Chem.Kekulize(edited, clearAromaticFlags=True)
                            except Exception:
                                pass
                            atom = edited.GetAtomWithIdx(idx)
                            int_bonds = [b for b in atom.GetBonds() if not is_metal(b.GetOtherAtom(atom))]
                        int_sum = sum(b.GetBondTypeAsDouble() for b in int_bonds)
                        if not atom.GetIsAromatic() and abs(int_sum - 2.0) < 1e-6:
                            edited.RemoveBond(idx, m_idx)
                            edited.AddBond(idx, m_idx, BT.DATIVE)
                            atom.SetNoImplicit(True)
                            atom.SetNumExplicitHs(0)
                            changed = True
                            continue
                elif q == -1 and bt in (BT.DATIVE, BT.SINGLE):
                    pos_ring_hets = [
                        nb for nb in (nb0, nb1)
                        if nb.GetSymbol() in RING_HETERO and nb.IsInRing() and nb.GetFormalCharge() == 1
                    ]
                    if len(pos_ring_hets) == 1:
                        if atom.GetIsAromatic():
                            try:
                                Chem.Kekulize(edited, clearAromaticFlags=True)
                            except Exception:
                                pass
                            atom = edited.GetAtomWithIdx(idx)
                            int_bonds = [b for b in atom.GetBonds() if not is_metal(b.GetOtherAtom(atom))]
                        het = edited.GetAtomWithIdx(pos_ring_hets[0].GetIdx())
                        hb = edited.GetBondBetweenAtoms(idx, het.GetIdx())
                        int_sum = sum(b.GetBondTypeAsDouble() for b in int_bonds)
                        if not atom.GetIsAromatic() and hb is not None and hb.GetBondType() == BT.DOUBLE and abs(int_sum - 3.0) < 1e-6:
                            hb.SetBondType(BT.SINGLE)
                            het.SetFormalCharge(0)
                            atom.SetFormalCharge(0)
                            atom.SetNoImplicit(True)
                            atom.SetNumExplicitHs(0)
                            if bt == BT.SINGLE and metal.GetFormalCharge() >= 1:
                                metal.SetFormalCharge(metal.GetFormalCharge() - 1)
                            edited.RemoveBond(idx, m_idx)
                            edited.AddBond(idx, m_idx, BT.DATIVE)
                            changed = True
                            continue

        # Rule 3: Charge-separated terminal oxo/sulfido: [O-]-[M+q] -> O=[M+(q-1)]
        if sym in ("O", "S") and q == -1 and atom.GetTotalNumHs() == 0 and len(int_bonds) == 0:
            mq = metal.GetFormalCharge()
            if mq >= 1 and bt in (BT.SINGLE, BT.DATIVE):
                atom.SetFormalCharge(0)
                metal.SetFormalCharge(mq - 1)
                edited.RemoveBond(idx, m_idx)
                edited.AddBond(idx, m_idx, BT.DOUBLE)
                changed = True
                continue

        # Rule 3b: Zwitterionic 4-coordinate borate Z-ligands: [B-](R3)-[M+q] -> B(R3)->[M+(q-1)]
        if sym == "B" and q == -1 and not atom.GetIsAromatic():
            if all(b.GetBondType() in (BT.SINGLE, BT.DOUBLE, BT.TRIPLE) for b in int_bonds):
                int_val_b = atom.GetTotalNumHs() + sum(b.GetBondTypeAsDouble() for b in int_bonds)
                if abs(int_val_b - 3.0) < 1e-6 and bt in (BT.SINGLE, BT.DATIVE):
                    mq = metal.GetFormalCharge()
                    if mq >= 1:
                        atom.SetFormalCharge(0)
                        metal.SetFormalCharge(mq - 1)
                        edited.RemoveBond(idx, m_idx)
                        edited.AddBond(idx, m_idx, BT.DATIVE)
                        changed = True
                        continue
                    if mq == 0 and net_q < 0 and not has_cation_counterion:
                        atom.SetFormalCharge(0)
                        net_q += 1
                        edited.RemoveBond(idx, m_idx)
                        edited.AddBond(idx, m_idx, BT.DATIVE)
                        changed = True
                        continue

        # Rule 3c/3d: Zwitterionic OR uncompensated covalent [D+]-M -> neutral dative D->M
        # Covers [P+]-M (ru_1305699), [As+]-M, [n+]-M, [N+](=C)-M, [O+]-M, [S+]-M!
        usual = USUAL_VALENCE.get(sym)
        if sym in ("N", "P", "As", "O", "S") and q == 1 and bt == BT.SINGLE:
            has_neg_nb = any(b.GetOtherAtom(atom).GetFormalCharge() < 0 for b in int_bonds)
            if not has_neg_nb:
                int_sum = atom.GetTotalNumHs() + sum(b.GetBondTypeAsDouble() for b in int_bonds)
                val_ok = (usual is not None and abs(int_sum - usual) < 1e-6) or (
                    sym == "N" and atom.GetIsAromatic() and atom.GetTotalNumHs() == 0 and len(int_bonds) == 2
                )
                if val_ok:
                    mq = metal.GetFormalCharge()
                    if mq <= -1:
                        atom.SetFormalCharge(0)
                        metal.SetFormalCharge(mq + 1)
                        edited.RemoveBond(idx, m_idx)
                        edited.AddBond(idx, m_idx, BT.DATIVE)
                        changed = True
                        continue
                    if mq == 0 and net_q > 0 and not has_anion_counterion:
                        atom.SetFormalCharge(0)
                        net_q -= 1
                        edited.RemoveBond(idx, m_idx)
                        edited.AddBond(idx, m_idx, BT.DATIVE)
                        changed = True
                        continue

        # Rule 4a: Terminal sp cyanide `[C-]#N->M` and acetylide `RC#[C-]->M` -> covalent C-M (v4 NEW!)
        if sym == "C" and q == -1 and atom.GetTotalNumHs() == 0 and len(int_bonds) == 1:
            ib = int_bonds[0]
            other = ib.GetOtherAtom(atom)
            if ib.GetBondType() == BT.TRIPLE and other.GetFormalCharge() == 0:
                is_cyanide = (other.GetSymbol() == "N" and other.GetDegree() == 1 and other.GetTotalNumHs() == 0)
                is_acetylide = (other.GetSymbol() == "C" and other.GetDegree() <= 2)
                if is_cyanide or is_acetylide:
                    mq = metal.GetFormalCharge()
                    if mq >= 1 and bt in (BT.DATIVE, BT.SINGLE):
                        atom.SetFormalCharge(0)
                        metal.SetFormalCharge(mq - 1)
                        edited.RemoveBond(idx, m_idx)
                        edited.AddBond(idx, m_idx, BT.SINGLE)
                        changed = True
                        continue
                    if mq == 0 and bt == BT.DATIVE and net_q < 0 and not has_cation_counterion:
                        atom.SetFormalCharge(0)
                        net_q += 1
                        edited.RemoveBond(idx, m_idx)
                        edited.AddBond(idx, m_idx, BT.SINGLE)
                        changed = True
                        continue

        # Rule 4b: Anionic non-C X-donors ([D-]->M or [D-]-[M+q])
        if usual is not None and sym != "C" and not atom.GetIsAromatic() and q == -1:
            if all(b.GetBondType() in (BT.SINGLE, BT.DOUBLE, BT.TRIPLE) for b in int_bonds):
                has_pos_nb = any(b.GetOtherAtom(atom).GetFormalCharge() > 0 for b in int_bonds)
                int_val = atom.GetTotalNumHs() + sum(b.GetBondTypeAsDouble() for b in int_bonds)
                if not has_pos_nb and abs(int_val - (usual - 1)) < 1e-6:
                    mq = metal.GetFormalCharge()
                    if mq >= 1 and bt in (BT.DATIVE, BT.SINGLE):
                        atom.SetFormalCharge(0)
                        metal.SetFormalCharge(mq - 1)
                        edited.RemoveBond(idx, m_idx)
                        edited.AddBond(idx, m_idx, BT.SINGLE)
                        changed = True
                        continue
                    if mq == 0 and bt == BT.DATIVE and net_q < 0 and not has_cation_counterion:
                        atom.SetFormalCharge(0)
                        net_q += 1
                        edited.RemoveBond(idx, m_idx)
                        edited.AddBond(idx, m_idx, BT.SINGLE)
                        changed = True
                        continue

        # Rule 5: Neutral main-group donor single-vs-dative check
        if usual is not None and q == 0:
            if not atom.GetIsAromatic():
                if bt in (BT.DATIVE, BT.SINGLE) and not (bt == BT.DATIVE and mb.GetBeginAtomIdx() != idx):
                    if all(b.GetBondType() in (BT.SINGLE, BT.DOUBLE, BT.TRIPLE) for b in int_bonds):
                        int_val = atom.GetTotalNumHs() + sum(b.GetBondTypeAsDouble() for b in int_bonds)
                        wanted = {usual: BT.DATIVE, usual - 1: BT.SINGLE}.get(int(round(int_val)))
                        if abs(int_val - round(int_val)) < 1e-6 and wanted is not None and wanted != bt:
                            edited.RemoveBond(idx, m_idx)
                            edited.AddBond(idx, m_idx, wanted)
                            changed = True
                            continue
            elif sym == "N" and atom.GetTotalNumHs() == 0 and len(int_bonds) == 2 and bt == BT.SINGLE:
                # 6-membered pyridyl-type aromatic N (STRICTLY NOT in any 5-membered pyrrole/indole ring!) -> DATIVE
                in_6 = any(idx in r and len(r) == 6 for r in atom_rings)
                in_5 = any(idx in r and len(r) == 5 for r in atom_rings)
                if in_6 and not in_5:
                    edited.RemoveBond(idx, m_idx)
                    edited.AddBond(idx, m_idx, BT.DATIVE)
                    changed = True
                    continue

    # Rule 7: Option A charge balancing for all-dative anionic ligands (`Cp-`, `allyl-`, `Tp-`, `dmgH-`, ...)
    if enable_option_a:
        if _apply_option_a_charge_balance(edited):
            changed = True

    # Rule 8 (v4.1): Optional Green's CBC normalization for generic `*` ligands (`L*`/`NHC`/`Sol*` -> DATIVE, `X*`/`R*`/`Ar*` -> SINGLE)
    if normalize_markush_lx and back:
        if _normalize_markush_metal_lx(edited, back):
            changed = True

    if not changed and not canon_after:
        return raw, "unchanged"

    try:
        edited.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(edited)
        if any(
            (a.GetTotalNumHs(), a.GetIsotope()) != (b.GetTotalNumHs(), b.GetIsotope())
            for i, (a, b) in enumerate(zip(mol.GetAtoms(), edited.GetAtoms(), strict=True))
            if i not in molfile_h_changed
        ):
            return raw, "fallback"
        inter = decode_labels(Chem.MolToSmiles(edited, isomericSmiles=keep_stereo), back, keep_stereo=keep_stereo)
        if canon_after:
            candidate, error = canon_core(inter, keep_stereo=keep_stereo, deadline=deadline)
            if not candidate or error:
                return raw, "fallback"
        else:
            candidate = inter
    except (ValueError, RuntimeError):
        return raw, "fallback"

    return candidate, ("changed" if candidate != raw else "unchanged")


def sanitize_molfile_lm_bugs_v4(
    smiles: str,
    enable_option_a: bool = True,
    keep_stereo: bool = True,
) -> Tuple[str, str]:
    """Repair ChemDraw/Molfile solid-line L-M artifacts (`[PH]-M`, NHC/CAAC `[CH]-M`, `[P+/n+]-M`) + `repair_v4`."""
    return repair_v4(
        smiles,
        enable_option_a=enable_option_a,
        apply_molfile_fixes=True,
        keep_stereo=keep_stereo,
        canon_after=True,
    )


def canon_v3(
    smiles: Optional[str],
    enable_option_a: bool = True,
    keep_stereo: bool = True,
    apply_molfile_fixes: bool = False,
    normalize_markush_lx: bool = False,
    deadline: Optional[float] = None,
) -> Tuple[Optional[str], str]:
    """Top-level `CANON_VERSION = 3` canonicalizer (`repair_v4` + fixpoint aromatic-first `canonical_resonance`)."""
    if not smiles or not isinstance(smiles, str):
        return None, "empty"
    rep, status = repair_v4(
        smiles,
        enable_option_a=enable_option_a,
        apply_molfile_fixes=apply_molfile_fixes,
        keep_stereo=keep_stereo,
        canon_after=True,
        normalize_markush_lx=normalize_markush_lx,
        deadline=deadline,
    )
    if status == "unscorable":
        return None, "rdkit_parse_error"
    if status == "fallback":
        return canon_core(smiles, keep_stereo=keep_stereo, deadline=deadline)
    return rep, ""


def drawn_smiles_v4(smiles: Optional[str]) -> Optional[str]:
    """Formalism-invariant drawn graph (`DATIVE -> SINGLE`, zero metal/neighbor formal charges)."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    metals = {a.GetIdx() for a in mol.GetAtoms() if is_metal(a)}
    if not metals:
        return Chem.MolToSmiles(mol, isomericSmiles=False)
    back = encode_labels(mol)
    rw = Chem.RWMol(mol)
    for b in rw.GetBonds():
        if b.GetBondType() == BT.DATIVE:
            b.SetBondType(BT.SINGLE)
    for i in metals:
        a = rw.GetAtomWithIdx(i)
        a.SetFormalCharge(0)
        for nb in a.GetNeighbors():
            nb.SetFormalCharge(0)
    try:
        rw.UpdatePropertyCache(strict=False)
        smi = Chem.MolToSmiles(rw, isomericSmiles=False)
        return decode_labels(smi, back, keep_stereo=False)
    except Exception:
        return None


def strict_bad_metallo_reasons_v4(
    smi: str,
    allow_generic_star: bool = False,
    enable_option_a: bool = True,
) -> List[str]:
    """Physically grounded hard-drop filter for training data curation (preserves 100% of NHC/CAAC/Grubbs carbenes,
    porphyrins, and molecular siloxides; drops ~1.5% definite garbage + zero-C inorganics).
    """
    reasons: List[str] = []
    if not smi or not isinstance(smi, str):
        return ["empty"]
    core = smi.split(" |")[0].strip()
    m = Chem.MolFromSmiles(core)
    if m is None:
        return ["invalid_smiles"]
    if not allow_generic_star and "*" in core:
        reasons.append("unresolved_star")

    metals = [a for a in m.GetAtoms() if is_metal(a)]
    has_gen_m = False
    if allow_generic_star and "|$" in smi:
        labs = smi.split("|$", 1)[1].split("$|", 1)[0].split(";")
        has_gen_m = any(lb.strip() in {"M", "M1", "M2", "M'", "Ln", "An", "TM"} for lb in labs)
    if not metals and not has_gen_m:
        return ["no_metal"]

    carbons = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "C")
    stars = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0)
    if carbons == 0 and (not allow_generic_star or stars == 0):
        reasons.append("zero_carbon_inorganic")

    # Silica/alumina inorganic support ONLY when an actual Si-O-Si network or low-C Al-O-Al exists
    # (preserves valid molecular siloxides like Ti(OSiMe3)4!)
    for o in m.GetAtoms():
        if o.GetSymbol() == "O":
            nbs = list(o.GetNeighbors())
            has_m = any(is_metal(nb) for nb in nbs)
            if not has_m:
                continue
            si_nbs = [nb for nb in nbs if nb.GetSymbol() == "Si"]
            if si_nbs:
                has_si_o_si = any(
                    o2.GetSymbol() == "O" and o2.GetIdx() != o.GetIdx()
                    and any(s2.GetSymbol() == "Si" and s2.GetIdx() != si.GetIdx() for s2 in o2.GetNeighbors())
                    for si in si_nbs for o2 in si.GetNeighbors()
                )
                if has_si_o_si or carbons < 4:
                    reasons.append("hetero_support_M_O_Si_network")
                    break
            if any(nb.GetSymbol() == "Al" for nb in nbs) and len(nbs) >= 2 and carbons < 4:
                reasons.append("hetero_support_M_O_Al")
                break

    mom = sum(
        1
        for o in m.GetAtoms()
        if o.GetSymbol() in ("O", "S")
        and sum(1 for nb in o.GetNeighbors() if is_metal(nb)) >= 2
    )
    if len(metals) >= 2 and mom >= 2 and carbons < 3 * len(metals):
        reasons.append("inorganic_oxo_cluster")

    # Non-carbene non-metal radicals (FIX: allows NHC/CAAC/Grubbs/mu-C carbenes + nitroxides!)
    for a in m.GetAtoms():
        if a.GetAtomicNum() > 0 and a.GetSymbol() in NONMETALS and a.GetNumRadicalElectrons() > 0:
            if not is_coord_singlet_carbene(a) and not is_nitroxide_radical(a):
                reasons.append("noncarbene_radical")
                break

    # Non-metal -> non-metal broken dative bonds (e.g., n->[C] in 6.png)
    for b in m.GetBonds():
        if b.GetBondType() == BT.DATIVE:
            ea = b.GetEndAtom()
            if (not is_metal(ea)) and ea.GetAtomicNum() > 0 and ea.GetSymbol() not in (Z_ACCEPTORS | {"P", "S"}):
                reasons.append("nonmetal_to_nonmetal_dative")
                break

    # Pentavalent neutral [PH](R)4, hypervalent [SH], M=PR3, truncated bare M=P/M#P
    for a in m.GetAtoms():
        sym = a.GetSymbol()
        if sym == "P":
            if a.GetFormalCharge() == 0 and a.GetTotalNumHs() >= 1 and a.GetTotalValence() >= 5:
                reasons.append("pentavalent_PH")
            if a.GetDegree() == 4 and any(
                b.GetBondType() in (BT.DOUBLE, BT.TRIPLE) and is_metal(b.GetOtherAtom(a)) for b in a.GetBonds()
            ):
                reasons.append("M_double_PR3")
            if a.GetDegree() <= 2 and any(
                b.GetBondType() in (BT.DOUBLE, BT.TRIPLE) and is_metal(b.GetOtherAtom(a)) for b in a.GetBonds()
            ):
                reasons.append("truncated_M_P")
        elif sym == "S" and a.GetFormalCharge() == 0 and a.GetTotalNumHs() >= 1 and a.GetTotalValence() >= 4:
            reasons.append("hypervalent_SH")

    if re.search(r"\[C\]\(=O\)C\(=O\)C\(=O\)|C\(=O\)C\(=O\)C\(=O\)", core):
        reasons.append("fake_polyketone_carbonyl")

    frags = Chem.GetMolFrags(m, asMols=False)
    for ma in metals:
        sym = ma.GetSymbol()
        qm = ma.GetFormalCharge()
        cov = ma.GetTotalNumHs(includeNeighbors=False) + sum(
            b.GetBondTypeAsDouble()
            for b in ma.GetBonds()
            if b.GetBondType() != BT.DATIVE and not is_metal(b.GetOtherAtom(ma))
        )
        if cov > 8.0 or len(ma.GetBonds()) > 14:
            reasons.append("impossible_metal_valence")
        if ma.GetDegree() == 0 and sym not in ALKALI_ALKALINE:
            reasons.append("unbonded_transition_metal")
        if qm <= -2 and sym in LATE_METALS_NO_NEG2:
            reasons.append(f"negative_late_metal_{sym}{qm}")
        if qm >= 2 and cov >= 2 and sym in ("Zn", "Cd", "Hg", "Cu", "Ag"):
            reasons.append(f"double_counted_OS_{sym}")
        # Single-metal d-electron sanity check (after Option A would apply; skip N4 macrocycles)
        if len(metals) == 1 and sym in _TM_GROUP and not is_all_dative_n4_macrocycle_metal(m, ma):
            os_val = qm + cov
            d_val = _TM_GROUP[sym] - os_val
            # Allow d<0 only if there's an adjacent positive ammonium/zwitterion adduct (e.g. MTO*phenolate-NH+)
            has_zwit_pos = any(a.GetFormalCharge() > 0 and a.GetSymbol() == "N" for a in m.GetAtoms())
            if d_val < -1e-6 and not has_zwit_pos:
                reasons.append(f"d_electron_lt0_{sym}")
            elif d_val > 10.0 + 1e-6 and len(frags) == 1:
                # Skip single-metal neutral d11/d12 only when likely bracketless cation (e.g. [Cu(phen)]+)
                if not (sym in ("Cu", "Ag", "Au") and qm == 0 and cov == 0 and ma.GetDegree() >= 2):
                    reasons.append(f"d_electron_gt10_{sym}")

    return sorted(set(reasons))


def canonical_equiv_key(
    smi: str,
    is_mk: bool = False,
    is_met: bool = False,
    keep_stereo: bool = True,
    enable_option_a: bool = True,
    normalize_markush_lx: bool = False,
) -> Optional[str]:
    """Unified equivalence key used by `Marginal MAP`, `DPOP` mining, and evaluation.

    Crucially handles `is_mk and is_met` via `repair_v4` + `canonical_resonance` with `LABEL_ISO` preservation!
    """
    if not smi:
        return None
    if is_met and not _has_cx_m_extension(smi):
        c_out, err = canon_v3(
            smi, enable_option_a=enable_option_a, keep_stereo=keep_stereo, normalize_markush_lx=normalize_markush_lx
        )
        if c_out and not err:
            return c_out
    if is_mk:
        # Delegate `m:` positional ring variation or non-metal Markush to beta_esmiles
        from .beta_esmiles import canonical_markush_signature  # noqa: PLC0415

        return canonical_markush_signature(smi, keep_stereo=keep_stereo)
    mol = Chem.MolFromSmiles(smi.split(" |")[0])
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=keep_stereo)
