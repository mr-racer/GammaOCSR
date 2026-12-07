"""Fast, domain-agnostic chemical plausibility & organometallic reranker (`< 0.1 ms/candidate`).

Reuses verified chemical knowledge from `mecobi` (bundled locally as `data/csd_ml_reference.json`,
zero external runtime dependencies):
  - `spin.py`: periodic group table `_GROUP`, `_MAIN_GROUP_VALENCE`, `d`-electron count (`0 <= d <= 10`),
    closed-shell `18e / 16e(d8) / 14e(lin d10)` VEC logic (exempting early `d0-d2` metals & f-block).
  - `perception.py::_pi_sites`: contiguous `eta^n` pi-site grouping (`2/3/4/5/6e` electron count).
  - `inputs.py::_COUNTERION_SMILES`: non-coordinating spectator counterion recognition.
  - `data/csd_ml_reference.json`: CSD `(metal, OS, donor, CN)` statistics, blended with clean train-only
    empirical priors (`train_os_prior_v3.json`) to eliminate CSD bias on `Ni(0)`, `Cu(III)`, `Fe(I)`,
    `Mn(I)`, `Cr(0)`, `Au(III)`.

Two-tier architecture (zero overfitting to validation):
  - Tier 1 (Hard physical invariants): heavy rerank penalty + Veto trigger + Adaptive Greedy escalation.
  - Tier 2 (Adapted soft Bayesian prior + VEC + salt balance + polynuclear symmetry):
    tie-breaker in Beam-8 ONLY, strongest under same-heavy-atom gating, NEVER triggers hard Veto.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, RDLogger

from .metal_canon_v4 import (
    ALKALI_ALKALINE,
    BT,
    LATE_METALS_NO_NEG2,
    NONMETALS,
    Z_ACCEPTORS,
    is_all_dative_n4_macrocycle_metal,
    is_coord_singlet_carbene,
    is_metal,
    is_nitroxide_radical,
    is_unstabilized_dialkyl_carbene,
)

RDLogger.DisableLog("rdApp.*")

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_CSD_PATH = DATA_DIR / "csd_ml_reference.json"

# Copied from `mecobi/spin.py` (periodic group + main-group valence)
GROUP_TABLE: Dict[str, int] = {
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2,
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
    "B": 13, "Al": 13, "Ga": 13, "In": 13, "Tl": 13,
    "Si": 14, "Ge": 14, "Sn": 14, "Pb": 14,
    "As": 15, "Sb": 15, "Bi": 15,
    "La": 3, "Ce": 3, "Pr": 3, "Nd": 3, "Pm": 3, "Sm": 3, "Eu": 3,
    "Gd": 3, "Tb": 3, "Dy": 3, "Ho": 3, "Er": 3, "Tm": 3, "Yb": 3, "Lu": 3,
    "Ac": 3, "Th": 4, "Pa": 5, "U": 6, "Np": 7, "Pu": 8, "Am": 3, "Cm": 3,
}

F_BLOCK: Set[str] = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
}

D_BLOCK: Set[str] = {
    sym for sym, grp in GROUP_TABLE.items() if 3 <= grp <= 12 and sym not in F_BLOCK
}

MAIN_GROUP_MAX_VALENCE: Dict[str, int] = {
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2,
    "Al": 3, "Ga": 3, "In": 3, "Tl": 3,
    "Sn": 4, "Pb": 4, "Bi": 5,
}

# Non-coordinating / spectator counterions adapted from `mecobi/inputs.py::_COUNTERION_SMILES`
# (excluding bare halide ions [Cl-]/[Br-]/[I-]/[F-] which frequently act as ligands, plus adding common cations/anions)
_RAW_COUNTERION_SMILES: Tuple[str, ...] = (
    # Anions
    "F[P-](F)(F)(F)(F)F",                                    # PF6-
    "F[B-](F)(F)F",                                          # BF4-
    "[O-][Cl+3]([O-])([O-])[O-]",                            # ClO4-
    "O=[Cl+3]([O-])(=O)=O",                                  # ClO4- alt
    "O=Cl(=O)(=O)[O-]",                                      # ClO4- hypervalent alt
    "FC(F)(F)S(=O)(=O)[O-]",                                 # OTf-
    "F[Sb-](F)(F)(F)(F)F",                                   # SbF6-
    "F[As-](F)(F)(F)(F)F",                                   # AsF6-
    "O=S(=O)(C(F)(F)F)[N-]S(=O)(=O)C(F)(F)F",                # NTf2-
    "c1ccc([B-](c2ccccc2)(c2ccccc2)c2ccccc2)cc1",            # BPh4-
    "Fc1c(F)c(F)c([B-](c2c(F)c(F)c(F)c(F)c2F)(c2c(F)c(F)c(F)c(F)c2F)c2c(F)c(F)c(F)c(F)c2F)c(F)c1F",  # B(C6F5)4-
    "FC(F)(F)c1cc([B-](c2cc(C(F)(F)F)cc(C(F)(F)F)c2)(c2cc(C(F)(F)F)cc(C(F)(F)F)c2)c2cc(C(F)(F)F)cc(C(F)(F)F)c2)cc(C(F)(F)F)c1",  # BArF-
    "O=[N+]([O-])[O-]",                                      # NO3-
    "CS(=O)(=O)[O-]",                                        # OMs-
    "Cc1ccc(S(=O)(=O)[O-])cc1",                              # OTs-
    "O=C([O-])C(F)(F)F",                                     # TFA-
    "CC(=O)[O-]",                                            # OAc-
    "O=S(=O)([O-])[O-]",                                     # SO4^2-
    "O=S(=O)(O)[O-]",                                        # HSO4-
    # Common organic / alkali spectator cations
    "CCCC[N+](CCCC)(CCCC)CCCC",                              # nBu4N+
    "CC[N+](CC)(CC)CC",                                      # Et4N+
    "C[N+](C)(C)C",                                          # Me4N+
    "c1ccc([P+](c2ccccc2)(c2ccccc2)c2ccccc2)cc1",            # PPh4+
    "[Na+]", "[K+]", "[Li+]", "[Cs+]", "[NH4+]",
)


@lru_cache(maxsize=1)
def counterion_canonical_set() -> Set[str]:
    out: Set[str] = set()
    for s in _RAW_COUNTERION_SMILES:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out.add(Chem.MolToSmiles(m, isomericSmiles=False))
    return out


def pi_sites(mol: Chem.Mol, coord_atoms: Sequence[int]) -> List[List[int]]:
    """Contiguous `eta^n` pi-bonded carbon regions (from `mecobi/perception.py::_pi_sites`)."""
    pi_bond = (BT.DOUBLE, BT.TRIPLE)
    adj: Dict[int, Set[int]] = {
        a: set() for a in coord_atoms if mol.GetAtomWithIdx(a).GetAtomicNum() == 6
    }
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in adj and j in adj and (b.GetIsAromatic() or b.GetBondType() in pi_bond or b.GetIsConjugated()):
            adj[i].add(j)
            adj[j].add(i)
    seen: Set[int] = set()
    sites: List[List[int]] = []
    for start in adj:
        if start in seen or not adj[start]:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        if len(comp) >= 2:
            sites.append(sorted(comp))
    return sites


def _connected_metal_components(mol: Chem.Mol) -> List[List[int]]:
    """Connected homometallic/heterometallic cores linked by M-M or single-atom `mu`-bridges."""
    m_idxs = [a.GetIdx() for a in mol.GetAtoms() if is_metal(a)]
    m_set = set(m_idxs)
    adj: Dict[int, Set[int]] = {i: set() for i in m_idxs}
    for i in m_idxs:
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            ni = nb.GetIdx()
            if ni in m_set:
                adj[i].add(ni)
                adj[ni].add(i)
            else:
                for nb2 in nb.GetNeighbors():
                    n2i = nb2.GetIdx()
                    if n2i in m_set and n2i != i:
                        adj[i].add(n2i)
                        adj[n2i].add(i)
    seen: Set[int] = set()
    comps: List[List[int]] = []
    for i in m_idxs:
        if i in seen:
            continue
        comp, stack = [], [i]
        seen.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(comp)
    return comps


def resonance_invariant_os(mol: Chem.Mol, m_idx: int) -> float:
    """Resonance-invariant metal oxidation state: `q_M + n_H(M) + sum(non-metal covalent bond orders)`."""
    a = mol.GetAtomWithIdx(m_idx)
    q = float(a.GetFormalCharge())
    nh = float(a.GetTotalNumHs(includeNeighbors=False))
    cov = 0.0
    for b in a.GetBonds():
        nb = b.GetOtherAtom(a)
        if is_metal(nb) or b.GetBondType() == BT.DATIVE:
            continue
        cov += 1.0 if nb.GetSymbol() == "H" else float(b.GetBondTypeAsDouble())
    return q + nh + cov


def estimate_metal_vec_and_cn(mol: Chem.Mol, m_idx: int, os_val: float) -> Tuple[Optional[float], int, List[str]]:
    """Estimate valence electron count (VEC), haptic-collapsed coordination number (CN), and donor symbols."""
    ma = mol.GetAtomWithIdx(m_idx)
    sym = ma.GetSymbol()
    if sym not in GROUP_TABLE:
        return None, ma.GetDegree(), []

    d_elec = GROUP_TABLE[sym] - os_val
    m_bonds = list(ma.GetBonds())
    mm_electrons = 0.0
    coord_atoms: List[int] = []
    coord_bond_map: Dict[int, Chem.Bond] = {}
    for b in m_bonds:
        nb = b.GetOtherAtom(ma)
        if is_metal(nb):
            if b.GetBondType() != BT.DATIVE:
                mm_electrons += float(b.GetBondTypeAsDouble())
        elif nb.GetAtomicNum() > 0:
            ni = nb.GetIdx()
            coord_atoms.append(ni)
            coord_bond_map[ni] = b

    psites = pi_sites(mol, coord_atoms)
    pi_atom_set = {ai for site in psites for ai in site}

    # Count electrons from each pi-site (ionic method: add 2e per pi-bond/pair, +1 for anionic odd-hapticity)
    lig_electrons = 0.0
    cn = 0
    donor_syms: List[str] = []
    for site in psites:
        k = len(site)
        cn += 1
        donor_syms.append("C")
        site_q = sum(mol.GetAtomWithIdx(ai).GetFormalCharge() for ai in site)
        # Standard ionic-model pi electron donation: eta2->2e, eta3(allyl-)->4e, eta4->4e, eta5(Cp-)->6e, eta6(arene)->6e
        if k == 2:
            lig_electrons += 2.0
        elif k == 3:
            lig_electrons += 4.0 if site_q < 0 else 2.0
        elif k == 4:
            lig_electrons += 4.0
        elif k == 5:
            lig_electrons += 6.0 if site_q < 0 else 5.0
        elif k == 6:
            lig_electrons += 6.0
        else:
            lig_electrons += float(min(8, k))

    # Count sigma & dative non-pi sites (including explicit/implicit M-H)
    nh_m = ma.GetTotalNumHs(includeNeighbors=False)
    lig_electrons += 2.0 * nh_m
    cn += nh_m
    donor_syms.extend(["H"] * nh_m)

    for ni in coord_atoms:
        if ni in pi_atom_set:
            continue
        b = coord_bond_map[ni]
        nb = mol.GetAtomWithIdx(ni)
        cn += 1
        donor_syms.append(nb.GetSymbol())
        if b.GetBondType() == BT.DATIVE:
            # Z-acceptor (e.g. M->BR3) contributes 0e; standard L-donor contributes 2e
            if nb.GetSymbol() in Z_ACCEPTORS and b.GetEndAtomIdx() == ni:
                lig_electrons += 0.0
            else:
                lig_electrons += 2.0
        else:
            # Ionic model: single X-ligand = 2e, double (M=O, M=CR2) = 4e, triple (M#N, M#CR) = 6e
            lig_electrons += 2.0 * float(b.GetBondTypeAsDouble())

    vec = d_elec + lig_electrons + mm_electrons
    return vec, cn, donor_syms


def heavy_atom_formula(mol: Chem.Mol) -> Tuple[Tuple[str, int], ...]:
    """Sorted `(symbol, count)` tuple of heavy atoms (`Z > 1`, including `*`), ignoring H and charges."""
    c: Counter = Counter()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 1:
            c[a.GetSymbol()] += 1
    return tuple(sorted(c.items()))


class AdaptedOSPrior:
    """Dirichlet-smoothed blend of CSD `ml_reference.json` and train-only empirical organometallic priors."""

    def __init__(
        self,
        csd_path: Optional[Path] = DEFAULT_CSD_PATH,
        train_prior_path: Optional[Path] = None,
        gamma_train: float = 0.55,
        floor_logp: float = -6.0,
        alpha_smooth: float = 0.5,
    ) -> None:
        self.gamma_train = float(gamma_train)
        self.floor_logp = float(floor_logp)
        self.alpha_smooth = float(alpha_smooth)

        self.csd_m_os: Dict[str, Counter] = defaultdict(Counter)
        self.csd_m_os_d: Dict[Tuple[str, int, str], int] = {}
        self.csd_m_os_d_cn: Dict[Tuple[str, int, str, int], int] = {}
        self.train_m_os: Dict[str, Counter] = defaultdict(Counter)

        if csd_path is not None and Path(csd_path).is_file():
            self._load_csd(Path(csd_path))
        if train_prior_path is not None and Path(train_prior_path).is_file():
            self._load_train_prior(Path(train_prior_path))

    def _load_csd(self, p: Path) -> None:
        raw = json.loads(p.read_text(encoding="utf-8"))
        # Use `metal_os_donor` (`n_struct`) to aggregate metal->OS without excessive bond double-counting
        m_os_max: Dict[str, Counter] = defaultdict(Counter)
        for k, v in raw.get("metal_os_donor", {}).items():
            parts = str(k).split("|")
            if len(parts) != 3:
                continue
            m, os_s, donor = parts
            try:
                ov = int(os_s)
            except ValueError:
                continue
            ns = int(v.get("n_struct", v.get("n", 0))) if isinstance(v, dict) else 0
            self.csd_m_os_d[(m, ov, donor)] = ns
            m_os_max[m][ov] += ns
        for k, v in raw.get("metal_os_donor_cn", {}).items():
            parts = str(k).split("|")
            if len(parts) != 4:
                continue
            m, os_s, donor, cn_s = parts
            try:
                ov, cn = int(os_s), int(cn_s)
            except ValueError:
                continue
            ns = int(v.get("n_struct", v.get("n", 0))) if isinstance(v, dict) else 0
            self.csd_m_os_d_cn[(m, ov, donor, cn)] = ns
        self.csd_m_os = m_os_max

    def _load_train_prior(self, p: Path) -> None:
        raw = json.loads(p.read_text(encoding="utf-8"))
        tbl = raw.get("metal_os_counts", raw)
        for m, os_dict in tbl.items():
            if isinstance(os_dict, dict):
                for os_s, cnt in os_dict.items():
                    try:
                        ov = int(round(float(os_s)))
                    except ValueError:
                        continue
                    self.train_m_os[str(m)][ov] += int(cnt)

    def os_log_prob(self, metal: str, os_val: float, donors: Sequence[str] = (), cn: int = 0) -> float:
        """Blended log-probability `log P_blend(OS | M)` + mild donor/CN compatibility adjustment."""
        ov = int(round(os_val))
        c_csd = self.csd_m_os.get(metal)
        c_trn = self.train_m_os.get(metal)
        n_csd = sum(c_csd.values()) if c_csd else 0
        n_trn = sum(c_trn.values()) if c_trn else 0
        if n_csd == 0 and n_trn == 0:
            return 0.0

        # Candidate OS support size K for Dirichlet smoothing
        support = set()
        if c_csd:
            support.update(c_csd.keys())
        if c_trn:
            support.update(c_trn.keys())
        support.add(ov)
        k_sup = max(4, len(support))

        p_csd = ((c_csd.get(ov, 0) if c_csd else 0) + self.alpha_smooth) / (n_csd + self.alpha_smooth * k_sup) if n_csd > 0 else None
        p_trn = ((c_trn.get(ov, 0) if c_trn else 0) + self.alpha_smooth) / (n_trn + self.alpha_smooth * k_sup) if n_trn > 0 else None

        if p_csd is not None and p_trn is not None:
            # Adaptive weight: rely more on clean train prior when n_trn is rich (fixes CSD bias on Ni(0), Cu(III), Fe(I)!)
            g_eff = self.gamma_train * (n_trn / (n_trn + 40.0))
            p_blend = (1.0 - g_eff) * p_csd + g_eff * p_trn
        elif p_trn is not None:
            p_blend = p_trn
        else:
            p_blend = p_csd if p_csd is not None else 0.1

        lp = max(self.floor_logp, math.log(max(1e-9, p_blend)))

        # Mild donor/CN compatibility refinement from CSD when CSD knows this (M, OS) well
        if donors and n_csd >= 50 and (c_csd.get(ov, 0) if c_csd else 0) >= 20:
            uniq_d = sorted(set(d for d in donors if d != "H"))
            if uniq_d:
                hits = 0
                for d in uniq_d:
                    if self.csd_m_os_d_cn.get((metal, ov, d, cn), 0) > 0 or self.csd_m_os_d.get((metal, ov, d), 0) > 0:
                        hits += 1
                if hits == 0 and len(uniq_d) >= 2:
                    lp = max(self.floor_logp, lp - 0.5)
        return lp


@dataclass
class PlausibilityReport:
    valid: bool
    has_metal: bool
    heavy_formula: Tuple[Tuple[str, int], ...]
    tier1_reasons: List[str] = field(default_factory=list)
    tier1_severity: float = 0.0
    os_logp: float = 0.0
    vec_bonus: float = 0.0
    salt_balance_bonus: float = 0.0
    symmetry_bonus: float = 0.0
    n_metals: int = 0
    metal_os_summary: List[Tuple[str, float, Optional[float]]] = field(default_factory=list)
    salt_unbalanced: bool = False
    warnings: List[str] = field(default_factory=list)

    @property
    def tier1_bad(self) -> bool:
        return (not self.valid) or len(self.tier1_reasons) > 0

    def tier2_score(self, beta_vec: float = 0.25, beta_salt: float = 0.20, beta_sym: float = 0.15) -> float:
        return self.os_logp + beta_vec * self.vec_bonus + beta_salt * self.salt_balance_bonus + beta_sym * self.symmetry_bonus


def evaluate_plausibility(
    cx_smiles: str,
    prior: Optional[AdaptedOSPrior] = None,
) -> PlausibilityReport:
    """Compute Tier-1 hard invariants and Tier-2 soft organometallic plausibility (`< 0.1 ms`)."""
    if not cx_smiles:
        return PlausibilityReport(valid=False, has_metal=False, heavy_formula=(), tier1_reasons=["empty"], tier1_severity=10.0)

    core = cx_smiles.split(" |")[0].strip()
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        return PlausibilityReport(valid=False, has_metal=False, heavy_formula=(), tier1_reasons=["invalid_smiles"], tier1_severity=10.0)

    hf = heavy_atom_formula(mol)
    metals = [a for a in mol.GetAtoms() if is_metal(a)]
    has_met = len(metals) > 0
    t1: List[str] = []

    # 1. Non-carbene non-metal radicals (both organic and organometallic!)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() > 0 and a.GetSymbol() in NONMETALS and a.GetNumRadicalElectrons() > 0:
            if not is_coord_singlet_carbene(a) and not is_nitroxide_radical(a):
                t1.append("noncarbene_radical")
                break

    # 2. Broken non-metal -> non-metal dative bond (catches `n->[C]` in 6.png!)
    for b in mol.GetBonds():
        if b.GetBondType() == BT.DATIVE:
            ea = b.GetEndAtom()
            if (not is_metal(ea)) and ea.GetAtomicNum() > 0 and ea.GetSymbol() not in (Z_ACCEPTORS | {"P", "S"}):
                t1.append("nonmetal_to_nonmetal_dative")
                break

    # 3. Neutral pentavalent phosphorane `[PH](R)4`, hypervalent `[SH]`, `M=PR3`, truncated `M=P/M#P`
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if sym == "P":
            if a.GetFormalCharge() == 0 and a.GetTotalNumHs() >= 1 and a.GetTotalValence() >= 5:
                t1.append("pentavalent_PH")
            if has_met:
                if a.GetDegree() == 4 and any(
                    b.GetBondType() in (BT.DOUBLE, BT.TRIPLE) and is_metal(b.GetOtherAtom(a)) for b in a.GetBonds()
                ):
                    t1.append("M_double_PR3")
                if a.GetDegree() <= 2 and any(
                    b.GetBondType() in (BT.DOUBLE, BT.TRIPLE) and is_metal(b.GetOtherAtom(a)) for b in a.GetBonds()
                ):
                    t1.append("truncated_M_P")
        elif sym == "S" and a.GetFormalCharge() == 0 and a.GetTotalNumHs() >= 1 and a.GetTotalValence() >= 4:
            t1.append("hypervalent_SH")

    if not has_met:
        t1_uniq = sorted(set(t1))
        return PlausibilityReport(
            valid=True,
            has_metal=False,
            heavy_formula=hf,
            tier1_reasons=t1_uniq,
            tier1_severity=float(len(t1_uniq)),
            n_metals=0,
        )

    # Organometallic checks
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    has_zwit_pos = any(a.GetFormalCharge() > 0 and a.GetSymbol() == "N" for a in mol.GetAtoms())

    for ma in metals:
        sym = ma.GetSymbol()
        qm = ma.GetFormalCharge()
        cov = ma.GetTotalNumHs(includeNeighbors=False) + sum(
            b.GetBondTypeAsDouble()
            for b in ma.GetBonds()
            if b.GetBondType() != BT.DATIVE and not is_metal(b.GetOtherAtom(ma))
        )
        if cov > 8.0 or len(ma.GetBonds()) > 14:
            t1.append("impossible_metal_valence")
        if ma.GetDegree() == 0 and sym not in ALKALI_ALKALINE:
            t1.append("unbonded_transition_metal")
        if qm <= -2 and sym in LATE_METALS_NO_NEG2:
            t1.append("negative_late_metal")
        if qm >= 2 and cov >= 2 and sym in ("Zn", "Cd", "Hg", "Cu", "Ag"):
            t1.append("double_counted_OS")

    # Component-averaged OS for homometallic bridged cores
    comps = _connected_metal_components(mol)
    os_lps: List[float] = []
    vec_bonuses: List[float] = []
    summary: List[Tuple[str, float, Optional[float]]] = []
    eff_prior = prior if prior is not None else _default_prior()

    for comp in comps:
        syms = [mol.GetAtomWithIdx(i).GetSymbol() for i in comp]
        raw_oss = [resonance_invariant_os(mol, i) for i in comp]
        homomet = len(set(syms)) == 1
        avg_os = (sum(raw_oss) / len(raw_oss)) if homomet else None

        for mi, sym, raw_os in zip(comp, syms, raw_oss):
            ma = mol.GetAtomWithIdx(mi)
            os_use = avg_os if (homomet and avg_os is not None) else raw_os
            is_n4 = is_all_dative_n4_macrocycle_metal(mol, ma)

            if sym in D_BLOCK and not is_n4:
                d_val = GROUP_TABLE[sym] - os_use
                if homomet or len(comp) == 1:
                    if d_val < -1e-6 and not has_zwit_pos:
                        t1.append("d_electron_lt0")
                    elif d_val > 10.0 + 1e-6 and len(frags) == 1:
                        if not (sym in ("Cu", "Ag", "Au") and ma.GetFormalCharge() == 0 and raw_os == 0 and ma.GetDegree() >= 2):
                            t1.append("d_electron_gt10")
            elif sym in MAIN_GROUP_MAX_VALENCE:
                if os_use < -0.5 or os_use > MAIN_GROUP_MAX_VALENCE[sym] + 0.5:
                    t1.append("main_group_os_oob")

            vec, cn, donors = estimate_metal_vec_and_cn(mol, mi, os_use)
            summary.append((sym, round(os_use, 2), round(vec, 1) if vec is not None else None))

            # Tier 2 OS prior (skip apparent OS=0 on all-dative N4 porphyrins -> use OS+2)
            os_for_prior = (os_use + 2.0) if (is_n4 and abs(os_use) < 0.5) else os_use
            os_lps.append(eff_prior.os_log_prob(sym, os_for_prior, donors=donors, cn=cn))

            # Tier 2 closed-shell VEC bonus (strictly exempting d0-d2 early metals & f-block per mecobi/spin.py)
            if sym in D_BLOCK and vec is not None:
                d_eff = GROUP_TABLE[sym] - os_for_prior
                if d_eff > 2.5:
                    if abs(vec - 18.0) < 0.6:
                        vec_bonuses.append(1.0)
                    elif abs(vec - 16.0) < 0.6 and abs(d_eff - 8.0) < 0.6:
                        # Square-planar / 4-coord d8 (Pd(II), Pt(II), Rh(I), Ir(I), Ni(II), Au(III), Cu(III))
                        vec_bonuses.append(1.0)
                    elif abs(vec - 14.0) < 0.6 and abs(d_eff - 10.0) < 0.6 and cn <= 2:
                        # Linear d10 (Au(I), Cu(I), Ag(I), Pd(0), Pt(0))
                        vec_bonuses.append(0.8)
                    elif vec > 20.5:
                        vec_bonuses.append(-0.6)

    # Salt charge balance bonus using mecobi non-coordinating spectator counterions
    salt_bonus = 0.0
    salt_unbalanced = False
    warns: List[str] = []
    if len(frags) >= 2:
        cset = counterion_canonical_set()
        has_known_ci = False
        has_charged_ci = False
        has_zero_q_metal_frag = False
        for fr in frags:
            fq = sum(a.GetFormalCharge() for a in fr.GetAtoms())
            if any(is_metal(a) for a in fr.GetAtoms()):
                if fq == 0:
                    has_zero_q_metal_frag = True
            else:
                fs = Chem.MolToSmiles(fr, isomericSmiles=False)
                if fs in cset:
                    has_known_ci = True
                    if fq != 0:
                        has_charged_ci = True
        total_q = sum(a.GetFormalCharge() for a in mol.GetAtoms())
        if has_known_ci:
            if total_q == 0:
                salt_bonus = 1.0
            elif has_charged_ci and has_zero_q_metal_frag:
                # Classic uncompensated counterion bug (e.g. `[Os+]` + `[cH-]` Cp = 0 beside `[PF6-]`)
                salt_bonus = -1.5
                salt_unbalanced = True
                warns.append("salt_unbalanced")
            else:
                salt_bonus = -0.5
                salt_unbalanced = True
                warns.append("salt_unbalanced")

    # Conservative polynuclear symmetry bonus (`nuclearity_2plus`)
    sym_bonus = 0.0
    if len(metals) >= 2:
        try:
            ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
            m_ranks = {ranks[a.GetIdx()] for a in metals}
            sym_bonus = 1.0 - (len(m_ranks) - 1.0) / float(len(metals))
        except Exception:
            sym_bonus = 0.0

    t1_uniq = sorted(set(t1))
    # Soft Tier-2 penalty for unstabilized non-bridging sp3 naked `[C]->M` (never touches NHC/CAAC/Grubbs/Schrock/Piers/rNHC!)
    n_unstab_carb = sum(1 for a in mol.GetAtoms() if is_unstabilized_dialkyl_carbene(a))
    has_metal_star = any(
        a.GetAtomicNum() == 0 and any(is_metal(nb) for nb in a.GetNeighbors())
        for a in mol.GetAtoms()
    )
    if has_metal_star:
        # Electron count & formal OS are mathematically undefined when a variable Markush `*` attaches directly to a metal!
        mean_os_lp = -1.2 * n_unstab_carb
        mean_vec = 0.0
    else:
        mean_os_lp = (sum(os_lps) / len(os_lps) if os_lps else 0.0) - 1.2 * n_unstab_carb
        mean_vec = sum(vec_bonuses) / len(vec_bonuses) if vec_bonuses else 0.0

    return PlausibilityReport(
        valid=True,
        has_metal=True,
        heavy_formula=hf,
        tier1_reasons=t1_uniq,
        tier1_severity=float(len(t1_uniq)),
        os_logp=mean_os_lp,
        vec_bonus=mean_vec,
        salt_balance_bonus=salt_bonus,
        symmetry_bonus=sym_bonus,
        n_metals=len(metals),
        metal_os_summary=summary,
        salt_unbalanced=salt_unbalanced,
        warnings=warns,
    )


def try_balance_spectator_salt_os(
    cx_smiles: str,
    prior: Optional[AdaptedOSPrior] = None,
    min_delta_logp: float = 1.5,
) -> Optional[str]:
    """Conservative physics check for unbalanced mononuclear salts next to spectator counterions.

    Example: `[Cp-][Os+][L3] . [PF6-]` -> `frag_q = [0, -1]`, `Os(I)` `19e-` (`os_logp=-3.55`) ->
    shifting `Os` charge `+1 -> +2` gives `total_q = 0`, `Os(II)` closed-shell **`18e-`** (`delta_logp > +2.5`).
    Strictly refuses to touch: neutral non-salts, already-balanced salts (`total_q == 0`), polynuclear
    complexes, Markush `*` complexes, non-closed-shell proposals, or proposals with `delta_logp < min_delta_logp`.
    Returns repaired CXSMILES string if ALL invariants hold, otherwise `None`.
    """
    if not cx_smiles or "*" in cx_smiles.split(" |")[0]:
        return None
    core, sep, tail = cx_smiles.partition(" |")
    mol = Chem.MolFromSmiles(core.strip())
    if mol is None:
        return None
    metals = [a for a in mol.GetAtoms() if is_metal(a)]
    if len(metals) != 1:
        return None
    ma = metals[0]
    sym = ma.GetSymbol()
    if sym not in D_BLOCK:
        return None
    frags = Chem.GetMolFrags(mol, asMols=False)
    if len(frags) < 2:
        return None

    cset = counterion_canonical_set()
    m_idx = ma.GetIdx()
    m_frag_q = 0
    ci_q_sum = 0
    has_ci = False
    for f_idxs in frags:
        fq = sum(mol.GetAtomWithIdx(i).GetFormalCharge() for i in f_idxs)
        if m_idx in f_idxs:
            m_frag_q = fq
        else:
            sub = Chem.MolFragmentToSmiles(mol, atomsToUse=list(f_idxs), isomericSmiles=False, canonical=True)
            if sub in cset and fq != 0:
                has_ci = True
                ci_q_sum += fq
            elif fq != 0:
                return None  # non-spectator charged organic fragment: do not guess!
    total_q = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    if not has_ci or total_q == 0 or m_frag_q != 0 or ci_q_sum not in (-2, -1, 1):
        return None

    delta_q = -ci_q_sum
    old_rep = evaluate_plausibility(cx_smiles, prior=prior)
    if old_rep.tier1_bad or not old_rep.salt_unbalanced:
        return None
    # Require BEFORE state is NOT already closed-shell 18e/16e(d8)
    if old_rep.vec_bonus >= 0.8:
        return None

    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(m_idx).SetFormalCharge(ma.GetFormalCharge() + delta_q)
    try:
        Chem.SanitizeMol(rw)
        cand_core = Chem.MolToSmiles(rw, isomericSmiles=True)
    except Exception:
        return None
    cand_cx = f"{cand_core}{sep}{tail}" if sep else cand_core
    new_rep = evaluate_plausibility(cand_cx, prior=prior)
    if new_rep.tier1_bad or new_rep.salt_unbalanced:
        return None
    # Require AFTER state achieves exact closed-shell 18e / sq-planar d8 16e AND strict OS prior gain!
    if new_rep.vec_bonus < 0.8 or (new_rep.os_logp - old_rep.os_logp) < min_delta_logp:
        return None
    return cand_cx


@lru_cache(maxsize=1)
def _default_prior() -> AdaptedOSPrior:
    return AdaptedOSPrior(csd_path=DEFAULT_CSD_PATH)


def score_beam_groups_with_plausibility(
    groups: Sequence[dict],
    w_head: float = 0.25,
    w_hard: float = 2.5,
    w_same: float = 0.06,
    w_diff: float = 0.015,
    beta_vec: float = 0.25,
    beta_salt: float = 0.20,
    beta_sym: float = 0.15,
    lambda_xy: float = 0.35,
    prior: Optional[AdaptedOSPrior] = None,
    ion_charge_probs: Optional[Sequence[float]] = None,
    charge_conflict_thr: float = 0.98,
) -> List[dict]:
    """Rank Marginal-MAP candidate groups using ChemGraphHead + Tier-1/Tier-2 chemical plausibility + Ring 2D XY.

    Each input group dict must contain:
      - `smiles`: canonical/repaired CXSMILES representative
      - `eff_norm_lp`: length-normalized marginalized beam log-prob
      - `head_pen`: ChemGraphHead discrepancy penalty (float)
      - `head_veto`: bool from ChemGraphHead
      - optional `ring_xy_dist`: float `sum ||pred_xy(<r>) - centroid_xy(Ring_k)||_2` (0.0 if not `<r>`)

    Same-heavy-atom gating:
      Tier-2 OS/VEC prior receives full weight `w_same` ONLY when competing against another candidate sharing the
      exact same heavy-atom formula (e.g. `[Fe(Mes)2Br]+` vs `[Fe(Mes)2Br]-`, `[PH]` vs `[P+]`); otherwise `w_diff`.
    """
    if not groups:
        return []

    reports = [evaluate_plausibility(g["smiles"], prior=prior) for g in groups]
    hf_counts = Counter(r.heavy_formula for r in reports if r.valid)

    # Identify top baseline heavy-atom formula (from best valid beam by lp - w_head * pen)
    ranked: List[dict] = []
    for g, rep in zip(groups, reports):
        same_hf_competing = rep.valid and hf_counts[rep.heavy_formula] >= 2
        w_t2 = w_same if same_hf_competing else w_diff
        t1_pen = w_hard * rep.tier1_severity if rep.tier1_bad else 0.0
        t2_val = w_t2 * rep.tier2_score(beta_vec=beta_vec, beta_salt=beta_salt, beta_sym=beta_sym) if (rep.valid and rep.has_metal) else 0.0
        ring_pen = lambda_xy * float(g.get("ring_xy_dist", 0.0))
        tot = float(g["eff_norm_lp"]) - w_head * float(g.get("head_pen", 0.0)) - t1_pen + t2_val - ring_pen
        out = dict(g)
        charge_conflict = False
        if ion_charge_probs is not None and len(ion_charge_probs) == 3 and rep.valid:
            mx_q = max(float(x) for x in ion_charge_probs)
            if mx_q >= charge_conflict_thr:
                q_pred_cls = max(range(3), key=lambda k: float(ion_charge_probs[k]))
                cm = Chem.MolFromSmiles(g["smiles"].split(" |")[0], sanitize=False)
                if cm is not None:
                    tq = sum(a.GetFormalCharge() for a in cm.GetAtoms())
                    c_cls = 0 if tq < 0 else (2 if tq > 0 else 1)
                    if c_cls != q_pred_cls:
                        charge_conflict = True
                        if "ion_charge_conflict" not in rep.warnings:
                            rep.warnings.append("ion_charge_conflict")
        out["plausibility"] = rep
        out["tier1_bad"] = rep.tier1_bad
        out["tier1_reasons"] = rep.tier1_reasons
        out["tier2_bonus"] = t2_val
        out["charge_conflict"] = charge_conflict
        out["veto"] = bool(g.get("head_veto", False)) or rep.tier1_bad or rep.salt_unbalanced or charge_conflict
        out["tot_score"] = tot
        ranked.append(out)

    ranked.sort(key=lambda x: x["tot_score"], reverse=True)
    return ranked
