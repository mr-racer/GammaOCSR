"""ODAN-OCSR Beta v1 Extended SMILES 2.0 (`<a>`, `<r>`, `<c>`, `<d>`) <-> RDKit CXSMILES & `ChemGraphHead` Target Engine.

Supports:
1. Full Markush & Generic Organometallic Labels:
   - Vertex R/Ar/X/Y/Z/Hal/Alk placeholders: `<a>star_ord:R1</a>`, `<a>star_ord:R'</a>`, `<a>star_ord:Ar</a>`, `<a>star_ord:X</a>`
   - Generic metals & ligands: `<a>star_ord:M</a>`, `<a>star_ord:Ln</a>`, `<a>star_ord:L</a>`, `<a>star_ord:L1'</a>`
   - Positional-uncertain ring substituents (floating bond across ring edge): `<r>ring_ord:R1</r>` and fused `<r>0,1:R1</r>` -> CXSMILES `m:`
   - Abstract ring placeholders: `<c>star_ord:Het</c>`
   - Fragment attachment points (wavy bond): `<d>star_ord:<dum></d>`
2. Concrete chemical superatoms & homologous chains (`CO2iPr`, `OTBDPS`, `C8H17`, `PPh3`, `BF4-`, `BArF-`) via lossless RDKit expansion.
3. Universal `ChemGraphHead` targets (`counts_16` + `presence_98`) with exact fragment counting (excluding virtual `m:` stars from fragment count).
"""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple
import zlib

from rdkit import Chem, RDLogger

from .abbreviations import resolve_abbreviation_to_star
from .spatial_esmiles import (
    _NONMETAL_SYMS,
    PREFIX_CANON,
    PREFIX_SPATIAL,
    build_grounded_target_from_molscribe,
    fold_metallo_a_tags,
    smiles_atom_spans,
    strip_ord_prefix,
)
from .tokenizer import ASCII_CHARS, MULTI_SMILES_TOKENS, TWO_LETTER_ELEMENTS

RDLogger.DisableLog("rdApp.*")

SPECIAL_TOKENS_BETA = [
    "<pad>",
    "<bos>",
    "<eos>",
    PREFIX_SPATIAL,
    PREFIX_CANON,
    "<sep>",
    "<a>",
    "</a>",
    "<r>",
    "</r>",
    "<c>",
    "</c>",
    "<d>",
    "</d>",
    "|Sg:",
]

PRESENCE_DIM = 98  # [0..95] -> Z = 1..96 (H..Cm), [96] -> Generic_R_Group, [97] -> Generic_Metal_L
IDX_GENERIC_R = 96
IDX_GENERIC_M = 97

COUNT_NAMES_BETA = [
    "B",
    "C",
    "N",
    "O",
    "F",
    "Si",
    "P",
    "S",
    "Cl",
    "Se",
    "Br",
    "I",
    "Metal_Total",
    "Generic_Star",
    "Num_Rings",
    "Num_Fragments",
]
COUNT_DIM_BETA = len(COUNT_NAMES_BETA)  # 16


class OdanBetaTokenizer:
    """222-token Zero-UNK E-SMILES 2.0 + Spatial/Canon Tokenizer (pure Python, zero torch dependency for 28-worker prep!)."""

    def __init__(self) -> None:
        vocab: List[str] = []
        seen = set()
        for tok in SPECIAL_TOKENS_BETA + MULTI_SMILES_TOKENS + ASCII_CHARS:
            if tok not in seen:
                vocab.append(tok)
                seen.add(tok)
        self.vocab = vocab
        self.tok2id = {t: i for i, t in enumerate(vocab)}
        self.id2tok = {i: t for i, t in enumerate(vocab)}

        self.pad_token_id = self.tok2id["<pad>"]
        self.bos_token_id = self.tok2id["<bos>"]
        self.eos_token_id = self.tok2id["<eos>"]
        self.spatial_token_id = self.tok2id[PREFIX_SPATIAL]
        self.canon_token_id = self.tok2id[PREFIX_CANON]
        self.sep_token_id = self.tok2id["<sep>"]

        self._smiles_multi = sorted(MULTI_SMILES_TOKENS, key=lambda x: (-len(x), x))
        self._ext_tags = ["<a>", "</a>", "<r>", "</r>", "<c>", "</c>", "<d>", "</d>", "|Sg:"]

    def __len__(self) -> int:
        return len(self.vocab)

    def _tokenize_smiles_with_spans(self, smi: str) -> List[Tuple[int, int, int]]:
        out: List[Tuple[int, int, int]] = []
        i = 0
        n = len(smi)
        in_bracket = False
        while i < n:
            ch = smi[i]
            if ch == "[":
                in_bracket = True
                out.append((self.tok2id["["], i, i + 1))
                i += 1
                continue
            if ch == "]":
                in_bracket = False
                out.append((self.tok2id["]"], i, i + 1))
                i += 1
                continue

            matched = None
            for mt in self._smiles_multi:
                if smi.startswith(mt, i):
                    if mt in TWO_LETTER_ELEMENTS and mt not in ("Cl", "Br") and not in_bracket:
                        continue
                    matched = mt
                    break
            if matched is not None:
                out.append((self.tok2id[matched], i, i + len(matched)))
                i += len(matched)
            else:
                if ch not in self.tok2id:
                    raise ValueError(f"Unsupported SMILES char {ch!r} in {smi!r}")
                out.append((self.tok2id[ch], i, i + 1))
                i += 1
        return out

    def _tokenize_extension(self, ext: str) -> List[int]:
        ext = ext.translate(SUPERSUB_TRANS)
        ids: List[int] = []
        i = 0
        n = len(ext)
        while i < n:
            tag_hit = None
            for tg in self._ext_tags:
                if ext.startswith(tg, i):
                    tag_hit = tg
                    break
            if tag_hit is not None:
                ids.append(self.tok2id[tag_hit])
                i += len(tag_hit)
            else:
                ch = ext[i]
                if ch in self.tok2id:
                    ids.append(self.tok2id[ch])
                i += 1
        return ids

    def encode_with_coords(
        self,
        esmi: str,
        atom_coords: Optional[List[Tuple[float, float]]] = None,
    ) -> Tuple[List[int], List[bool], List[Tuple[float, float]]]:
        prefix, body = strip_ord_prefix(esmi)
        base_smi, sep, ext = body.partition("<sep>")

        ids: List[int] = [self.bos_token_id]
        if prefix:
            ids.append(self.tok2id[prefix])

        smi_offset = len(ids)
        smi_toks = self._tokenize_smiles_with_spans(base_smi)
        for tid, _, _ in smi_toks:
            ids.append(tid)

        if sep:
            ids.append(self.sep_token_id)
            ext_offset = len(ids)
            if ext:
                ids.extend(self._tokenize_extension(ext))
        else:
            ext_offset = len(ids)
        ids.append(self.eos_token_id)

        coord_mask = [False] * len(ids)
        coord_xy = [(0.0, 0.0)] * len(ids)

        if atom_coords is not None:
            spans = smiles_atom_spans(base_smi)
            if len(spans) == len(atom_coords):
                end_char_to_tok_idx = {}
                for k_tok, (_, _, c_end) in enumerate(smi_toks):
                    end_char_to_tok_idx[c_end] = smi_offset + k_tok
                for atom_k, (_, a_end) in enumerate(spans):
                    t_idx = end_char_to_tok_idx.get(a_end)
                    pt = atom_coords[atom_k]
                    if t_idx is not None and pt is not None:
                        coord_mask[t_idx] = True
                        cx, cy = pt
                        coord_xy[t_idx] = (float(min(1.0, max(0.0, cx))), float(min(1.0, max(0.0, cy))))

                # Supervise `CoordConfHead` `(x, y)` directly on `<r>` ring-Markush tokens using the 2D ring centroid!
                # Note: `collate_beta` shifts `cmask[1:]` to align with `tgt = ids[1:]`, so setting `coord_mask` on BOTH
                # `<r>` and the immediately following ring-index digit supervises the hidden state right as it predicts `0/1/2`!
                if sep and ext and "<r>" in ext:
                    bmol = Chem.MolFromSmiles(base_smi)
                    if bmol is not None and bmol.GetNumAtoms() == len(atom_coords):
                        brings = ordered_sssr_rings(bmol)
                        r_centroids: List[Optional[Tuple[float, float]]] = []
                        for m_r in EXT_TAG_RE.finditer(ext):
                            if m_r.group("tag") != "r":
                                continue
                            r_ords = [int(x) for x in m_r.group("idx").split(",") if x.strip().isdigit()]
                            pts = [atom_coords[ai] for ro in r_ords if 0 <= ro < len(brings) for ai in brings[ro] if 0 <= ai < len(atom_coords) and atom_coords[ai] is not None]
                            if pts:
                                rx_m = sum(p[0] for p in pts) / len(pts)
                                ry_m = sum(p[1] for p in pts) / len(pts)
                                r_centroids.append((float(min(1.0, max(0.0, rx_m))), float(min(1.0, max(0.0, ry_m)))))
                            else:
                                r_centroids.append(None)
                        r_tok_id = self.tok2id["<r>"]
                        r_seen = 0
                        for pos_i in range(ext_offset, len(ids) - 1):
                            if ids[pos_i] == r_tok_id and r_seen < len(r_centroids):
                                c_pt = r_centroids[r_seen]
                                r_seen += 1
                                if c_pt is not None:
                                    coord_mask[pos_i] = True
                                    coord_xy[pos_i] = c_pt
                                    if pos_i + 1 < len(ids) - 1:
                                        coord_mask[pos_i + 1] = True
                                        coord_xy[pos_i + 1] = c_pt

        return ids, coord_mask, coord_xy

    def encode(self, esmi: str) -> List[int]:
        ids, _, _ = self.encode_with_coords(esmi, None)
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        pieces: List[str] = []
        for idx in ids:
            if idx == self.eos_token_id:
                break
            if skip_special and idx in (self.pad_token_id, self.bos_token_id):
                continue
            pieces.append(self.id2tok.get(int(idx), ""))
        return "".join(pieces)

SUPERSUB_TRANS = str.maketrans(
    {
        **dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉−–—", "01234567890123456789---")),
        "′": "'",
        "″": "''",
        "‴": "'''",
        '"': "''",
    }
)

EXT_TAG_RE = re.compile(r"<(?P<tag>a|c|d|r|h)>(?P<idx>[0-9,]+):(?P<lab>.*?)</(?P=tag)>")
BRACKET_IDX_RE = re.compile(r"^([A-Za-z]+)\[([0-9']+)\]([']*)$")
CARET_IDX_RE = re.compile(r"^([A-Za-z]+)[\^_]([0-9]+)([']*)$")

GENERIC_METAL_LIGAND_RE = re.compile(
    r"^(?:M|M\d+|M'+|M\*+|M\d+'+|Ln|An|L|L\d+|L'+|L\*+|L\d+'+|TM|NHC|NHO)$"
)
GENERIC_R_GROUP_RE = re.compile(
    r"^(?:R|R\d+|R'+|R\*+|R\d+'+|R[a-fF]\d*|Ar|Ar\d+|Ar'+|Ar\*+|ArR|Het|HetAr|Hal|Alk|X|X\d+|Y|Y\d+|Z|Z\d+|E|Nu|LG|PG|DG|EWG|EDG|G|G\d+|Q|W|W\d+|A|B\d+|OR\d*|SR\d*|CO2R\d*|COOR\d*|<dum>|\*)$"
)

COUNT_ELEM_SLOTS = {
    "B": 0,
    "C": 1,
    "N": 2,
    "O": 3,
    "F": 4,
    "Si": 5,
    "P": 6,
    "S": 7,
    "Cl": 8,
    "Se": 9,
    "Br": 10,
    "I": 11,
}


def normalize_markush_label(raw_lab: str) -> str:
    """Canonicalize typographic Markush variants (`R¹`, `R₁`, `R[1]`, `R^1`, `R_1`, `<id>R'`) -> `R1` / `R'`."""
    s = (raw_lab or "").strip().translate(SUPERSUB_TRANS)
    if s.startswith("<id>[") and s.endswith("]"):
        s = s[5:-1].strip()
    elif s.startswith("<id>"):
        s = s[4:].strip()
    if s in ("<dum>", "*", "_AP", "_AP1", "_AP2"):
        return "<dum>"
    m_br = BRACKET_IDX_RE.match(s)
    if m_br:
        s = f"{m_br.group(1)}{m_br.group(2)}{m_br.group(3)}"
    m_cr = CARET_IDX_RE.match(s)
    if m_cr:
        s = f"{m_cr.group(1)}{m_cr.group(2)}{m_cr.group(3)}"
    return s


def classify_generic_label(norm_lab: str, tag: str = "a") -> Optional[str]:
    """Return `'metal_l'` (`M/Ln/L`), `'r_group'` (`R/Ar/X/Y/Z/<r>/<c>/<d>`), or `None` if concrete."""
    if tag in ("r", "c", "d") or norm_lab == "<dum>":
        return "r_group"
    if GENERIC_METAL_LIGAND_RE.match(norm_lab):
        return "metal_l"
    if GENERIC_R_GROUP_RE.match(norm_lab):
        return "r_group"
    return None


def ordered_sssr_rings(mol: Chem.Mol) -> List[Tuple[int, ...]]:
    """Deterministic SSSR ring list ordered by `(min_atom_idx, sorted_atom_indices)` in `mol`."""
    ri = Chem.GetSymmSSSR(mol)
    rings = [tuple(int(x) for x in r) for r in ri]
    rings.sort(key=lambda r: (min(r), tuple(sorted(r))))
    return rings


def _parse_cxsmiles_parts(cx_smi: str) -> Tuple[str, List[str], Dict[int, List[int]]]:
    """Parse `SMILES |$_labels_$,m:star:a1.a2,...|` into `(core_smi, atom_labels, m_map)`."""
    s = (cx_smi or "").strip()
    if " |" not in s:
        return s, [], {}
    core, rest = s.split(" |", 1)
    ext = rest.rsplit("|", 1)[0]
    atom_labels: List[str] = []
    m_map: Dict[int, List[int]] = {}

    # Extract $...$ block first (since it can contain commas/semicolons)
    dollar_m = re.search(r"\$([^$]*)\$", ext)
    if dollar_m:
        atom_labels = dollar_m.group(1).split(";")
        ext_no_dollar = ext[: dollar_m.start()] + ext[dollar_m.end() :]
    else:
        ext_no_dollar = ext

    for tok in ext_no_dollar.split(","):
        tok = tok.strip()
        if tok.startswith("m:"):
            for item in tok[2:].split(","):
                parts = item.split(":")
                if len(parts) == 2 and parts[0].isdigit():
                    st_i = int(parts[0])
                    ats = [int(x) for x in parts[1].split(".") if x.isdigit()]
                    if ats:
                        m_map[st_i] = ats
    # Also scan full `m:` segment in case multiple `m:` entries are comma-separated (`m:0:1.2,3:4.5`)
    m_seg = re.search(r"(?:^|,)m:([0-9:.]+(?:,[0-9]+:[0-9.]+)*)", ext_no_dollar)
    if m_seg:
        for entry in m_seg.group(1).split(","):
            st_s, _, at_s = entry.partition(":")
            if st_s.isdigit() and at_s:
                m_map[int(st_s)] = [int(x) for x in at_s.split(".") if x.isdigit()]

    return core.strip(), atom_labels, m_map


def _protect_dummy_stereo_smiles(smi: str) -> Tuple[str, Set[int]]:
    """Assign temporary unique isotopes `[901*]`, `[902*]`, ... to unlabeled `*`/`[*]` so RDKit doesn't drop `@`/`/`/`\\` on `C[C@H](R1)R2`."""
    if "*" not in smi or not any(ch in smi for ch in "@/\\"):
        return smi, set()
    out: List[str] = []
    temp_isos: Set[int] = set()
    next_iso = 901
    i = 0
    n = len(smi)
    while i < n:
        if smi[i] == "[":
            j = smi.find("]", i + 1)
            if j < 0:
                return smi, set()
            tok = smi[i : j + 1]
            if tok == "[*]":
                out.append(f"[{next_iso}*]")
                temp_isos.add(next_iso)
                next_iso += 1
            else:
                out.append(tok)
            i = j + 1
        elif smi[i] == "*":
            out.append(f"[{next_iso}*]")
            temp_isos.add(next_iso)
            next_iso += 1
            i += 1
        else:
            out.append(smi[i])
            i += 1
    return "".join(out), temp_isos


def _format_cxsmiles_with_m(mol: Chem.Mol, m_records: List[Tuple[int, List[int]]]) -> str:
    """Emit canonical RDKit SMILES or CXSMILES preserving `atomLabel`, Markush chirality, and positional `m:` records."""
    has_labels = any(a.HasProp("atomLabel") for a in mol.GetAtoms())
    if not has_labels and not m_records:
        return Chem.MolToSmiles(mol, isomericSmiles=True)

    # Tag every atom with its pre-canonical index, and give labeled `*` deterministic isotopes >= 1000
    # so RDKit canonicalization is automorphism-invariant AND preserves `[C@H](R1)(R2)` stereo!
    work = Chem.Mol(mol)
    temp_star_isos: Set[int] = set()
    for i in range(work.GetNumAtoms()):
        at = work.GetAtomWithIdx(i)
        at.SetIntProp("_pre_i", i)
        if at.GetAtomicNum() == 0 and at.GetIsotope() == 0 and at.HasProp("atomLabel"):
            lbl = at.GetProp("atomLabel")
            t_iso = 1000 + (zlib.crc32(lbl.encode("utf-8")) % 50000)
            at.SetIsotope(t_iso)
            temp_star_isos.add(t_iso)

    base_iso = Chem.MolToSmiles(work, isomericSmiles=True)
    if temp_star_isos:
        base_iso = re.sub(
            r"\[(\d+)\*\]",
            lambda m: "*" if int(m.group(1)) in temp_star_isos else m.group(0),
            base_iso,
        )
    out_order = list(work.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])
    pre_to_out = {int(work.GetAtomWithIdx(ai).GetIntProp("_pre_i")): pos for pos, ai in enumerate(out_order)}

    labels_out: List[str] = []
    for ai in out_order:
        at = work.GetAtomWithIdx(ai)
        labels_out.append(at.GetProp("atomLabel") if at.HasProp("atomLabel") else "")

    ext_parts: List[str] = []
    if any(labels_out):
        ext_parts.append("$" + ";".join(labels_out) + "$")

    if m_records:
        remapped_m = []
        for st_pre, ring_pres in m_records:
            if st_pre in pre_to_out:
                st_o = pre_to_out[st_pre]
                r_o = sorted({pre_to_out[rp] for rp in ring_pres if rp in pre_to_out})
                if r_o:
                    remapped_m.append((st_o, r_o))
        remapped_m.sort(key=lambda x: x[0])
        if remapped_m:
            ext_parts.append("m:" + ",".join(f"{st_o}:{'.'.join(str(x) for x in r_o)}" for st_o, r_o in remapped_m))

    if not ext_parts:
        return base_iso
    return f"{base_iso} |{','.join(ext_parts)}|"


def expand_odan_beta_esmiles(esmi: str) -> Optional[str]:
    """Deterministically expand ODAN Beta E-SMILES (`<a>`, `<c>`, `<d>`, `<r>`) into RDKit SMILES / CXSMILES."""
    _, body = strip_ord_prefix(esmi)
    if not body:
        return None
    base_smi, sep, ext = body.partition("<sep>")
    base_smi = base_smi.strip()
    if not base_smi:
        return None

    parsed_tags = [
        (m.group("tag"), m.group("idx").strip(), m.group("lab").strip())
        for m in EXT_TAG_RE.finditer(ext or "")
    ]
    if not sep or not parsed_tags:
        mol = Chem.MolFromSmiles(base_smi)
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None

    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    prot_smi, prot_isos = _protect_dummy_stereo_smiles(base_smi)
    mol = Chem.MolFromSmiles(prot_smi, params)
    if mol is None:
        mol = Chem.MolFromSmiles(base_smi, params)
        prot_isos = set()
    if mol is None:
        return None

    # Record deterministic SSSR rings & metal base indices on `mol` BEFORE expanding any `*` macros!
    base_rings = ordered_sssr_rings(mol)
    metal_base_idxs = [
        i for i in range(mol.GetNumAtoms())
        if mol.GetAtomWithIdx(i).GetAtomicNum() > 0 and mol.GetAtomWithIdx(i).GetSymbol() not in _NONMETAL_SYMS
    ]
    rw = Chem.RWMol(mol)
    for i in range(rw.GetNumAtoms()):
        rw.GetAtomWithIdx(i).SetIntProp("_base_i", i)

    star_orig = [i for i in range(rw.GetNumAtoms()) if rw.GetAtomWithIdx(i).GetAtomicNum() == 0]
    for s_ord, ai in enumerate(star_orig):
        rw.GetAtomWithIdx(ai).SetIntProp("_star_ord", s_ord)

    star_tags = [(t, int(ix), lb) for t, ix, lb in parsed_tags if t in ("a", "c", "d") and ix.isdigit()]
    ring_tags = [(ix, lb) for t, ix, lb in parsed_tags if t == "r"]
    eta_tags = [(ix, lb) for t, ix, lb in parsed_tags if t == "h"]

    if len(star_tags) == len(star_orig) and any(k >= len(star_orig) for _, k, _ in star_tags):
        star_tags = [(t, pos, lb) for pos, (t, _, lb) in enumerate(star_tags)]

    unresolved_star_labels: Dict[int, str] = {}
    for tag_kind, star_ord, raw_lab in star_tags:
        cur_idx = next(
            (a.GetIdx() for a in rw.GetAtoms() if a.HasProp("_star_ord") and a.GetIntProp("_star_ord") == star_ord),
            None,
        )
        if cur_idx is None:
            continue
        at = rw.GetAtomWithIdx(cur_idx)
        if at.GetAtomicNum() != 0:
            continue

        norm_lab = normalize_markush_label(raw_lab)
        if tag_kind == "d" or norm_lab == "<dum>":
            unresolved_star_labels[star_ord] = "_AP"
            continue
        if tag_kind == "c":
            unresolved_star_labels[star_ord] = f"c:{norm_lab}"
            continue

        # Check if `raw_lab` is a concrete chemical abbreviation BEFORE treating as generic Markush
        nbrs = [(b.GetOtherAtomIdx(cur_idx), b.GetBondType()) for b in at.GetBonds()]
        n_att = len(nbrs)
        is_dat = n_att == 1 and nbrs[0][1] == Chem.BondType.DATIVE
        can_expand = (
            (n_att == 0)
            or (n_att == 1 and nbrs[0][1] in (Chem.BondType.SINGLE, Chem.BondType.DATIVE))
            or (n_att == 2 and all(bt == Chem.BondType.SINGLE for _, bt in nbrs))
        )
        # Never expand explicit generic placeholders (`R`, `R1`, `Ar`, `X`, `Y`, `Z`, `L`, `L1`, `M`, `Ln`)!
        is_explicit_gen = classify_generic_label(norm_lab, "a") is not None and norm_lab not in ("Cy", "Ad", "Tr", "Bn", "Bz", "Ac", "Ts", "Ms", "Tf", "Ns", "Ph", "Me", "Et", "Pr", "Bu")
        star_frag = None if (not can_expand or is_explicit_gen) else resolve_abbreviation_to_star(raw_lab, n_attach=n_att, is_dative=is_dat)

        if star_frag is None:
            unresolved_star_labels[star_ord] = norm_lab
            continue

        fmol = Chem.MolFromSmiles(star_frag)
        if fmol is None:
            unresolved_star_labels[star_ord] = norm_lab
            continue
        f_stars = [a.GetIdx() for a in fmol.GetAtoms() if a.GetAtomicNum() == 0]
        if len(f_stars) != n_att:
            unresolved_star_labels[star_ord] = norm_lab
            continue

        if n_att == 0:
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
            comb.AddBond(nbrs[0][0], offset + fn0, Chem.BondType.SINGLE)
            comb.AddBond(nbrs[1][0], offset + fn1, Chem.BondType.SINGLE)
            for rm_i in sorted([cur_idx, offset + fs0, offset + fs1], reverse=True):
                comb.RemoveAtom(rm_i)
            rw = comb

    # Apply unresolved Markush labels onto remaining vertex `*` atoms (with label-deterministic temp isotopes for SanitizeMol stereo!)
    label_temp_isos: Set[int] = set()
    for a in rw.GetAtoms():
        if a.HasProp("_star_ord"):
            so = a.GetIntProp("_star_ord")
            if a.GetIsotope() in prot_isos:
                a.SetIsotope(0)
            if so in unresolved_star_labels and unresolved_star_labels[so] != "_AP":
                lbl = unresolved_star_labels[so]
                a.SetProp("atomLabel", lbl)
                if a.GetIsotope() == 0:
                    t_iso = 1000 + (zlib.crc32(lbl.encode("utf-8")) % 50000)
                    a.SetIsotope(t_iso)
                    label_temp_isos.add(t_iso)
            a.ClearProp("_star_ord")

    # Apply `<r>ring_ord_csv:Label</r>` positional ring substituents -> virtual `*` + CXSMILES `m:`!
    base_to_cur: Dict[int, int] = {}
    for a in rw.GetAtoms():
        if a.HasProp("_base_i"):
            base_to_cur[int(a.GetIntProp("_base_i"))] = a.GetIdx()

    if eta_tags:
        from .eta_esmiles import expand_eta_tags_in_rw
        expand_eta_tags_in_rw(rw, eta_tags, base_rings, base_to_cur, metal_base_idxs)

    m_records_by_vid: List[Tuple[int, List[int]]] = []
    next_m_vid = 1
    for r_idx_csv, raw_rlab in ring_tags:
        r_ords = [int(x) for x in r_idx_csv.split(",") if x.strip().isdigit()]
        target_base_atoms: List[int] = []
        for ro in r_ords:
            if 0 <= ro < len(base_rings):
                target_base_atoms.extend(base_rings[ro])
        mapped_ring_atoms = sorted({base_to_cur[bi] for bi in target_base_atoms if bi in base_to_cur})
        if not mapped_ring_atoms:
            continue
        norm_rlab = normalize_markush_label(raw_rlab)
        vst = Chem.Atom(0)
        if norm_rlab and norm_rlab != "<dum>":
            vst.SetProp("atomLabel", norm_rlab)
        vst.SetIntProp("_m_vid", next_m_vid)
        rw.AddAtom(vst)
        for rai in mapped_ring_atoms:
            ra_obj = rw.GetAtomWithIdx(rai)
            prev_m = ra_obj.GetProp("_m_vids") if ra_obj.HasProp("_m_vids") else ""
            ra_obj.SetProp("_m_vids", f"{prev_m},{next_m_vid}" if prev_m else str(next_m_vid))
        next_m_vid += 1

    try:
        Chem.SanitizeMol(rw)
        rw_clean = Chem.RemoveHs(rw)
        for a in rw_clean.GetAtoms():
            if a.GetAtomicNum() == 0 and a.GetIsotope() in label_temp_isos:
                a.SetIsotope(0)
        m_records: List[Tuple[int, List[int]]] = []
        vid_to_star: Dict[int, int] = {}
        vid_to_ring_ats: Dict[int, List[int]] = {}
        for ai in range(rw_clean.GetNumAtoms()):
            at = rw_clean.GetAtomWithIdx(ai)
            if at.HasProp("_m_vid"):
                vid_to_star[int(at.GetIntProp("_m_vid"))] = ai
                at.ClearProp("_m_vid")
            if at.HasProp("_m_vids"):
                for vs in at.GetProp("_m_vids").split(","):
                    if vs.isdigit():
                        vid_to_ring_ats.setdefault(int(vs), []).append(ai)
                at.ClearProp("_m_vids")
            if at.HasProp("_base_i"):
                at.ClearProp("_base_i")
        for vid, st_ai in sorted(vid_to_star.items()):
            if vid in vid_to_ring_ats:
                m_records.append((st_ai, sorted(vid_to_ring_ats[vid])))
        return _format_cxsmiles_with_m(rw_clean, m_records)
    except Exception:
        return None


def cxsmiles_to_odan_beta_esmiles(cx_smi: str, prefer_spatial: bool = False, coords_norm: Optional[List[Tuple[float, float]]] = None) -> Optional[str]:
    """Convert any RDKit SMILES or Markush CXSMILES (`|$R1;...$,m:0:1.2.3|`) into lossless ODAN Beta E-SMILES."""
    core, atom_labels, m_map = _parse_cxsmiles_parts(cx_smi)
    if not core:
        return None

    # Pure concrete molecule without `*` or CXSMILES extensions
    if "*" not in core and not any(atom_labels) and not m_map:
        m0 = Chem.MolFromSmiles(core)
        if m0 is None:
            return None
        has_metal = any(a.GetAtomicNum() > 0 and a.GetSymbol() not in _NONMETAL_SYMS for a in m0.GetAtoms())
        if has_metal and not prefer_spatial:
            return fold_metallo_a_tags(Chem.MolToSmiles(m0, isomericSmiles=True))
        iso = Chem.MolToSmiles(m0, isomericSmiles=True)
        return f"{PREFIX_CANON}{iso}<sep>"

    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(core, params)
    if mol is None:
        return None

    # Identify virtual disconnected `*` atoms belonging to `m:` positional ring attachments vs vertex `*` atoms!
    m_star_set: Set[int] = {
        st_i for st_i in m_map if 0 <= st_i < mol.GetNumAtoms() and mol.GetAtomWithIdx(st_i).GetAtomicNum() == 0 and mol.GetAtomWithIdx(st_i).GetDegree() == 0
    }

    rw = Chem.RWMol()
    old_to_new: Dict[int, int] = {}
    vertex_star_labels: Dict[int, Tuple[str, str]] = {}  # new_idx -> (tag_kind, norm_label)

    for oi in range(mol.GetNumAtoms()):
        if oi in m_star_set:
            continue
        src = mol.GetAtomWithIdx(oi)
        na = Chem.Atom(src.GetAtomicNum())
        na.SetFormalCharge(src.GetFormalCharge())
        na.SetIsAromatic(src.GetIsAromatic())
        na.SetChiralTag(src.GetChiralTag())
        na.SetNumExplicitHs(src.GetNumExplicitHs())
        na.SetNoImplicit(src.GetNoImplicit())
        na.SetIsotope(src.GetIsotope())
        ni = rw.AddAtom(na)
        na_ref = rw.GetAtomWithIdx(ni)
        na_ref.SetIntProp("_orig_i", oi)
        old_to_new[oi] = ni

        raw_lbl = atom_labels[oi].strip() if oi < len(atom_labels) else ""
        if src.GetAtomicNum() == 0:
            if raw_lbl.startswith("c:") or raw_lbl.startswith("c") and len(raw_lbl) > 1 and raw_lbl[1:].isupper():
                clean_c = raw_lbl[2:] if raw_lbl.startswith("c:") else raw_lbl[1:]
                vertex_star_labels[ni] = ("c", normalize_markush_label(clean_c))
            elif not raw_lbl or raw_lbl in ("_AP", "<dum>", "*"):
                vertex_star_labels[ni] = ("d", "<dum>")
            else:
                vertex_star_labels[ni] = ("a", normalize_markush_label(raw_lbl))

    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in old_to_new and v in old_to_new:
            rw.AddBond(old_to_new[u], old_to_new[v], b.GetBondType())
            bo = rw.GetBondBetweenAtoms(old_to_new[u], old_to_new[v])
            bo.SetIsAromatic(b.GetIsAromatic())
            bo.SetStereo(b.GetStereo())

    core_mol = rw.GetMol()
    try:
        Chem.SanitizeMol(core_mol)
    except Exception:
        return None

    if prefer_spatial and coords_norm is not None and len(coords_norm) == core_mol.GetNumAtoms():
        order = sorted(
            range(core_mol.GetNumAtoms()),
            key=lambda i: (int(min(0.999, max(0.0, coords_norm[i][1])) * 16), coords_norm[i][0], i),
        )
        renum = Chem.RenumberAtoms(core_mol, order)
        smi_out = Chem.MolToSmiles(renum, canonical=False, rootedAtAtom=0, isomericSmiles=True)
        out_ord = list(renum.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])
        emit_atoms = [renum.GetAtomWithIdx(ai) for ai in out_ord]
        pref = PREFIX_SPATIAL
    else:
        smi_out = Chem.MolToSmiles(core_mol, isomericSmiles=True)
        out_ord = list(core_mol.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])
        emit_atoms = [core_mol.GetAtomWithIdx(ai) for ai in out_ord]
        pref = PREFIX_CANON

    # Map original atom index -> emitted SMILES atom index (0..N_emit-1)
    orig_to_emit: Dict[int, int] = {}
    ext_tags: List[str] = []
    s_ord = 0
    for emit_pos, at in enumerate(emit_atoms):
        oi = int(at.GetIntProp("_orig_i"))
        orig_to_emit[oi] = emit_pos
        ni = old_to_new[oi]
        if at.GetAtomicNum() == 0:
            tk, lb = vertex_star_labels.get(ni, ("d", "<dum>"))
            ext_tags.append(f"<{tk}>{s_ord}:{lb}</{tk}>")
            s_ord += 1

    # Map `m:` ring attachments onto `ordered_sssr_rings` of the emitted SMILES!
    if m_star_set:
        emitted_mol = Chem.MolFromSmiles(smi_out)
        if emitted_mol is None:
            return None
        emit_rings = ordered_sssr_rings(emitted_mol)
        ring_sets = [set(r) for r in emit_rings]
        r_entries: List[Tuple[Tuple[int, ...], str]] = []
        for st_oi in sorted(m_star_set):
            raw_rl = atom_labels[st_oi].strip() if st_oi < len(atom_labels) else "R"
            norm_rl = normalize_markush_label(raw_rl or "R")
            tgt_emit_set = {orig_to_emit[x] for x in m_map[st_oi] if x in orig_to_emit}
            # Match exact ring(s) whose union equals `tgt_emit_set`, or best-overlapping ring(s)
            matched_r_idxs = [ri for ri, rset in enumerate(ring_sets) if rset.issubset(tgt_emit_set)]
            if not matched_r_idxs and ring_sets and tgt_emit_set:
                best_ri = max(range(len(ring_sets)), key=lambda ri: len(ring_sets[ri] & tgt_emit_set))
                if len(ring_sets[best_ri] & tgt_emit_set) > 0:
                    matched_r_idxs = [best_ri]
            if not matched_r_idxs:
                return None
            r_entries.append((tuple(matched_r_idxs), norm_rl))
        r_entries.sort(key=lambda x: (x[0], x[1]))
        for r_tup, rl in r_entries:
            ext_tags.append(f"<r>{','.join(str(x) for x in r_tup)}:{rl}</r>")

    return f"{pref}{smi_out}<sep>{''.join(ext_tags)}"


def compute_chem_graph_targets(esmi_or_cxsmiles: str) -> Tuple[List[float], List[float]]:
    """Compute `(counts_16_log1p, presence_98_binary)` for `ChemGraphHead` training and grounding verification."""
    cx = (
        expand_odan_beta_esmiles(esmi_or_cxsmiles)
        if ("<sep>" in esmi_or_cxsmiles or esmi_or_cxsmiles.startswith(("<ord:",)))
        else esmi_or_cxsmiles
    )
    if not cx:
        return [0.0] * COUNT_DIM_BETA, [0.0] * PRESENCE_DIM

    core, atom_labels, m_map = _parse_cxsmiles_parts(cx)
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        return [0.0] * COUNT_DIM_BETA, [0.0] * PRESENCE_DIM

    Chem.GetSymmSSSR(mol)
    raw_counts = [0] * COUNT_DIM_BETA
    presence = [0.0] * PRESENCE_DIM

    m_virtual_stars = {
        st_i for st_i in m_map if 0 <= st_i < mol.GetNumAtoms() and mol.GetAtomWithIdx(st_i).GetAtomicNum() == 0 and mol.GetAtomWithIdx(st_i).GetDegree() == 0
    }

    for ai, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        sym = a.GetSymbol()
        if z == 0:
            raw_counts[13] += 1  # Generic_Star
            lbl = normalize_markush_label(atom_labels[ai] if ai < len(atom_labels) else "")
            if lbl.startswith("c:"):
                lbl = lbl[2:]
            kind = classify_generic_label(lbl, "a")
            if kind == "metal_l":
                presence[IDX_GENERIC_M] = 1.0
            else:
                presence[IDX_GENERIC_R] = 1.0
            continue

        if 1 <= z <= 96:
            presence[z - 1] = 1.0
        if sym in COUNT_ELEM_SLOTS:
            raw_counts[COUNT_ELEM_SLOTS[sym]] += 1
        elif sym not in _NONMETAL_SYMS:
            raw_counts[12] += 1  # Metal_Total

    # Also detect implicit/explicit H presence (`Z = 1`) for completeness
    if any((a.GetTotalNumHs() > 0 or a.GetAtomicNum() == 1) for a in mol.GetAtoms() if a.GetAtomicNum() > 0):
        presence[0] = 1.0

    raw_counts[14] = mol.GetRingInfo().NumRings()
    frags = Chem.GetMolFrags(mol, sanitizeFrags=False)
    # Exclude virtual disconnected `m:` stars from `Num_Fragments` so single ring-Markush molecules have Num_Fragments = 1!
    real_frags = sum(1 for fr in frags if not (len(fr) == 1 and fr[0] in m_virtual_stars))
    raw_counts[15] = max(1, real_frags) if mol.GetNumAtoms() > 0 else 0

    counts_log1p = [round(math.log1p(v), 4) for v in raw_counts]
    return counts_log1p, presence


def build_grounded_target_beta(
    canon_smiles: str,
    graph: Optional[dict],
    width: int,
    height: int,
) -> Tuple[str, Optional[List[Tuple[float, float]]], str]:
    """Beta wrapper around `build_grounded_target_from_molscribe` guaranteeing 100% `expand_odan_beta_esmiles` parity."""
    esmi, coords, mode = build_grounded_target_from_molscribe(canon_smiles, graph, width, height)
    if mode == "spatial_superatom":
        ref_mol = Chem.MolFromSmiles(canon_smiles.split(" |")[0])
        ref_iso = Chem.MolToSmiles(ref_mol, isomericSmiles=True) if ref_mol is not None else ""
        if expand_odan_beta_esmiles(esmi) != ref_iso:
            # Reserved generic symbol (e.g. 'Z') collided with concrete abbreviation -> emit skeletal without ambiguous <a>
            esmi_ng, coords_ng, mode_ng = build_grounded_target_from_molscribe(canon_smiles, None, width, height)
            return esmi_ng, coords_ng, mode_ng
    return esmi, coords, mode


def canonical_markush_signature(esmi_or_cxsmiles: str, keep_stereo: bool = True) -> Optional[str]:
    """Automorphism-invariant canonical graph signature for concrete + Markush (`<a>`, `<r>`, `<c>`, `<d>`) molecules.

    Encodes every generic vertex `*` label and positional `m:` ring attachment via deterministic CRC32 isotopes
    before RDKit canonicalization so symmetric automorphisms (e.g. `1,4-(R1,R2)` == `1,4-(R2,R1)` or symmetric porphyrins)
    produce identical signatures while regioisomers (`1,2` vs `1,3` vs `1,4`, or pyrrole `<r>` vs benzene `<r>`) remain distinct.
    """
    cx = (
        expand_odan_beta_esmiles(esmi_or_cxsmiles)
        if ("<sep>" in esmi_or_cxsmiles or esmi_or_cxsmiles.startswith(("<ord:",)))
        else esmi_or_cxsmiles
    )
    if not cx:
        return None
    core, labels, m_map = _parse_cxsmiles_parts(cx)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(core, params)
    if mol is None:
        return None

    m_stars = {
        st_i
        for st_i in m_map
        if 0 <= st_i < mol.GetNumAtoms() and mol.GetAtomWithIdx(st_i).GetAtomicNum() == 0 and mol.GetAtomWithIdx(st_i).GetDegree() == 0
    }

    work = Chem.RWMol()
    old_to_w: Dict[int, int] = {}
    label_legend: Dict[int, str] = {}

    for oi in range(mol.GetNumAtoms()):
        if oi in m_stars:
            continue
        src = mol.GetAtomWithIdx(oi)
        na = Chem.Atom(src.GetAtomicNum())
        na.SetFormalCharge(src.GetFormalCharge())
        na.SetIsAromatic(src.GetIsAromatic())
        if keep_stereo:
            na.SetChiralTag(src.GetChiralTag())
        na.SetNumExplicitHs(src.GetNumExplicitHs())
        na.SetNoImplicit(src.GetNoImplicit())
        iso_val = src.GetIsotope()
        raw_l = normalize_markush_label(labels[oi]) if oi < len(labels) and labels[oi] else ""
        if src.GetAtomicNum() == 0 and raw_l and raw_l not in ("<dum>", "_AP"):
            iso_val = 1000 + (zlib.crc32(raw_l.encode("utf-8")) % 50000)
            label_legend[iso_val] = raw_l
        na.SetIsotope(iso_val)
        ni = work.AddAtom(na)
        work.GetAtomWithIdx(ni).SetIntProp("_oi", oi)
        old_to_w[oi] = ni

    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in old_to_w and v in old_to_w:
            work.AddBond(old_to_w[u], old_to_w[v], b.GetBondType())
            bo = work.GetBondBetweenAtoms(old_to_w[u], old_to_w[v])
            bo.SetIsAromatic(b.GetIsAromatic())
            if keep_stereo:
                bo.SetStereo(b.GetStereo())

    # Sanitize & remove explicit Hs on the real chemical graph FIRST (before attaching virtual `m:` ring hubs,
    # because `Chem.SanitizeMol`/`Kekulize` throws `KekulizeException` on monocyclic aromatic `c1ccccc1` with 6 `hub -> c` bonds!).
    try:
        Chem.SanitizeMol(work)
        clean_mol = Chem.RemoveHs(work)
    except Exception:
        return None

    clean = Chem.RWMol(clean_mol)
    oi_to_c = {
        int(clean.GetAtomWithIdx(ci).GetIntProp("_oi")): ci
        for ci in range(clean.GetNumAtoms())
        if clean.GetAtomWithIdx(ci).HasProp("_oi")
    }
    for st_i in sorted(m_stars):
        rl = normalize_markush_label(labels[st_i] if st_i < len(labels) and labels[st_i] else "R")
        ring_c = sorted({oi_to_c[x] for x in m_map[st_i] if x in oi_to_c})
        if not ring_c:
            continue
        hub = Chem.Atom(0)
        h_iso = 52000 + (zlib.crc32(f"m:{rl}".encode("utf-8")) % 12000)
        hub.SetIsotope(h_iso)
        label_legend[h_iso] = f"m:{rl}"
        hi = clean.AddAtom(hub)
        for r_ci in ring_c:
            clean.AddBond(hi, r_ci, Chem.BondType.DATIVE)

    try:
        clean.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(clean)
        smi_sig = Chem.MolToSmiles(clean, isomericSmiles=keep_stereo)
        leg_str = ";".join(f"{k}={v}" for k, v in sorted(label_legend.items()))
        return f"{smi_sig}||{leg_str}" if leg_str else smi_sig
    except Exception:
        return None


def is_chemically_valid_cxsmiles(cx_smi: str) -> bool:
    """Strict RDKit valence check extended to CXSMILES `m:` positional ring substituents.

    RDKit `SanitizeMol` validates covalent valences on core bonds, but ignores `m:` metadata;
    a ring with `avail_H < k` cannot chemically accept `k` floating substituents without violating valence.
    """
    if not cx_smi:
        return False
    core, _, m_map = _parse_cxsmiles_parts(cx_smi)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(core, params)
    if mol is None:
        return False
    if m_map:
        m_stars = {
            st_i
            for st_i in m_map
            if 0 <= st_i < mol.GetNumAtoms()
            and mol.GetAtomWithIdx(st_i).GetAtomicNum() == 0
            and mol.GetAtomWithIdx(st_i).GetDegree() == 0
        }
        ring_demand = Counter(tuple(sorted(m_map[st_i])) for st_i in m_stars)
        for r_tup, k_req in ring_demand.items():
            avail_h = sum(mol.GetAtomWithIdx(ai).GetTotalNumHs() for ai in r_tup if 0 <= ai < mol.GetNumAtoms())
            if avail_h < k_req:
                return False
    return True


_PT_CACHE = Chem.GetPeriodicTable()
_METAL_PRESENCE_IDXS: Tuple[int, ...] = tuple(
    z - 1 for z in range(1, 97) if _PT_CACHE.GetElementSymbol(z) not in _NONMETAL_SYMS
)


def select_order_prefix(
    head_c16: Optional[Sequence[float]],
    head_p98_prob: Optional[Sequence[float]],
    metal_thr: float = 0.45,
    gen_m_thr: float = 0.50,
    metal_prob_thr: float = 0.65,
) -> str:
    """Unified production auto-router: chooses `<ord:canon>` for organometallics & generic-metal Markush, `<ord:spatial>` otherwise.

    Checks `metal_cnt` (`c16[12]`), generic metal presence (`p98[IDX_GENERIC_M]`), AND max individual
    metal presence probability (`p98[Z]`, catching bondless floating-metal sandwiches like `Ru+` with low local density).
    Calibrated strictly on `cal_*` + `val_org_general` (`0.65` gives 183/183 `cal_met` recall and `0` added organic FP).
    """
    if head_c16 is not None and len(head_c16) > 12:
        metal_cnt = max(0.0, math.expm1(float(head_c16[12])))
        if metal_cnt >= metal_thr:
            return PREFIX_CANON
    if head_p98_prob is not None:
        n_p = len(head_p98_prob)
        if n_p > IDX_GENERIC_M and float(head_p98_prob[IDX_GENERIC_M]) >= gen_m_thr:
            return PREFIX_CANON
        if metal_prob_thr < 1.0 and n_p >= 96:
            if max(float(head_p98_prob[i]) for i in _METAL_PRESENCE_IDXS) >= metal_prob_thr:
                return PREFIX_CANON
    return PREFIX_SPATIAL


def compute_ion_charge_target(cx_smi: str, is_soft_flag: bool = False) -> Tuple[int, float]:
    """Return `(class_idx, supervision_mask)` for `IonChargeHead`:
    `0` = net negative (`net_q < 0`), `1` = net neutral (`net_q == 0`), `2` = net positive (`net_q > 0`).
    `mask = 0.0` when `is_soft_flag` (e.g., bracket-less drawn cations) or unparseable.
    """
    if is_soft_flag or not cx_smi:
        return 1, 0.0
    core = cx_smi.split(" |")[0].strip()
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        return 1, 0.0
    net_q = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    if net_q < 0:
        return 0, 1.0
    if net_q > 0:
        return 2, 1.0
    return 1, 1.0


def compute_ring_r_xy_distance(
    raw_esmiles: str,
    token_ids: Sequence[int],
    xy_trace: Sequence[Tuple[float, float]],
    tok: OdanBetaTokenizer,
) -> float:
    """Compute 2D grounding distance `sum ||pred_xy(<r>) - centroid_xy(Ring_k)||_2` for `<r>` ring tags.

    Uses the exact atom-token coordinates predicted by `CoordConfHead` during decoding (`0` extra models).
    Returns `0.0` if no `<r>` tags are present or if alignment cannot be extracted.
    """
    if "<r>" not in raw_esmiles or "<sep>" not in raw_esmiles:
        return 0.0
    _p_res = strip_ord_prefix(raw_esmiles)
    s_no_pref = _p_res[1] if isinstance(_p_res, tuple) else _p_res
    base_smi, meta = s_no_pref.split("<sep>", 1)
    ring_matches = list(re.finditer(r"<r>([0-9,]+):([^<]+)</r>", meta))
    if not ring_matches:
        return 0.0
    mol = Chem.MolFromSmiles(base_smi)
    if mol is None:
        return 0.0
    rings = [list(r) for r in mol.GetRingInfo().AtomRings()]
    if not rings:
        return 0.0

    # Map decoded token sequence to `(atom_xy_list, ring_tag_xy_list)`
    id2t = tok.id2tok
    sep_id = tok.tok2id.get("<sep>", -1)
    r_open_id = tok.tok2id.get("<r>", -1)

    # Align atom tokens before <sep> using character offsets matching `smiles_atom_spans`
    spans = smiles_atom_spans(base_smi)
    if len(spans) != mol.GetNumAtoms():
        return 0.0
    atom_xy: List[Optional[Tuple[float, float]]] = [None] * mol.GetNumAtoms()
    ring_xy: List[Tuple[float, float]] = []

    char_pos = 0
    span_i = 0
    in_meta = False
    for tid, xy in zip(token_ids, xy_trace):
        if tid in (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id):
            continue
        t_str = id2t.get(int(tid), "")
        if t_str in (PREFIX_SPATIAL, PREFIX_CANON):
            continue
        if tid == sep_id or t_str == "<sep>":
            in_meta = True
            continue
        if not in_meta:
            t_len = len(t_str)
            while span_i < len(spans) and spans[span_i][1] <= char_pos:
                span_i += 1
            if span_i < len(spans) and spans[span_i][0] <= char_pos < spans[span_i][1]:
                if atom_xy[span_i] is None:
                    atom_xy[span_i] = (float(xy[0]), float(xy[1]))
            char_pos += t_len
        else:
            if tid == r_open_id or t_str == "<r>":
                ring_xy.append((float(xy[0]), float(xy[1])))

    if not ring_xy:
        return 0.0

    total_dist = 0.0
    for m_r, r_xy in zip(ring_matches, ring_xy):
        r_idxs = [int(x) for x in m_r.group(1).split(",") if x.isdigit()]
        best_d = None
        for ri in r_idxs:
            if 0 <= ri < len(rings):
                pts = [atom_xy[ai] for ai in rings[ri] if 0 <= ai < len(atom_xy) and atom_xy[ai] is not None]
                if pts:
                    cx = sum(p[0] for p in pts) / len(pts)
                    cy = sum(p[1] for p in pts) / len(pts)
                    d = math.hypot(r_xy[0] - cx, r_xy[1] - cy)
                    if best_d is None or d < best_d:
                        best_d = d
        if best_d is not None:
            total_dist += best_d
    return total_dist


def pure_chem_head_score(
    cand_cx: str,
    head_c16: Optional[Sequence[float]],
    head_p98_prob: Optional[Sequence[float]],
    w_carbon: float = 0.25,
    head_ion_charge_probs: Optional[Sequence[float]] = None,
    w_ion_charge: float = 0.35,
    q_conf_thresh: float = 0.85,
) -> Tuple[float, bool]:
    """Zero-heuristic heteroscedastic alignment across 16 `ChemGraphHead` counts + 98 presence probs + optional `IonChargeHead`."""
    if not head_c16 or not head_p98_prob:
        return 0.0, False
    c16_s, p98_s = compute_chem_graph_targets(cand_cx)
    pen = 0.0
    veto = False

    # 1. Poisson-scaled discrepancy `|pred - smi| / sqrt(1 + max(pred, smi))` across all 16 channels
    #    (downweighting C=1 by `w_carbon` so noisy carbon counts on 60-atom complexes never drown exact heteroatoms!)
    for sl in range(COUNT_DIM_BETA):
        pred_n = max(0.0, math.expm1(float(head_c16[sl])))
        smi_n = max(0.0, math.expm1(float(c16_s[sl])))
        diff = abs(pred_n - smi_n)
        std = math.sqrt(1.0 + max(pred_n, smi_n))
        ch_w = w_carbon if sl == 1 else 1.0
        pen += ch_w * (diff / std)
        if sl not in (1, 13, 14) and max(pred_n, smi_n) <= 8.0 and diff >= 0.80:
            veto = True

    # 2. Universal 98-way Element + Generic R/M binary cross-entropy discrepancy (skipping H=0 and C=5)
    for z_idx in range(1, PRESENCE_DIM):
        if z_idx == 5:
            continue
        p_el = min(0.9999, max(0.0001, float(head_p98_prob[z_idx])))
        has_el = p98_s[z_idx] > 0.5
        if has_el and p_el < 0.5:
            pen += -math.log(p_el) * 0.35
            if p_el <= 0.08:
                veto = True
        elif (not has_el) and p_el > 0.5:
            pen += -math.log(1.0 - p_el) * 0.35
            if p_el >= 0.85:
                veto = True

    # 3. Optional `IonChargeHead` (3-class [neg, neutral, pos]): soft penalty ONLY when visually confident (`max_p >= 0.85`)
    if head_ion_charge_probs is not None and len(head_ion_charge_probs) == 3 and w_ion_charge > 0.0:
        max_cp = max(float(x) for x in head_ion_charge_probs)
        if max_cp >= q_conf_thresh:
            cls_cand, ok_mask = compute_ion_charge_target(cand_cx, is_soft_flag=False)
            if ok_mask > 0.5:
                p_cand = min(0.9999, max(0.0001, float(head_ion_charge_probs[cls_cand])))
                if p_cand < 0.25:
                    pen += w_ion_charge * (-math.log(p_cand))

    return pen, veto



