"""Deterministic E-SMILES + <a> Superatom Tokenizer with Exact 1-to-1 Atom-Coordinate Alignment for ODAN-OCSR."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

from .spatial_esmiles import PREFIX_CANON, PREFIX_SPATIAL, smiles_atom_spans, strip_ord_prefix

SPECIAL_TOKENS = [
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
    "|Sg:",
]

TWO_LETTER_ELEMENTS = [
    "Cl", "Br",
    "He", "Li", "Be", "Ne", "Na", "Mg", "Al", "Si", "Ar", "Ca",
    "Sc", "Ti", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Kr",
    "Rb", "Sr", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "Np", "Pu",
]

MULTI_SMILES_TOKENS = ["->", "<-", "@@"] + [f"%{i}" for i in range(10, 40)] + TWO_LETTER_ELEMENTS

ASCII_CHARS = [chr(c) for c in range(33, 127)]  # All printable non-space ASCII


class OdanTokenizer:
    """Zero-UNK chemical + character tokenizer with exact atom-closing token alignment for `(x_t, y_t)` supervision."""

    def __init__(self):
        vocab: List[str] = []
        seen = set()
        for tok in SPECIAL_TOKENS + MULTI_SMILES_TOKENS + ASCII_CHARS:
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

        # Multi-char SMILES tokens sorted longest-first for greedy scan inside SMILES body
        self._smiles_multi = sorted(MULTI_SMILES_TOKENS, key=lambda x: (-len(x), x))
        self._ext_tags = ["<a>", "</a>", "<r>", "</r>", "|Sg:"]

    def __len__(self) -> int:
        return len(self.vocab)

    def _tokenize_smiles_with_spans(self, smi: str) -> List[Tuple[int, int, int]]:
        """Return list of `(token_id, char_start, char_end)` for SMILES backbone."""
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
                    # Two-letter elements other than Cl/Br only appear inside [...] in SMILES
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
        """Character-level tokenization inside `<a>idx:Label</a>` so ANY abbreviation/formula is 100% UNK-free."""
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
        """Encode `esmi` -> `(token_ids, coord_mask, coord_xy)` including `<bos>` and `<eos>`.

        `coord_mask[t]` is True on the **target prediction position** corresponding to the closing token
        of each SMILES atom span `k = 0 .. N_atoms - 1`!
        Specifically: if `token_ids[t]` is the closing token of atom `k`, then during teacher forcing
        step `t - 1` (which predicts `token_ids[t]`) receives `coord_xy[t] = atom_coords[k]`.
        """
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
            if ext:
                ids.extend(self._tokenize_extension(ext))
        ids.append(self.eos_token_id)

        coord_mask = [False] * len(ids)
        coord_xy = [(0.0, 0.0)] * len(ids)

        if atom_coords is not None:
            spans = smiles_atom_spans(base_smi)
            if len(spans) == len(atom_coords):
                # Map final char index `end_k - 1` of each atom span to its token position in `ids`
                char_end_to_tok_pos = {}
                for local_t, (_, cs, ce) in enumerate(smi_toks):
                    for c_pos in range(cs, ce):
                        char_end_to_tok_pos[c_pos] = smi_offset + local_t
                for k, (_, span_end) in enumerate(spans):
                    t_pos = char_end_to_tok_pos[span_end - 1]
                    coord_mask[t_pos] = True
                    coord_xy[t_pos] = (float(atom_coords[k][0]), float(atom_coords[k][1]))

        return ids, coord_mask, coord_xy

    def encode(self, esmi: str) -> List[int]:
        ids, _, _ = self.encode_with_coords(esmi, None)
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        pieces: List[str] = []
        for idx in ids:
            i = int(idx)
            if i == self.eos_token_id:
                break
            if skip_special and i in (self.pad_token_id, self.bos_token_id):
                continue
            pieces.append(self.id2tok[i])
        return "".join(pieces)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"vocab": self.vocab}, ensure_ascii=False, indent=2), encoding="utf-8")
