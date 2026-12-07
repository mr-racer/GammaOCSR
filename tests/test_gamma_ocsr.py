"""Offline unit tests for GammaOCSR inference components (no checkpoint or GPU required)."""
from __future__ import annotations

import numpy as np
from rdkit import Chem

from gamma_ocsr import (
    OdanBetaTokenizer,
    cxsmiles_to_smiles_and_molfile,
    expand_odan_beta_esmiles,
    extract_graph_from_esmiles,
    rerank_beams,
    resolve_abbreviation_to_star,
)
from gamma_ocsr.remote import decode_image, encode_image


def test_bundled_abbreviations_load():
    # From MolScribe table + explicit overrides + MolParser CSV
    assert resolve_abbreviation_to_star("OTBS", n_attach=1) is not None
    assert resolve_abbreviation_to_star("CO2Et", n_attach=1) is not None
    assert resolve_abbreviation_to_star("PPh3", n_attach=1, is_dative=True) is not None
    assert resolve_abbreviation_to_star("PF6-", n_attach=0) is not None


def test_vertex_markush_smiles_and_molfile_aliases():
    cx = expand_odan_beta_esmiles("<ord:spatial>*OC(C=C)C(*)O<sep><a>0:R</a><a>1:R1</a>")
    assert cx is not None and "|$" in cx
    smi, molfile, is_ring = cxsmiles_to_smiles_and_molfile(cx)
    assert is_ring is False
    assert " |" not in smi
    assert smi.count("*") == 2
    assert "\nA " in molfile
    assert "R1" in molfile


def test_ring_markush_attaches_star_without_dot():
    cx = expand_odan_beta_esmiles("<ord:spatial>c1ccccc1<sep><r>0:R1</r>")
    assert cx is not None and "m:" in cx
    smi, molfile, is_ring = cxsmiles_to_smiles_and_molfile(cx)
    assert is_ring is True
    assert " |" not in smi
    assert "." not in smi  # clean_smiles cannot strip '*' via dot-splitting!
    assert "*" in smi
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    assert any(a.GetAtomicNum() == 0 for a in mol.GetAtoms())
    assert "\nA " in molfile


def test_extract_graph_from_esmiles_inverts_rx_ry_and_preserves_labels():
    tok = OdanBetaTokenizer()
    esmi = "<ord:spatial>c1ccccc1*<sep><a>0:R1</a>"
    # Simulate crop 200x100 with rx=0.8, ry=0.9
    orig_coords = [(0.1 + 0.1 * i, 0.2 + 0.05 * i) for i in range(7)]
    scaled_coords = [(x * 0.8, y * 0.9) for x, y in orig_coords]
    ids, _, cxy = tok.encode_with_coords(esmi, scaled_coords)
    conf = [0.95] * len(ids)

    atoms, bonds = extract_graph_from_esmiles(
        raw_esmiles=esmi,
        token_ids=ids,
        xy_trace=cxy,
        conf_trace=conf,
        width=200,
        height=100,
        rx=0.8,
        ry=0.9,
        tok=tok,
    )
    assert len(atoms) == 7
    assert len(bonds) == 7
    assert atoms[6]["atom_symbol"] == "[R1]"
    assert abs(atoms[0]["px"] - 20.0) < 0.5
    assert abs(atoms[0]["py"] - 20.0) < 0.5
    assert abs(atoms[6]["px"] - 140.0) < 0.5
    assert abs(atoms[6]["py"] - 50.0) < 0.5


def test_rerank_beams_marginal_map_and_organometallic():
    tok = OdanBetaTokenizer()
    esmi_a = "<ord:spatial>CC(=O)O*<sep><a>0:Et</a>"
    esmi_b = "<ord:spatial>CCOC(C)=O<sep>"
    ids_a = tok.encode(esmi_a)
    ids_b = tok.encode(esmi_b)
    # Two equivalent synonyms should marginalize cleanly into ethyl acetate
    res = rerank_beams(
        [(esmi_a, 0.91, -0.15, ids_a), (esmi_b, 0.90, -0.16, ids_b)],
        tok,
    )
    assert res.cxsmiles == "CCOC(C)=O"
    assert not res.is_metal
    assert not res.is_markush


def test_remote_encode_decode_roundtrip():
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[5:15, 10:20] = [12, 34, 56]
    b64 = encode_image(img)
    dec = decode_image(b64)
    assert dec.shape == img.shape
    assert np.array_equal(dec, img)
