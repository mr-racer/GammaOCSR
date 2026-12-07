"""Unified deterministic superatom, abbreviation, and stoichiometric chain formula resolver for ODAN-OCSR.

Combines:
1. MolScribe's validated ABBREVIATIONS_BY_ATTACH (indexed by attachment bond count n_attach = 0, 1, 2, 3)
2. MolParser's E-SMILES abbreviation table (abbrevs_example.csv)
3. Organometallic & protecting-group shorthand (OTBS, OTIPS, OTBDPS, OTES, Bpin, PAd2, PCy2, PtBu2, Dipp, Mes*, etc.)
4. Universal generative formula parser for arbitrary homologous chains & linkers:
   - C{n}H{2n+1}, n-C{n}H{2n+1}, H{2n+1}C{n}
   - C{n}F{2n+1}, F{2n+1}C{n}, (CF2){n}F, (CF2){n}CF3, (CF2){n}H
   - OC{n}H{2n+1}, SC{n}H{2n+1}, CO2C{n}H{2n+1}, COOC{n}H{2n+1}, COC{n}H{2n+1}
   - (CH2){n}{Tail} / {Tail}(CH2){n} / [CH2]{n}{Tail} (n_attach=1) and (CH2){n} / (CF2){n} / (CH2CH2O){n} (n_attach=2)
   - Condensed multi-group carbons such as C(NO2)2F, C(NO2)3, C(CH3)3, Si(CH3)3, N(CH3)2, N(C2H5)2
"""
from __future__ import annotations

import csv
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Dict, Optional, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉−–—", "0123456789---")

# Explicit high-priority overrides & organometallic/protecting groups
# Convention: attachment site(s) carry radical electron(s) matching MolScribe's convention, OR explicit '*' dummy atoms!
# Here we normalize everything internally to explicit dummy-star SMILES:
#   n_attach == 1 -> SMILES containing exactly 1 '*' atom (with single/double/triple bond to attachment atom)
#   n_attach == 2 -> SMILES containing exactly 2 '*' atoms (e.g. '*CCCCCC*' or '*C(=O)*')
# Standalone disconnected counterions & common solvates (`n_attach == 0`, no `*` atoms)
EXPLICIT_STAR_0: Dict[str, str] = {
    "PF6-": "F[P-](F)(F)(F)(F)F",
    "PF6": "F[P-](F)(F)(F)(F)F",
    "BF4-": "F[B-](F)(F)F",
    "BF4": "F[B-](F)(F)F",
    "OTf-": "O=S(=O)([O-])C(F)(F)F",
    "TfO-": "O=S(=O)([O-])C(F)(F)F",
    "ClO4-": "[O-][Cl+3]([O-])([O-])[O-]",
    "SbF6-": "F[Sb-](F)(F)(F)(F)F",
    "AsF6-": "F[As-](F)(F)(F)(F)F",
    "NTf2-": "O=S(=O)(C(F)(F)F)[N-]S(=O)(=O)C(F)(F)F",
    "BPh4-": "c1ccc([B-](c2ccccc2)(c2ccccc2)c2ccccc2)cc1",
    "BC6F5_4-": "Fc1c(F)c(F)c([B-](c2c(F)c(F)c(F)c(F)c2F)(c2c(F)c(F)c(F)c(F)c2F)c2c(F)c(F)c(F)c(F)c2F)c(F)c1F",
    "B(C6F5)4-": "Fc1c(F)c(F)c([B-](c2c(F)c(F)c(F)c(F)c2F)(c2c(F)c(F)c(F)c(F)c2F)c2c(F)c(F)c(F)c(F)c2F)c(F)c1F",
    "BArF-": "FC(F)(F)c1cc([B-](c2cc(C(F)(F)F)cc(C(F)(F)F)c2)(c2cc(C(F)(F)F)cc(C(F)(F)F)c2)c2cc(C(F)(F)F)cc(C(F)(F)F)c2)cc(C(F)(F)F)c1",
    "NO3-": "O=[N+]([O-])[O-]",
    "OMs-": "CS(=O)(=O)[O-]",
    "MsO-": "CS(=O)(=O)[O-]",
    "OTs-": "Cc1ccc(S(=O)(=O)[O-])cc1",
    "TsO-": "Cc1ccc(S(=O)(=O)[O-])cc1",
    "TFA-": "O=C([O-])C(F)(F)F",
    "OAc-": "CC(=O)[O-]",
    "AcO-": "CC(=O)[O-]",
}

# Monodentate neutral dative donor ligands (`n_attach == 1` via `donor -> *` dative bond to metal)
DATIVE_STAR_1: Dict[str, str] = {
    "PPh3": "[P](c1ccccc1)(c1ccccc1)(c1ccccc1)->*", "Ph3P": "[P](c1ccccc1)(c1ccccc1)(c1ccccc1)->*",
    "PCy3": "[P](C1CCCCC1)(C1CCCCC1)(C1CCCCC1)->*", "Cy3P": "[P](C1CCCCC1)(C1CCCCC1)(C1CCCCC1)->*",
    "PoTol3": "[P](c1ccccc1C)(c1ccccc1C)(c1ccccc1C)->*", "P(o-Tol)3": "[P](c1ccccc1C)(c1ccccc1C)(c1ccccc1C)->*",
    "PpTol3": "[P](c1ccc(C)cc1)(c1ccc(C)cc1)(c1ccc(C)cc1)->*", "P(p-Tol)3": "[P](c1ccc(C)cc1)(c1ccc(C)cc1)(c1ccc(C)cc1)->*",
    "POPh3": "[P](Oc1ccccc1)(Oc1ccccc1)(Oc1ccccc1)->*", "P(OPh)3": "[P](Oc1ccccc1)(Oc1ccccc1)(Oc1ccccc1)->*",
    "PnBu3": "[P](CCCC)(CCCC)(CCCC)->*", "PBu3": "[P](CCCC)(CCCC)(CCCC)->*",
    "PtBu3": "[P](C(C)(C)C)(C(C)(C)C)(C(C)(C)C)->*", "tBu3P": "[P](C(C)(C)C)(C(C)(C)C)(C(C)(C)C)->*",
    "PiPr3": "[P](C(C)C)(C(C)C)(C(C)C)->*", "iPr3P": "[P](C(C)C)(C(C)C)(C(C)C)->*",
    "PPh2Me": "[P](C)(c1ccccc1)(c1ccccc1)->*", "MePPh2": "[P](C)(c1ccccc1)(c1ccccc1)->*",
    "PMe2Ph": "[P](C)(C)(c1ccccc1)->*", "PhPMe2": "[P](C)(C)(c1ccccc1)->*",
    "POEt3": "[P](OCC)(OCC)(OCC)->*", "P(OEt)3": "[P](OCC)(OCC)(OCC)->*",
    "POMe3": "[P](OC)(OC)(OC)->*", "P(OMe)3": "[P](OC)(OC)(OC)->*",
    "PEt3": "[P](CC)(CC)(CC)->*", "Et3P": "[P](CC)(CC)(CC)->*",
    "PMe3": "[P](C)(C)(C)->*", "Me3P": "[P](C)(C)(C)->*",
    "AsPh3": "[As](c1ccccc1)(c1ccccc1)(c1ccccc1)->*",
    "Py": "c1cc[n](->*)cc1", "py": "c1cc[n](->*)cc1",
    "THF": "C1CC[O](->*)C1",
    "SMe2": "[S](C)(C)->*",
    "NCMe": "CC#[N]->*", "MeCN": "CC#[N]->*",
}

EXPLICIT_STAR_1: Dict[str, str] = {
    "Me": "*C", "CH3": "*C", "H3C": "*C",
    "Et": "*CC", "C2H5": "*CC", "H5C2": "*CC",
    "Pr": "*CCC", "nPr": "*CCC", "n-Pr": "*CCC",
    "iPr": "*C(C)C", "i-Pr": "*C(C)C", "Pri": "*C(C)C",
    "Bu": "*CCCC", "nBu": "*CCCC", "n-Bu": "*CCCC",
    "iBu": "*CC(C)C", "i-Bu": "*CC(C)C",
    "sBu": "*C(C)CC", "s-Bu": "*C(C)CC", "sec-Bu": "*C(C)CC",
    "tBu": "*C(C)(C)C", "t-Bu": "*C(C)(C)C", "tert-Bu": "*C(C)(C)C", "But": "*C(C)(C)C",
    "Pent": "*CCCCC", "n-Pent": "*CCCCC", "Am": "*CCCCC",
    "Hex": "*CCCCCC", "n-Hex": "*CCCCCC",
    "Hept": "*CCCCCCC", "n-Hept": "*CCCCCCC",
    "Oct": "*CCCCCCCC", "n-Oct": "*CCCCCCCC",
    "Non": "*CCCCCCCCC", "n-Non": "*CCCCCCCCC",
    "Dec": "*CCCCCCCCCC", "n-Dec": "*CCCCCCCCCC",
    "Undec": "*CCCCCCCCCCC", "Dodec": "*CCCCCCCCCCCC",
    "Cy": "*C1CCCCC1", "c-Hex": "*C1CCCCC1", "cHex": "*C1CCCCC1",
    "cPr": "*C1CC1", "c-Pr": "*C1CC1",
    "cBu": "*C1CCC1", "c-Bu": "*C1CCC1",
    "cPent": "*C1CCCC1", "c-Pent": "*C1CCCC1",
    "Ad": "*C12CC3CC(CC(C3)C1)C2", "1-Ad": "*C12CC3CC(CC(C3)C1)C2",
    "Ph": "*c1ccccc1", "C6H5": "*c1ccccc1", "H5C6": "*c1ccccc1",
    "C6F5": "*c1c(F)c(F)c(F)c(F)c1F", "F5C6": "*c1c(F)c(F)c(F)c(F)c1F",
    "ArF": "*c1cc(C(F)(F)F)cc(C(F)(F)F)c1",
    "Mes": "*c1c(C)cc(C)cc1C",
    "Mes*": "*c1c(C(C)(C)C)cc(C(C)(C)C)cc1C(C)(C)C",
    "Dipp": "*c1c(C(C)C)cccc1C(C)C", "DIPP": "*c1c(C(C)C)cccc1C(C)C",
    "Dep": "*c1c(CC)cccc1CC",
    "Xyl": "*c1c(C)cccc1C",
    "o-Tol": "*c1ccccc1C", "m-Tol": "*c1cccc(C)c1", "p-Tol": "*c1ccc(C)cc1", "Tol": "*c1ccc(C)cc1",
    "PMP": "*c1ccc(OC)cc1",
    "Bn": "*Cc1ccccc1", "CH2Ph": "*Cc1ccccc1", "PhCH2": "*Cc1ccccc1",
    "PMB": "*Cc1ccc(OC)cc1", "MPM": "*Cc1ccc(OC)cc1",
    "Tr": "*C(c1ccccc1)(c1ccccc1)c1ccccc1", "Trt": "*C(c1ccccc1)(c1ccccc1)c1ccccc1", "CPh3": "*C(c1ccccc1)(c1ccccc1)c1ccccc1",
    "TrtS": "*SC(c1ccccc1)(c1ccccc1)c1ccccc1", "STrt": "*SC(c1ccccc1)(c1ccccc1)c1ccccc1", "STr": "*SC(c1ccccc1)(c1ccccc1)c1ccccc1",
    "TrtO": "*OC(c1ccccc1)(c1ccccc1)c1ccccc1", "OTrt": "*OC(c1ccccc1)(c1ccccc1)c1ccccc1", "OTr": "*OC(c1ccccc1)(c1ccccc1)c1ccccc1",
    "OMe": "*OC", "MeO": "*OC", "OCH3": "*OC", "H3CO": "*OC",
    "OEt": "*OCC", "EtO": "*OCC", "OC2H5": "*OCC", "H5C2O": "*OCC",
    "OPr": "*OCCC", "PrO": "*OCCC", "OiPr": "*OC(C)C", "iPrO": "*OC(C)C", "i-PrO": "*OC(C)C",
    "OBu": "*OCCCC", "BuO": "*OCCCC", "OtBu": "*OC(C)(C)C", "tBuO": "*OC(C)(C)C", "t-BuO": "*OC(C)(C)C",
    "OPh": "*Oc1ccccc1", "PhO": "*Oc1ccccc1",
    "OBn": "*OCc1ccccc1", "BnO": "*OCc1ccccc1",
    "OPMB": "*OCc1ccc(OC)cc1", "PMBO": "*OCc1ccc(OC)cc1",
    "OAc": "*OC(=O)C", "AcO": "*OC(=O)C",
    "OBz": "*OC(=O)c1ccccc1", "BzO": "*OC(=O)c1ccccc1",
    "OPiv": "*OC(=O)C(C)(C)C", "PivO": "*OC(=O)C(C)(C)C",
    "OTf": "*OS(=O)(=O)C(F)(F)F", "TfO": "*OS(=O)(=O)C(F)(F)F",
    "OMs": "*OS(=O)(=O)C", "MsO": "*OS(=O)(=O)C",
    "OTs": "*OS(=O)(=O)c1ccc(C)cc1", "TsO": "*OS(=O)(=O)c1ccc(C)cc1",
    "ONs": "*OS(=O)(=O)c1ccc([N+](=O)[O-])cc1", "NsO": "*OS(=O)(=O)c1ccc([N+](=O)[O-])cc1",
    "OTBS": "*O[Si](C)(C)C(C)(C)C", "TBSO": "*O[Si](C)(C)C(C)(C)C",
    "OTBDMS": "*O[Si](C)(C)C(C)(C)C", "TBDMSO": "*O[Si](C)(C)C(C)(C)C",
    "OTIPS": "*O[Si](C(C)C)(C(C)C)C(C)C", "TIPSO": "*O[Si](C(C)C)(C(C)C)C(C)C",
    "OTBDPS": "*O[Si](c1ccccc1)(c1ccccc1)C(C)(C)C", "TBDPSO": "*O[Si](c1ccccc1)(c1ccccc1)C(C)(C)C",
    "OTES": "*O[Si](CC)(CC)CC", "TESO": "*O[Si](CC)(CC)CC",
    "OTMS": "*O[Si](C)(C)C", "TMSO": "*O[Si](C)(C)C",
    "OMOM": "*OCOC", "MOMO": "*OCOC",
    "OMEM": "*OCOCCOC", "MEMO": "*OCOCCOC",
    "OTHP": "*OC1CCCCO1", "THPO": "*OC1CCCCO1",
    "OSEM": "*OCOCC[Si](C)(C)C", "SEMO": "*OCOCC[Si](C)(C)C",
    "TMS": "*[Si](C)(C)C", "SiMe3": "*[Si](C)(C)C", "Me3Si": "*[Si](C)(C)C",
    "TES": "*[Si](CC)(CC)CC", "SiEt3": "*[Si](CC)(CC)CC", "Et3Si": "*[Si](CC)(CC)CC",
    "TBS": "*[Si](C)(C)C(C)(C)C", "TBDMS": "*[Si](C)(C)C(C)(C)C",
    "TIPS": "*[Si](C(C)C)(C(C)C)C(C)C", "Si(iPr)3": "*[Si](C(C)C)(C(C)C)C(C)C",
    "TBDPS": "*[Si](c1ccccc1)(c1ccccc1)C(C)(C)C",
    "Ac": "*C(=O)C", "COMe": "*C(=O)C", "MeCO": "*C(=O)C",
    "Bz": "*C(=O)c1ccccc1", "COPh": "*C(=O)c1ccccc1", "PhCO": "*C(=O)c1ccccc1",
    "Piv": "*C(=O)C(C)(C)C",
    "Boc": "*C(=O)OC(C)(C)C", "t-Boc": "*C(=O)OC(C)(C)C",
    "Cbz": "*C(=O)OCc1ccccc1", "Z": "*C(=O)OCc1ccccc1",
    "Fmoc": "*C(=O)OCC1c2ccccc2-c2ccccc21",
    "Alloc": "*C(=O)OCC=C",
    "TFA": "*C(=O)C(F)(F)F", "COCF3": "*C(=O)C(F)(F)F", "F3CCO": "*C(=O)C(F)(F)F",
    "Tf": "*S(=O)(=O)C(F)(F)F", "SO2CF3": "*S(=O)(=O)C(F)(F)F", "F3CSO2": "*S(=O)(=O)C(F)(F)F",
    "Ms": "*S(=O)(=O)C", "SO2Me": "*S(=O)(=O)C", "MeSO2": "*S(=O)(=O)C",
    "Ts": "*S(=O)(=O)c1ccc(C)cc1", "Tos": "*S(=O)(=O)c1ccc(C)cc1",
    "Ns": "*S(=O)(=O)c1ccc([N+](=O)[O-])cc1",
    "CHO": "*C=O", "OHC": "*C=O",
    "COOH": "*C(=O)O", "HOOC": "*C(=O)O", "CO2H": "*C(=O)O", "HO2C": "*C(=O)O",
    "COOMe": "*C(=O)OC", "MeOOC": "*C(=O)OC", "CO2Me": "*C(=O)OC", "MeO2C": "*C(=O)OC", "CO2CH3": "*C(=O)OC", "H3CO2C": "*C(=O)OC",
    "COOEt": "*C(=O)OCC", "EtOOC": "*C(=O)OCC", "CO2Et": "*C(=O)OCC", "EtO2C": "*C(=O)OCC", "CO2C2H5": "*C(=O)OCC",
    "CF2COOEt": "*C(F)(F)C(=O)OCC", "CF2CO2Et": "*C(F)(F)C(=O)OCC", "CF2CO2Me": "*C(F)(F)C(=O)OC",
    "OSO2Py": "*OS(=O)(=O)c1ccccn1",
    "COOiPr": "*C(=O)OC(C)C", "CO2iPr": "*C(=O)OC(C)C", "iPrO2C": "*C(=O)OC(C)C",
    "COOtBu": "*C(=O)OC(C)(C)C", "CO2tBu": "*C(=O)OC(C)(C)C", "tBuO2C": "*C(=O)OC(C)(C)C", "t-BuO2C": "*C(=O)OC(C)(C)C",
    "COOBn": "*C(=O)OCc1ccccc1", "CO2Bn": "*C(=O)OCc1ccccc1", "BnO2C": "*C(=O)OCc1ccccc1",
    "CONH2": "*C(=O)N", "H2NCO": "*C(=O)N",
    "CONMe2": "*C(=O)N(C)C", "Me2NCO": "*C(=O)N(C)C",
    "CN": "*C#N", "NC": "*[N+]#[C-]",
    "NO2": "*[N+](=O)[O-]", "O2N": "*[N+](=O)[O-]",
    "N3": "*N=[N+]=[N-]",
    "CF3": "*C(F)(F)F", "F3C": "*C(F)(F)F",
    "CCl3": "*C(Cl)(Cl)Cl", "Cl3C": "*C(Cl)(Cl)Cl",
    "CHF2": "*C(F)F", "CF2H": "*C(F)F", "F2HC": "*C(F)F", "HF2C": "*C(F)F",
    "CH2F": "*CF", "CFH2": "*CF", "FH2C": "*CF",
    "OCF3": "*OC(F)(F)F", "F3CO": "*OC(F)(F)F", "CF3O": "*OC(F)(F)F",
    "OCHF2": "*OC(F)F", "OCF2H": "*OC(F)F", "CHF2O": "*OC(F)F", "CF2HO": "*OC(F)F", "F2HCO": "*OC(F)F",
    "SCF3": "*SC(F)(F)F", "F3CS": "*SC(F)(F)F", "CF3S": "*SC(F)(F)F",
    "SF5": "*S(F)(F)(F)(F)F", "F5S": "*S(F)(F)(F)(F)F",
    "Bpin": "*B1OC(C)(C)C(C)(C)O1", "BPin": "*B1OC(C)(C)C(C)(C)O1", "pinB": "*B1OC(C)(C)C(C)(C)O1",
    "B(OH)2": "*B(O)O", "(HO)2B": "*B(O)O",
    "SMe": "*SC", "MeS": "*SC", "SEt": "*SCC", "EtS": "*SCC", "SPh": "*Sc1ccccc1", "PhS": "*Sc1ccccc1",
    "NMe2": "*N(C)C", "Me2N": "*N(C)C", "NEt2": "*N(CC)CC", "Et2N": "*N(CC)CC",
    "NHBoc": "*NC(=O)OC(C)(C)C", "BocHN": "*NC(=O)OC(C)(C)C", "BocNH": "*NC(=O)OC(C)(C)C",
    "NHCbz": "*NC(=O)OCc1ccccc1", "CbzHN": "*NC(=O)OCc1ccccc1",
    "NHFmoc": "*NC(=O)OCC1c2ccccc2-c2ccccc21",
    "NHAc": "*NC(=O)C", "AcHN": "*NC(=O)C", "AcNH": "*NC(=O)C",
    "NHTs": "*NS(=O)(=O)c1ccc(C)cc1", "TsHN": "*NS(=O)(=O)c1ccc(C)cc1",
    "NHTf": "*NS(=O)(=O)C(F)(F)F", "TfHN": "*NS(=O)(=O)C(F)(F)F",
    "PPh2": "*P(c1ccccc1)c1ccccc1", "Ph2P": "*P(c1ccccc1)c1ccccc1",
    "PCy2": "*P(C1CCCCC1)C1CCCCC1", "Cy2P": "*P(C1CCCCC1)C1CCCCC1",
    "PiPr2": "*P(C(C)C)C(C)C", "iPr2P": "*P(C(C)C)C(C)C", "(iPr)2P": "*P(C(C)C)C(C)C", "P(iPr)2": "*P(C(C)C)C(C)C",
    "PtBu2": "*P(C(C)(C)C)C(C)(C)C", "tBu2P": "*P(C(C)(C)C)C(C)(C)C", "(tBu)2P": "*P(C(C)(C)C)C(C)(C)C", "P(tBu)2": "*P(C(C)(C)C)C(C)(C)C",
    "PAd2": "*P(C12CC3CC(CC(C3)C1)C2)C12CC3CC(CC(C3)C1)C2", "Ad2P": "*P(C12CC3CC(CC(C3)C1)C2)C12CC3CC(CC(C3)C1)C2", "P(Ad)2": "*P(C12CC3CC(CC(C3)C1)C2)C12CC3CC(CC(C3)C1)C2",
    "PMe2": "*P(C)C", "Me2P": "*P(C)C", "PEt2": "*P(CC)CC", "Et2P": "*P(CC)CC",
    "PO(OEt)2": "*P(=O)(OCC)OCC", "(EtO)2OP": "*P(=O)(OCC)OCC",
    "C(NO2)2F": "*C(F)([N+](=O)[O-])[N+](=O)[O-]", "FC(NO2)2": "*C(F)([N+](=O)[O-])[N+](=O)[O-]",
    "C(NO2)3": "*C([N+](=O)[O-])([N+](=O)[O-])[N+](=O)[O-]",
}


def _radical_smiles_to_star(smi: str, n_attach: int) -> Optional[str]:
    """Convert MolScribe radical-style SMILES (e.g. '[O]C' or '[CH2]CC') to explicit '*' SMILES ('*OC')."""
    if not smi or "*" in smi:
        return smi if (smi and smi.count("*") == n_attach) else None
    mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    rads = [(a.GetIdx(), a.GetNumRadicalElectrons()) for a in mol.GetAtoms() if a.GetNumRadicalElectrons() > 0]
    tot = sum(r for _, r in rads)
    if tot == 0 and mol.GetNumAtoms() > 0 and mol.GetAtomWithIdx(0).GetSymbol() in ("S", "P", "Se", "Te") and n_attach == 2:
        rads = [(0, 2)]
        tot = 2
    if tot != n_attach:
        return None
    rw = Chem.RWMol(mol)
    for idx, r in rads:
        at = rw.GetAtomWithIdx(idx)
        for _ in range(r):
            d = rw.AddAtom(Chem.Atom(0))
            rw.AddBond(idx, d, Chem.BondType.SINGLE)
        at.SetNumRadicalElectrons(0)
        if at.GetSymbol() != "C":
            at.SetNumExplicitHs(0)
            at.SetNoImplicit(False)
    try:
        Chem.SanitizeMol(rw)
        return Chem.MolToSmiles(rw, isomericSmiles=True)
    except Exception:
        return None


@lru_cache(maxsize=1)
def _merged_tables() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build merged (table_attach_1, table_attach_2) dictionaries from EXPLICIT + MolParser + MolScribe."""
    t1 = dict(EXPLICIT_STAR_1)
    t2: Dict[str, str] = {
        "CO": "*C(*)=O", "C=O": "*C(*)=O", "OC": "*C(*)=O",
        "SO2": "*S(*)(=O)=O", "O2S": "*S(*)(=O)=O",
        "SO": "*S(*)=O",
        "CH2": "*C*", "CF2": "*C(*)(F)F",
        "NBoc": "*N(*)C(=O)OC(C)(C)C", "BocN": "*N(*)C(=O)OC(C)(C)C",
        "NCbz": "*N(*)C(=O)OCc1ccccc1", "NTs": "*N(*)S(=O)(=O)c1ccc(C)cc1",
        "NAc": "*N(*)C(=O)C",
        "NMe": "*N(*)C", "MeN": "*N(*)C", "NEt": "*N(*)CC", "NPh": "*N(*)c1ccccc1",
        "C6H4": "*c1ccc(*)cc1",
    }

    # Load bundled MolParser abbrevs_example.csv
    data_dir = Path(__file__).resolve().parent / "data"
    cand_csv = data_dir / "abbrevs_example.csv"
    if cand_csv.is_file():
        with cand_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sym = (row.get("symbol") or "").strip()
                sm = (row.get("smiles") or "").strip()
                if not sym or not sm or sym in t1 or "*" in sm or sym in ("Pd", "Zn", "Mn", "H", "D"):
                    continue
                mol = Chem.MolFromSmiles(sm)
                if mol is not None and mol.GetNumAtoms() >= 2:
                    # Attachment is atom 0 in MolParser's abbrevs_example.csv
                    rw = Chem.RWMol(mol)
                    a0 = rw.GetAtomWithIdx(0)
                    if a0.GetImplicitValence() >= 1 or a0.GetNumExplicitHs() >= 1:
                        if a0.GetNumExplicitHs() > 0:
                            a0.SetNumExplicitHs(a0.GetNumExplicitHs() - 1)
                        d = rw.AddAtom(Chem.Atom(0))
                        rw.AddBond(0, d, Chem.BondType.SINGLE)
                        try:
                            Chem.SanitizeMol(rw)
                            t1[sym] = Chem.MolToSmiles(rw, isomericSmiles=True)
                        except Exception:
                            pass

    # Load bundled MolScribe abbreviation table (n_attach=1 and n_attach=2)
    cand_json = data_dir / "molscribe_abbrevs.json"
    if cand_json.is_file():
        by_att = json.loads(cand_json.read_text(encoding="utf-8"))
        for sym, sm in (by_att.get("1") or {}).items():
            if sym not in t1:
                conv = _radical_smiles_to_star(sm, 1)
                if conv:
                    t1[sym] = conv
        for sym, sm in (by_att.get("2") or {}).items():
            if sym not in t2:
                conv = _radical_smiles_to_star(sm, 2)
                if conv:
                    t2[sym] = conv

    return t1, t2


def clean_label(raw_label: str) -> str:
    s = str(raw_label).strip().translate(SUBSCRIPT_MAP)
    if s.startswith("[") and s.endswith("]") and s.count("[") == 1:
        s = s[1:-1].strip()
    s = re.sub(r"\s+", "", s)
    return s


def _parse_stoichiometric_formula(lab: str, n_attach: int) -> Optional[str]:
    """Universal deterministic parser for homologous alkyl, perfluoroalkyl, alkoxy, ester, & (CH2)n/(CF2)n chains."""
    s = re.sub(r"^(?:n-|n)", "", lab) if re.match(r"^n-?C\d+H\d+$", lab) else lab

    if n_attach == 1:
        # 1. MolParser concrete repeat shorthand: ?N -> -(CH2)N-H = N methylenes? Wait: in E-SMILES ?N on terminal * is C*N
        m = re.fullmatch(r"\?([1-9]\d?)", s)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 60:
                return "*" + "C" * n

        # 2. Pure saturated linear alkyl: C{n}H{2n+1} or H{2n+1}C{n}
        for pat, grp_c, grp_h in [(r"C(\d+)H(\d+)", 1, 2), (r"H(\d+)C(\d+)", 2, 1)]:
            m = re.fullmatch(pat, s)
            if m:
                n, h = int(m.group(grp_c)), int(m.group(grp_h))
                if 1 <= n <= 60 and h == 2 * n + 1:
                    return "*" + "C" * n

        # 3. Linear perfluoroalkyl: C{n}F{2n+1} or F{2n+1}C{n}
        for pat, grp_c, grp_f in [(r"C(\d+)F(\d+)", 1, 2), (r"F(\d+)C(\d+)", 2, 1)]:
            m = re.fullmatch(pat, s)
            if m:
                n, f = int(m.group(grp_c)), int(m.group(grp_f))
                if 1 <= n <= 40 and f == 2 * n + 1:
                    return "*" + "C(F)(F)" * (n - 1) + "C(F)(F)F"

        # 4. Alkoxy / Thioalkyl / Ester / Acyl homologous series
        prefix_rules = [
            (r"OC(\d+)H(\d+)", 1, 2, "*O"),
            (r"H(\d+)C(\d+)O", 2, 1, "*O"),
            (r"SC(\d+)H(\d+)", 1, 2, "*S"),
            (r"H(\d+)C(\d+)S", 2, 1, "*S"),
            (r"CO2C(\d+)H(\d+)", 1, 2, "*C(=O)O"),
            (r"COOC(\d+)H(\d+)", 1, 2, "*C(=O)O"),
            (r"H(\d+)C(\d+)O2C", 2, 1, "*C(=O)O"),
            (r"H(\d+)C(\d+)OOC", 2, 1, "*C(=O)O"),
            (r"COC(\d+)H(\d+)", 1, 2, "*C(=O)"),
            (r"H(\d+)C(\d+)CO", 2, 1, "*C(=O)"),
            (r"NHC(\d+)H(\d+)", 1, 2, "*N"),
        ]
        for pat, gc, gh, pref in prefix_rules:
            m = re.fullmatch(pat, s)
            if m:
                n, h = int(m.group(gc)), int(m.group(gh))
                if 1 <= n <= 50 and h == 2 * n + 1:
                    return pref + "C" * n

        # 5. Repeated methylene + terminal cap: (CH2){n}{Tail} or {Tail}(CH2){n}
        for pat, n_grp, tail_grp in [
            (r"[\(\[]CH2[\)\]](\d+)(.+)", 1, 2),
            (r"(.+?)[\(\[]CH2[\)\]](\d+)", 2, 1),
        ]:
            m = re.fullmatch(pat, s)
            if m:
                n, tail = int(m.group(n_grp)), m.group(tail_grp)
                if 1 <= n <= 60:
                    if tail in ("H",):
                        return "*" + "C" * n
                    if tail in ("F", "Cl", "Br", "I"):
                        return "*" + "C" * n + tail
                    if tail in ("OH", "HO"):
                        return "*" + "C" * n + "O"
                    if tail in ("SH", "HS"):
                        return "*" + "C" * n + "S"
                    if tail in ("NH2", "H2N"):
                        return "*" + "C" * n + "N"
                    tail_star = resolve_abbreviation_to_star(tail, n_attach=1)
                    if tail_star and tail_star.count("*") == 1:
                        return _join_two_star_fragments("*" + "C" * n + "*", tail_star)

        # 6. Repeated difluoromethylene + terminal cap: (CF2){n}{Tail}
        for pat, n_grp, tail_grp in [
            (r"[\(\[]CF2[\)\]](\d+)(.+)", 1, 2),
            (r"(.+?)[\(\[]CF2[\)\]](\d+)", 2, 1),
        ]:
            m = re.fullmatch(pat, s)
            if m:
                n, tail = int(m.group(n_grp)), m.group(tail_grp)
                if 1 <= n <= 40:
                    if tail == "F":
                        return "*" + "C(F)(F)" * (n - 1) + "C(F)(F)F"
                    if tail in ("H", "CHF2"):
                        extra = "" if tail == "H" else "C(F)F"
                        return "*" + "C(F)(F)" * n + extra
                    if tail == "CF3":
                        return "*" + "C(F)(F)" * n + "C(F)(F)F"

    elif n_attach == 2:
        # Divalent linkers: ?N, (CH2){n}, [CH2]{n}, (CF2){n}, (CH2CH2O){n}, (OCH2CH2){n}
        m = re.fullmatch(r"(?:\?(\d+)|[\(\[]CH2[\)\]](\d+))", s)
        if m:
            n = int(m.group(1) or m.group(2))
            if 1 <= n <= 60:
                return "*" + "C" * n + "*"
        m = re.fullmatch(r"[\(\[]CF2[\)\]](\d+)", s)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 40:
                return "*" + "C(F)(F)" * n + "*"
        m = re.fullmatch(r"\((?:CH2CH2O|C2H4O)\)(\d+)", s)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 30:
                return "*" + "CCO" * n + "*"
        m = re.fullmatch(r"\(OCH2CH2\)(\d+)", s)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 30:
                return "*" + "OCC" * n + "*"

    return None


def _join_two_star_fragments(linker_2star: str, cap_1star: str) -> Optional[str]:
    """Attach cap_1star (1 '*') onto the second '*' of linker_2star (2 '*'), returning a 1-'*' SMILES."""
    m_link = Chem.MolFromSmiles(linker_2star)
    m_cap = Chem.MolFromSmiles(cap_1star)
    if m_link is None or m_cap is None:
        return None
    stars_l = [a.GetIdx() for a in m_link.GetAtoms() if a.GetAtomicNum() == 0]
    stars_c = [a.GetIdx() for a in m_cap.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars_l) != 2 or len(stars_c) != 1:
        return None
    sl = stars_l[1]
    sc = stars_c[0]
    nl = m_link.GetAtomWithIdx(sl).GetNeighbors()[0].GetIdx()
    nc = m_cap.GetAtomWithIdx(sc).GetNeighbors()[0].GetIdx()
    comb = Chem.RWMol(Chem.CombineMols(m_link, m_cap))
    offset = m_link.GetNumAtoms()
    comb.AddBond(nl, offset + nc, Chem.BondType.SINGLE)
    for rm_idx in sorted([sl, offset + sc], reverse=True):
        comb.RemoveAtom(rm_idx)
    try:
        Chem.SanitizeMol(comb)
        return Chem.MolToSmiles(comb, isomericSmiles=True)
    except Exception:
        return None


@lru_cache(maxsize=8192)
def resolve_abbreviation_to_star(raw_label: str, n_attach: int = 1, is_dative: bool = False) -> Optional[str]:
    """Resolve a superatom label + attachment count (0, 1, or 2) into an explicit '*'-anchored SMILES."""
    lab = clean_label(raw_label)
    if not lab:
        return None
    if n_attach == 0:
        return EXPLICIT_STAR_0.get(lab)
    if n_attach == 1 and is_dative:
        if lab in DATIVE_STAR_1:
            return DATIVE_STAR_1[lab]
    t1, t2 = _merged_tables()
    if n_attach == 1 and lab in t1:
        return t1[lab]
    if n_attach == 2 and lab in t2:
        return t2[lab]
    parsed = _parse_stoichiometric_formula(lab, n_attach)
    if parsed:
        return parsed
    # Strip leading hyphen if written like '-C8H17'
    if lab.startswith("-") and len(lab) > 1:
        return resolve_abbreviation_to_star(lab[1:], n_attach, is_dative=is_dative)
    return None
