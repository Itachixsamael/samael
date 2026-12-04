#!/usr/bin/env python3
"""Reproduce every HSA structural number quoted in docs/PHASE1_PLAN.md section 3.

Derives, directly from the 8Z8V coordinates:
  * chain A author numbering, offset against entity numbering, and unobserved gaps
  * identity checks on the canonical functional residues
  * the ALB8 epitope at several heavy-atom contact cutoffs
  * per-residue relative SASA, summarised per functional site

Usage:
    python scripts/derive_hsa_sites.py data/pdb/8z8v.cif

The mmCIF is not vendored. Fetch it with either of:
    curl -o data/pdb/8z8v.cif https://files.rcsb.org/download/8Z8V.cif
    curl -o data/pdb/8z8v.cif https://www.ebi.ac.uk/pdbe/entry-files/download/8z8v.cif

Requires: biotite >= 1.0, numpy
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import biotite.structure as struc
from biotite.structure.io.pdbx import CIFFile, get_structure

TARGET_CHAIN = "A"
BINDER_CHAIN = "B"

# Mature HSA numbering 1-585.
MATURE_LENGTH = 585

# Theoretical maximum ASA per residue, A^2 (Tien et al. 2013, PLoS ONE 8:e80635).
# RSA is meaningless without naming the reference, so it is explicit here.
MAX_ASA_TIEN2013 = {
    "ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167,
    "GLN": 225, "GLU": 223, "GLY": 104, "HIS": 224, "ILE": 197,
    "LEU": 201, "LYS": 236, "MET": 224, "PHE": 240, "PRO": 159,
    "SER": 155, "THR": 172, "TRP": 285, "TYR": 263, "VAL": 174,
}

# Canonical functional residues, checked by identity to catch any numbering offset.
EXPECTED_IDENTITY = {
    150: "TYR", 195: "LYS", 199: "LYS", 214: "TRP", 218: "ARG", 222: "ARG",
    242: "HIS", 257: "ARG", 342: "SER", 348: "ARG", 410: "ARG", 411: "TYR",
    414: "LYS", 464: "HIS", 485: "ARG", 489: "SER", 510: "HIS", 535: "HIS",
    565: "GLU",
}

SITES = {
    "Sudlow I / FA7 (IIA)":        [150, 195, 199, 214, 218, 219, 222, 238, 242, 257],
    "Sudlow II / FA3-FA4 (IIIA)":  [342, 348, 410, 411, 414, 485, 489],
    "FcRn site (DIII)":            [464, 510, 535, 565],
    "FA1 heme (IB)":               [114, 138, 146, 161, 190],
    "ALB8 epitope (IIB)":          [313, 314, 316, 317, 319, 320, 321, 323,
                                    361, 362, 363, 364, 365, 366],
}

EPITOPE_CUTOFFS = (4.0, 4.5, 5.0)


def load(path: Path) -> struc.AtomArray:
    st = get_structure(CIFFile.read(str(path)), model=1)
    return st[~struc.filter_solvent(st)]


def report_numbering(target: struc.AtomArray) -> None:
    observed = np.unique(target.res_id)
    missing = sorted(set(range(1, MATURE_LENGTH + 1)) - set(observed.tolist()))

    print("== chain A numbering ==")
    print(f"  atoms                {target.array_length()}")
    print(f"  residues observed    {len(observed)}")
    print(f"  author res_id range  {observed.min()} -> {observed.max()}")
    print(f"  unobserved residues  {_as_ranges(missing)}")

    by_id = {int(r): n for r, n in zip(target.res_id, target.res_name)}
    bad = {k: (v, by_id.get(k, "ABSENT")) for k, v in EXPECTED_IDENTITY.items()
           if by_id.get(k) != v}
    if bad:
        print("  IDENTITY MISMATCH — numbering is not mature HSA 1-585:")
        for k, (want, got) in sorted(bad.items()):
            print(f"    res {k}: expected {want}, found {got}")
        raise SystemExit(1)
    print(f"  identity check       all {len(EXPECTED_IDENTITY)} canonical residues OK")


def report_epitope(target: struc.AtomArray, binder: struc.AtomArray) -> None:
    print("\n== ALB8 epitope on chain A (heavy-atom contacts) ==")
    cells = struc.CellList(binder, cell_size=max(EPITOPE_CUTOFFS) + 2.0)
    for cutoff in EPITOPE_CUTOFFS:
        hit = {
            int(target.res_id[i])
            for i in range(target.array_length())
            if np.any(cells.get_atoms(target.coord[i], cutoff) >= 0)
        }
        print(f"  {cutoff:>4.1f} A  n={len(hit):<3d}  {sorted(hit)}")


def report_sasa(target: struc.AtomArray) -> dict[int, tuple[str, float]]:
    heavy = target[target.element != "H"]
    atom_sasa = struc.sasa(heavy, vdw_radii="Single", point_number=200)
    res_sasa = struc.apply_residue_wise(heavy, atom_sasa, np.nansum)
    res_ids, res_names = struc.get_residues(heavy)

    rsa = {
        int(i): (n, 100.0 * s / MAX_ASA_TIEN2013.get(n, 200.0))
        for i, n, s in zip(res_ids, res_names, res_sasa)
    }

    print("\n== relative SASA by functional site (Shrake-Rupley, Tien 2013 ref) ==")
    for label, residues in SITES.items():
        present = [(r, *rsa[r]) for r in residues if r in rsa]
        if not present:
            print(f"  {label}: no residues observed")
            continue
        median = float(np.median([v[2] for v in present]))
        print(f"\n  {label}  median RSA = {median:.1f}%")
        print("    " + "  ".join(f"{n}{r}:{v:.0f}%" for r, n, v in present))

    buried = sum(1 for _, (_, v) in rsa.items() if v < 5.0)
    print(f"\n  residues with RSA < 5% (buried): {buried} of {len(rsa)}")
    return rsa


def _as_ranges(xs: list[int]) -> str:
    if not xs:
        return "none"
    out, start, prev = [], xs[0], xs[0]
    for x in xs[1:]:
        if x != prev + 1:
            out.append((start, prev))
            start = x
        prev = x
    out.append((start, prev))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <8z8v.cif>")
    path = Path(sys.argv[1])
    if not path.is_file():
        raise SystemExit(f"not found: {path}\nSee the docstring for how to fetch it.")

    st = load(path)
    target = st[st.chain_id == TARGET_CHAIN]
    binder = st[st.chain_id == BINDER_CHAIN]
    if target.array_length() == 0 or binder.array_length() == 0:
        raise SystemExit(
            f"expected chains {TARGET_CHAIN} and {BINDER_CHAIN}; "
            f"found {sorted(set(st.chain_id))}"
        )

    report_numbering(target)
    report_epitope(target, binder)
    report_sasa(target)


if __name__ == "__main__":
    main()
