# hsa-binder-filter

A filtering pipeline for *de novo* protein binders targeting **human serum albumin**
(HSA), reference structure **PDB 8Z8V**.

Candidates are generated with RFdiffusion (RFD4) and BindCraft (BC2), refolded with
Boltz-2, AlphaFold2 and ESMFold2, and filtered here down to a ranked shortlist.

## Status

**Phase 1 — research and architecture, under review.** No pipeline code is written yet.

| Deliverable | State |
|---|---|
| [`docs/PHASE1_PLAN.md`](docs/PHASE1_PLAN.md) | Research findings and proposed architecture |
| [`config.yaml`](config.yaml) | All thresholds and HSA site definitions, annotated SPEC vs PROPOSED |
| [`scripts/derive_hsa_sites.py`](scripts/derive_hsa_sites.py) | Reproduces every structural number in the plan from 8Z8V |
| `src/hsa_filter/` | Not started — awaiting Phase 1 sign-off |

Read the plan's [section 0](docs/PHASE1_PLAN.md#0-six-things-to-decide-before-i-build)
first. It lists six decisions that change what gets built, three of which determine
whether the funnel returns any candidates at all.

## The four filtering stages

1. **Primary confidence** — Boltz-2 binder pLDDT, ipTM, ipSAE, interface contacts.
2. **Ensemble consensus** — binder monomer and interface agreement across Boltz-2, AF2
   and ESMFold2.
3. **Biology and developability** — FcRn site exclusion, drug-pocket occlusion,
   payload-fusion terminus accessibility, stability and immunogenicity proxies.
4. **Translation** — multi-species cross-reactivity and serum off-target selectivity.

## Reproducing the HSA site derivation

The 8Z8V coordinates are not vendored.

```bash
pip install biotite numpy
mkdir -p data/pdb
curl -o data/pdb/8z8v.cif https://files.rcsb.org/download/8Z8V.cif
python scripts/derive_hsa_sites.py data/pdb/8z8v.cif
```

This verifies the chain A author numbering against mature HSA 1–585, checks 19 canonical
functional residues by identity, computes the ALB8 epitope, and reports relative SASA per
functional site.

## Two findings worth knowing up front

**8Z8V is a clinical precedent, not just a structure.** It is HSA bound to ALB8, the
anti-albumin VHH arm of ozoralizumab — an approved anti-TNFα nanobody. The epitope, in
subdomain IIB, is computed as residues 313–323 and 361–366. It is well exposed
(median RSA 41.7%) and avoids both the FcRn site and the drug pockets. ALB8 doubles as a
positive control: if the pipeline rejects it, the pipeline is wrong.

**The Sudlow drug pockets are buried.** Measured median relative SASA is 12.3% for Sudlow
I and 6.3% for Sudlow II, with Ser342 at 0%. A minimum-distance filter against
pocket-lining residues therefore cannot fire for the buried ones and misfires on the
exposed rim. Pocket interference is tested here as fractional occlusion of the pocket
mouth instead. The FcRn site, by contrast, really is exposed (median 24.5%), so it stays
a hard exclusion.

## Licence note

`biotite` (BSD-3) is the structural workhorse. `freesasa` is GPL-3 and stays an optional
cross-check, never a hard dependency.
