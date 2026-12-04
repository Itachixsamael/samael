# Phase 1 — Research findings and proposed architecture

De novo binder filtering pipeline for Human Serum Albumin (HSA).
Reference structure: **PDB 8Z8V**. Generators: RFdiffusion (RFD4), BindCraft (BC2).
Refolders: Boltz-2, AlphaFold2, ESMFold2.

Status: **awaiting review**. No pipeline code is written yet.

---

## 0. Six things to decide before I build

Each is explained in the section named. Numbers 1, 2 and 3 change whether the funnel
returns anything at all.

| # | Decision | My recommendation | Section |
|---|---|---|---|
| 1 | `ipSAE_min` is not the published metric — thresholds need recalibrating | Keep `ipSAE_min` as the gate, but lower it to 0.55 / elite 0.65, and log `ipSAE` (max) alongside | [1](#1-ipsae-and-ipsae_min) |
| 2 | Boltz-2 reports pLDDT on 0–1, not 0–100 | Make all pLDDT thresholds scale-aware; normalise on ingest | [2](#2-predictor-output-schemas) |
| 3 | Sudlow I/II pocket residues are buried — a 5 Å distance filter is the wrong test | Split Stage 3: hard exclusion for FcRn, portal-occlusion (ΔSASA) for the drug pockets | [3](#3-hsa-functional-site-mapping) |
| 4 | 8Z8V is HSA + ALB8, the albumin arm of ozoralizumab — a validated epitope | Add the ALB8 epitope as a positive control and score overlap as a *bonus*, not a penalty | [3](#3-hsa-functional-site-mapping) |
| 5 | BioPhi/OASis is antibody-only and will not accept a de novo miniprotein | Use NetMHCIIpan for MHC-II; drop OASis unless the binder is a VHH | [4](#4-biophysical-and-developability-tooling) |
| 6 | Off-target `ipSAE_min > 0.25` will reject almost everything | Rank on off-target margin rather than gating on an absolute value | [5](#5-pipeline-architecture) |

---

## 1. ipSAE and ipSAE_min

### What is actually published

ipSAE (Dunbrack, 2025) fixes ipTM by restricting the TM-score sum to residue pairs whose
interchain PAE is below a cutoff, and by recomputing `d0` from the count of those
residues rather than from total chain length. The pairwise term is the standard
TM-score transform of PAE:

```
ptm_ij  = 1 / (1 + (PAE_ij / d0)^2)
d0      = max(1.0, 1.24 * cbrt(n0 - 15) - 1.8)
```

`n0` is the number of residues that pass the PAE cutoff for the maximising alignment
frame, and it is also the normalisation denominator. The score is **directional**:
`ipsae12` aligns on chain 1 and scores chain 2; `ipsae21` is the reverse.

Three `d0` variants exist, and they are not interchangeable:

| Variant | `d0` derived from |
|---|---|
| `ipSAE` (a.k.a. `d0res`) | residues with interchain PAE below cutoff, per aligned residue |
| `ipSAE_d0chn` | summed length of both chains, as ipTM does |
| `ipSAE_d0dom` | residues in either chain with any interchain PAE below cutoff |

### The problem with your threshold

**The published ipSAE is the *maximum* of the two directions.** `ipSAE_min` — the
*minimum* — is a community convention used in binder design because it is stricter, but
it is not what any ipSAE paper benchmarked, and the official tools do not emit it under
that name. It appears in third-party reimplementations (`cddlab/alphafold3_tools`,
`colbyford/IPSAE`, Neurosnap, tt-bio) which expose `ipSAE_min` / `ipSAE_max` explicitly.

This matters because the two are not close. One published pipeline reports `ipSAE_min`
running roughly **0.14 below** the reference `ipSAE_d0res` max on the same structures,
consistently. So a spec of `ipSAE_min >= 0.85`-equivalent strictness is far harsher than
any paper's cutoff.

Your spec asks for `ipSAE_min >= 0.70`, elite `>= 0.78`. On that offset those correspond
to roughly `ipSAE(max) >= 0.84` / `0.92` — which, stacked on top of `ipTM >= 0.85` and
binder pLDDT `>= 90`, is likely to return an empty or near-empty funnel from a
hackathon-scale pool.

**Recommendation.** Keep `ipSAE_min` as the gate — the conservatism is the right
instinct for a therapeutic target. But set it to **0.55**, elite **0.65**, and record
`ipSAE`, `ipSAE_min`, `ipSAE_max`, `ipSAE_d0chn`, `ipSAE_d0dom`, `iPAE` and `n0` for
every candidate. Then calibrate the cutoff on your own pool rather than on a borrowed
number: run Stage 1 in report-only mode first, look at the distribution, and set the
gate where it actually separates. I will build a `--calibrate` mode that does this.

### Cutoffs

- IPSAE2 default **PAE cutoff 10 Å**, and that is what its AlphaFold3/Boltz-2 validation used.
- The distance cutoff in IPSAE2 is **5 Å heavy-atom**, and it only controls which pairs are
  *reported* — it does not restrict which PAE-selected residues contribute to the score.
- The original ipSAE examples use **15 Å / 15 Å**, which is where the AF2 figure in your
  spec comes from. It is the paper's illustrative setting, not a documented
  per-predictor recommendation. IPSAE2's docs explicitly call any non-default value a
  research setting.

So: **10 Å for Boltz-2 and AF3, 15 Å for AF2** is defensible as a convention and I will
implement it as configurable per predictor — but the plan will record it as a project
choice, not as something the upstream authors prescribe.

### Wrap or reimplement

**Wrap `colbyford/IPSAE`.** It is a fork of the reference script that already supports
`af2`, `af3`, `boltz2` and `esmfold2` input conventions, and it exposes a Python API
(`score_interactions(...)` returning chain-pair records plus a `get_score` lookup)
rather than only a CLI. That is exactly our four predictors and it avoids shelling out.

I will still implement the math natively in NumPy **as a verification path only**, and
unit-test the two against each other on mock PAE matrices. If they disagree, the wrapper
wins and the test tells us our understanding is wrong. Reimplementing as the primary
path would mean owning a subtle metric with no reference to check against.

---

## 2. Predictor output schemas

### Boltz-2 — confirmed

```
out_dir/
└── predictions/
    └── <name>/
        ├── <name>_model_0.cif              # per-token pLDDT in the B-factor field
        ├── confidence_<name>_model_0.json
        ├── affinity_<name>.json            # only with an affinity head
        ├── pae_<name>_model_0.npz
        ├── pde_<name>_model_0.npz
        └── plddt_<name>_model_0.npz
```

`confidence_*.json` keys, confirmed across four independent sources:

```
confidence_score, ptm, iptm, ligand_iptm, protein_iptm,
complex_plddt, complex_iplddt, chains_ptm, pair_chains_iptm
```

`chains_ptm` is keyed by chain index as a string; `pair_chains_iptm` is a nested
dict-of-dicts, also string-keyed. Both are indices, **not** chain letters — mapping them
to A/B requires reading chain order from the CIF.

**Two traps:**

1. **Scale.** Boltz reports confidence on **0–1**, so `complex_plddt` looks like `0.947`.
   Your Stage 1 gate of `binder pLDDT >= 90.0` will pass everything if applied naively,
   or reject everything, depending on the comparison. The parser will detect scale
   (`max <= 1.0` → multiply by 100) and normalise everything to 0–100 internally, with
   the detected scale logged per file.
2. **PAE is not written by default.** The `pae_*.npz` file requires the write-PAE flag at
   predict time. If it is missing, ipSAE cannot be computed and the candidate must be
   recorded as `SKIPPED_NO_PAE`, never as a failure. I will make the pipeline report a
   count of these loudly, because silently dropping half a pool is the obvious way this
   goes wrong.

Note also that the npz PAE is **per-token**, not per-residue. For an all-protein complex
these coincide, but the loader will assert `n_tokens == n_residues` and refuse to proceed
on a mismatch rather than silently misalign the matrix.

### AlphaFold2 / ColabFold

ColabFold emits `*_unrelaxed_rank_001_alphafold2_multimer_v3_model_*.pdb` plus
`*_scores_rank_001_*.json` containing `plddt` (list, **0–100**), `pae` (nested list),
`ptm`, `iptm`, and `max_pae`. Two scale conventions in one pipeline is precisely why
normalisation happens at the parser boundary.

I need to know which AF2 you ran — ColabFold, AF2-multimer directly, or
AlphaFold-initial-guess (the standard for binder validation, since it seeds the designed
pose and is much less forgiving). The file layout differs and initial-guess is the one I
would recommend for Stage 2.

### ESMFold2

ESMFold gives `plddt` (0–1 in most wrappers), `ptm` where available, and **no interchain
PAE** — it is a single-chain predictor. This has a consequence for your Stage 2:

> **ESMFold2 cannot give you a complex consensus.** It can only validate the *binder
> monomer* fold. Your Stage 2 already says monomer self-consistency across all three and
> complex consensus between Boltz-2 and AF2 only, which is correct — I am flagging it so
> the asymmetry is deliberate and stays that way.

---

## 3. HSA functional site mapping

### 8Z8V numbering — verified, not assumed

Pulled the entry from PDBe and checked it residue by residue:

- Chain **A** = albumin, 585 residues. Chain **B** = ALB8:VHH, 123 residues (C-terminal His6).
- **Author numbering == entity sequence numbering, offset 0, no insertion codes, no gaps.**
  Mature albumin numbering 1–585. Not UniProt P02768 numbering.
- Sequence begins `DAHKSEVAHRF`, confirming Asp1 of mature HSA.
- **Observed** coordinates span 4–585. Unobserved: **1–3** and **79–87** (a disordered loop).
- All 19 canonical functional residues verified **by identity** at their author numbers:
  Tyr150, Lys195, Lys199, Trp214, Arg218, Arg222, His242, Arg257, Ser342, Arg348,
  Arg410, Tyr411, Lys414, His464, Arg485, Ser489, His510, His535, Glu565.

So `config.yaml` can safely use mature numbering. **But the pipeline will not trust
that** — it will align chain A of every input against the canonical mature HSA sequence
and build an explicit offset map, failing loudly on mismatch. Predicted complexes from
different sources renumber chains more often than anyone expects, and a silent offset
would corrupt every site filter at once.

### Domain boundaries

| Domain | Residues |
|---|---|
| I | 1–195 |
| II | 196–383 |
| III | 384–585 |

### The sites, and how exposed they actually are

I computed per-residue relative SASA on chain A of 8Z8V (Shrake–Rupley, Tien et al. 2013
maximum-ASA reference). This is the finding that reshapes Stage 3:

| Site | Location | Median RSA | Verdict |
|---|---|---|---|
| **FcRn** (His464, His510, His535, Glu565) | DIII | **24.5%** | **Exposed — hard exclusion** |
| Sudlow I / FA7 | IIA | 12.3% | Mostly buried pocket |
| Sudlow II / FA3–FA4 | IIIA | **6.3%** | Deeply buried pocket |
| FA1 heme | IB | 22.0% | Partly exposed |
| **ALB8 epitope** | **IIB** | **41.7%** | **Surface — the validated target** |

Within Sudlow II, Ser342 sits at **0%** RSA and Arg485 at 3%. A designed binder on the
protein surface physically *cannot* come within 5 Å of those atoms, so for those residues
your filter can never fire. Meanwhile the same filter *would* fire on the solvent-exposed
rim residues — Arg410 (34%), Ser489 (30%), Lys195 (43%) — and reject surface binders that
do not occlude anything.

**So the single Stage 3 "target site exclusion" rule is doing two unrelated jobs and does
neither well.** My proposal:

**3a. FcRn exclusion — hard reject, keep as specified.** The site is genuinely
solvent-accessible (His510 at 43%, Glu565 at 39%), so a protein binder really can block
it, and blocking it destroys the half-life extension that is the entire point of binding
albumin. Reject on any heavy-atom contact `< 5.0 Å` to His464 / His510 / His535, plus the
C-terminal residues 573–585 — an intact albumin C-terminus is required for normal
half-life in humans, so I have widened this beyond the three histidines.

**3b. Drug-pocket occlusion — ΔSASA, not distance.** For Sudlow I, Sudlow II and FA1,
compute each pocket's solvent-accessible area in apo HSA and in the complex, and reject
on **fractional occlusion of the pocket mouth** (default: reject if the pocket loses
> 25% of its accessible area). Only residues with apo RSA above a floor (default 10%)
contribute, which automatically restricts the test to the portal. This asks the question
you actually care about — *can a drug still get in* — instead of a proxy that
misfires at both ends.

### 8Z8V is a validated positive control, and you should use it as one

8Z8V is HSA in complex with **ALB8**, the anti-albumin VHH arm of **ozoralizumab** — an
approved anti-TNFα nanobody therapeutic. ALB8 is also the albumin arm of sonelokimab.
Your Stage 3 payload example is a TNF-α nanobody. You are, in effect, designing a de novo
replacement for ALB8, and the reference structure you chose is the clinical precedent.

I computed the epitope directly from the coordinates (heavy-atom, 4.5 Å):

```
313, 314, 316, 317, 319, 320, 321, 323, 361, 362, 363, 364, 365, 366
```

Two contiguous surface patches in **subdomain IIB**, median RSA 41.7%. Identical at 4.0 Å;
adds Ser358 at 5.0 Å. This is a clean, well-exposed, clinically de-risked epitope that
does not touch FcRn in DIII and does not touch the Sudlow pockets.

Literature corroborates both nanobody and Fab precedents: ALB8 binds domain II, and the
CA645 Fab binds domain II near FA6 without blocking FcRn or occluding FA7/FA3/FA4 or the
metal sites.

**Recommendation.** Add `epitope_overlap_alb8` as a scored, reported column and a
**ranking bonus**, not a filter. A binder landing on the ALB8 patch has a validated
precedent for exactly the half-life-extension-plus-payload geometry you want. A binder
landing elsewhere is not wrong, but it carries risk that this reference cannot retire.
I would also add 8Z8V itself as a regression fixture: run ALB8 through the pipeline and
assert it survives to Stage 4. If your filters reject an approved drug's binding domain,
the filters are wrong.

### Also worth excluding

- **Metal sites:** N-terminal Asp1-Ala2-His3-Lys4 (Cu/Ni site) and the Cd/Zn site at the
  I–II interface. Residues 1–3 are unobserved in 8Z8V, so the N-terminal site cannot be
  geometrically tested there — flag rather than reject.
- **Cys34**, the free thiol used for drug conjugation. Worth reporting.
- **Residues 79–87**, unobserved in 8Z8V. Any binder predicted to contact this loop
  should be flagged `UNRESOLVED_REGION_CONTACT`, because the reference geometry there is
  not experimentally determined.

---

## 4. Biophysical and developability tooling

### Accessible termini

**`biotite`** for structure I/O, geometry and SASA throughout. BSD-3 licensed, reads
mmCIF natively, handles multi-model files, and its `sasa()` is Shrake–Rupley. I used it
for every number in section 3.

**`freesasa`** as an optional cross-check only. Note the licence: the FreeSASA library is
**GPL-3**, which is viral. If this repo is ever to be permissively licensed or
distributed, `freesasa` must stay an optional extra, never a hard dependency. Biotite
alone is sufficient.

Relative SASA needs a stated maximum-ASA reference — I use Tien et al. 2013 theoretical
values. Different references give materially different percentages, and FreeSASA's own
reference can produce RSA above 100%. The reference will be named in the config, because
"relative SASA > 40%" is meaningless without it.

Terminus test as specified: first/last 3 residues, relative SASA `> 40%`, and distance to
HSA `> 8.0 Å`. I would add a third criterion — a clear **exit vector**: a cone from the
terminus pointing away from the HSA surface with no binder or target atoms inside it.
SASA and distance can both pass while the terminus still points into the interface, and a
fusion would then clash even though both numbers looked fine.

### Thermostability and aggregation

Sequence-level proxies are cheap and I will compute all of them, but I want to be
straight about what they are worth: the instability index and GRAVY were derived for
natural proteins and have **little validated predictive power on de novo miniproteins**.
Report them, rank on them, do not gate on them.

- **Sequence:** GRAVY, instability index, net charge at pH 7.4, pI, aromaticity,
  low-complexity and hydrophobic-patch runs. Via `biopython` `ProtParam` or `peptides`.
- **Structure (better):** **SAP score** (spatial aggregation propensity, Voynov 2009) —
  hydrophobicity-weighted SASA within an 8 Å ball, normalised so Gly = 0. This is
  structure-aware and far more meaningful for a designed fold than any sequence index.
- **Also structural:** exposed hydrophobic surface fraction, largest contiguous
  hydrophobic surface patch, and unsatisfied buried polar count.

A genuinely useful addition: **ESM-2 pseudo-log-likelihood** of the binder sequence as a
"does this look like a real protein" score. It correlates with expressibility far better
than the instability index does. Costs one model download.

I also want to evaluate **`binderqc`** (pip-installable, biotite-based) before writing
our own interface and tag-site scoring. It does interface, pose, grippability, tag-site
and developability scoring for designed binders from predicted complexes, and ships a
`DEVELOPABILITY.md` that separates well-supported metrics from weak heuristics. If it
covers our Stage 3 geometry we should depend on it rather than reimplement.

### Immunogenicity — your spec needs a correction here

**BioPhi/OASis will not work on your candidates.** OASis scores humanness by chopping a
sequence into 9-mers and comparing against human antibody repertoires (Observed Antibody
Space); Sapiens humanises antibodies. Both assume an **antibody** with identifiable
VH/VL framework and CDRs. An RFdiffusion or BindCraft miniprotein has no antibody
framework, so OASis has nothing to compare against and its score would be meaningless
rather than merely inaccurate.

OASis becomes the right tool only if your binder is a VHH scaffold. Tell me which, because
it changes this module entirely.

For de novo miniproteins the honest options are:

- **NetMHCIIpan 4.x** — the field standard for MHC-II. Free for academic use but requires
  registration and a local download; it cannot be pip-installed. I will write a wrapper
  that degrades gracefully to "not assessed" when the binary is absent, rather than
  failing the run.
- **IEDB `mhc_ii` standalone** — the consensus tool, similar licensing position.
- **Heuristic fallback, clearly labelled as such:** count predicted promiscuous 15-mer
  binding cores across a representative HLA-DR/DQ/DP panel, plus non-human 9-mer content.

My recommendation: **report, flag, rank — never gate.** MHC-II predictors have limited
accuracy relative to class I, and a hard immunogenicity rejection at this stage would
discard candidates on the weakest evidence in the whole pipeline. T-cell epitope risk is
properly addressed by assay, and by deimmunising the lead later.

---

## 5. Pipeline architecture

### Directory layout

```
hsa-binder-filter/
├── config.yaml                  # all thresholds + HSA site definitions
├── main.py                      # typer CLI
├── src/hsa_filter/
│   ├── io/
│   │   ├── boltz.py             # Boltz-2 parser
│   │   ├── colabfold.py         # AF2 / ColabFold parser
│   │   ├── esmfold.py           # ESMFold2 parser
│   │   ├── registry.py          # predictor auto-detection
│   │   └── normalise.py         # pLDDT scale detection, chain-index -> letter
│   ├── scoring/
│   │   ├── ipsae_wrap.py        # colbyford/IPSAE adapter (primary)
│   │   ├── ipsae_native.py      # NumPy reference (verification only)
│   │   └── interface.py         # contacts, BSA, shape complementarity
│   ├── geometry/
│   │   ├── align.py             # HSA numbering verification + offset map
│   │   ├── rmsd.py              # monomer + interface RMSD
│   │   └── sasa.py              # RSA, pocket occlusion, exit vectors
│   ├── biology/
│   │   ├── sites.py             # FcRn exclusion, pocket occlusion, epitope overlap
│   │   └── developability.py    # SAP, sequence proxies, ESM-2 PLL
│   ├── immuno/
│   │   └── mhcii.py             # NetMHCIIpan wrapper, degrades to not-assessed
│   ├── stages/
│   │   ├── stage1_confidence.py
│   │   ├── stage2_consensus.py
│   │   ├── stage3_biology.py
│   │   └── stage4_translation.py
│   ├── tracking.py              # the master table
│   └── report.py
├── scripts/
│   └── derive_hsa_sites.py      # reproduces every section-3 number from 8Z8V
├── tests/
│   ├── fixtures/                # mock JSON / NPZ / CIF
│   ├── test_ipsae_math.py       # native vs wrapper agreement
│   ├── test_numbering.py        # offset detection, including deliberately shifted input
│   ├── test_scale.py            # 0-1 vs 0-100 pLDDT
│   └── test_alb8_regression.py  # ALB8 must survive to Stage 4
├── data/pdb/                    # 8z8v.cif
└── docs/PHASE1_PLAN.md
```

### The master table

One row per candidate, persisted as Parquet (CSV on export). Every stage **appends**
columns and never deletes rows, so a candidate that fails Stage 1 still carries its
Stage 1 metrics and its reason.

Three columns per gate, not one:

| Column pattern | Meaning |
|---|---|
| `<gate>_value` | the measured number |
| `<gate>_threshold` | the threshold in force for this run |
| `<gate>_status` | `PASS` / `FAIL` / `FLAG` / `SKIPPED_<reason>` / `NOT_ASSESSED` |

Plus `stage_reached`, `first_failed_gate`, `all_failed_gates` (a candidate usually fails
several — knowing it failed only one is very different from failing five), and
`config_hash` so a table can never be confused about which thresholds produced it.

`SKIPPED` and `NOT_ASSESSED` are deliberately distinct from `FAIL`. Missing PAE and an
absent NetMHCIIpan binary are infrastructure facts, not verdicts on a design, and
collapsing them into `FAIL` is how a pipeline quietly throws away good candidates.

### Config schema

`config.yaml` holds every threshold, every HSA residue set, the maximum-ASA reference,
per-predictor PAE and distance cutoffs, and file-glob patterns per predictor. Loaded via
a Pydantic model so a typo is a startup error with a line number, not a silent default.
Thresholds are also overridable per-run on the CLI, and the resolved config is written
into the output directory alongside the results.

### Stage 4 — the off-target threshold

Your spec rejects on off-target `ipSAE_min > 0.25`. Two problems. First, 0.25 is close to
the noise floor — unrelated chains routinely score there, so the gate will reject on
nothing meaningful. Second, your off-target list is mostly **albumin-family homologs**:
AFP, afamin and DBP/GC are all in the ALB/AFP/VDB family, the same fold. A genuine HSA
binder will score moderately against them because they *are* structurally similar.

**Recommendation.** Keep the absolute gate only for the unrelated proteins (transferrin,
IgG1 Fc, α1-antitrypsin), and for the homologs score a **selectivity margin**:
`ipSAE_min(HSA) − ipSAE_min(off-target)`, gated at a margin rather than an absolute. That
asks whether the binder *prefers* albumin, which is the real requirement. I will report
both so you can see which homolog is the problem.

Cross-species is specified sensibly and I would keep it as written, with one note: mouse
and rhesus albumin differ enough from human that `ipSAE_min >= 0.75` across all three is
a demanding bar. Note that ALB8 itself is documented against human, mouse and cynomolgus
albumin — so if you want cyno rather than rhesus, that is the better-precedented species
and the easier one to compare against.

---

## 6. What I need from you

**Blocking:**

1. Go / no-go on the six decisions in section 0 — particularly 1, 2 and 3.
2. **Which AF2?** ColabFold, AF2-multimer, or AlphaFold-initial-guess. Changes the parser
   and I would recommend initial-guess for Stage 2.
3. **Is the binder a VHH scaffold or a de novo miniprotein?** Decides whether the
   immunogenicity module is OASis or NetMHCIIpan.

**Helpful but not blocking:**

4. Approximate pool size reaching Stage 1, so I can judge whether thresholds or
   throughput dominate.
5. One real Boltz-2 output directory. I will write the parsers against mock fixtures
   either way, but one real example catches naming assumptions that no amount of
   documentation reading will.
6. Was PAE written at predict time? If not, Stage 1 cannot compute ipSAE at all and the
   refolds need rerunning with that flag.
7. Rhesus or cynomolgus for Stage 4.

---

## Sources

- [ipSAE preprint — Dunbrack 2025](https://www.biorxiv.org/content/10.1101/2025.02.10.637595v1) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/39990437/)
- [DunbrackLab/IPSAE2](https://github.com/DunbrackLab/IPSAE2) · [REFERENCE.md](https://raw.githubusercontent.com/DunbrackLab/IPSAE2/main/docs/REFERENCE.md) · [DunbrackLab/IPSAE (v1)](https://github.com/DunbrackLab/IPSAE)
- [colbyford/IPSAE — AF2/AF3/Boltz-2/ESMFold2 fork with Python API](https://github.com/colbyford/IPSAE) · [cddlab/alphafold3_tools](https://github.com/cddlab/alphafold3_tools)
- [RCSB 8Z8V](https://www.rcsb.org/structure/8Z8V) · [PDBe molecules API](https://www.ebi.ac.uk/pdbe/api/pdb/entry/molecules/8z8v) · [PDBj 8z8v](https://pdbj.org/mine/summary/8z8v)
- [Ozoralizumab cryo-EM — ALB8 binds domain II](https://www.sciencedirect.com/science/article/pii/S0006291X26003360)
- [FcRn–albumin interaction review](https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2014.00682/full) · [Structure-based mutagenesis of the FcRn albumin site](https://www.nature.com/articles/ncomms1607) · [Intact C-terminus required for half-life](https://www.nature.com/articles/s42003-020-0903-7)
- [HSA domain boundaries and FcRn site](http://dx.doi.org/10.3390/ijms22168411) · [Serum albumin: a multifaced enzyme — FA1–FA9](https://www.mdpi.com/1422-0067/22/18/10086) · [HSA hydration / Sudlow sites](https://pmc.ncbi.nlm.nih.gov/articles/PMC12733493/)
- [CA645 Fab — domain II, does not block FcRn](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11466076)
- [FreeSASA](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4776673/) · [SAP score usage](https://github.com/nagym72/AMIVA-F) · [binderqc](https://github.com/ssiddhantsharma/binderqc)
- [BioPhi / OASis](https://bio.tools/biophi) · [MHC-II predictor benchmarking](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6224037/)
- [Boltz-2 output layout](https://git.biohpc.swmed.edu/s440686/boltz2/-/blob/9b9f26ff08f6d3f5da350828ad1f9a1907dd221e/docs/boltz2_docs.md)
