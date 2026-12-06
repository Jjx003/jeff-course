# `courses/protein-folding` — audit of the September 2026 correction pass

**Audited:** 2026-09-21 · **Scope:** modules `01-amino-acids` … `24-frontier-structure-and-design`, plus `25-final-test`, `12.5-midterm-test`, `course.yaml` and `FIGURES.md`. Modules `14.5`, `19.5`, `21.5` and `22.5` were out of scope (owned by another agent) and were not opened or edited.

**Subject:** `docs/protein-folding-review-2026-09.md` — 122 errors (26 critical, 47 significant, 49 minor), 21 staleness items, 30 internal inconsistencies. Someone applied fixes across the course; this audit checks whether they landed correctly, completely, and without introducing new errors.

---

## Verdict

**The correction pass was unusually good, and it failed in one specific, predictable way.**

Every one of the 26 critical findings was addressed somewhere, and the substance of the corrections is right — verified independently against primary sources, not taken on the September report's word. The d₀ table, the ESM-2 parameter counts, the ProteinGym rankings, ProteinMPNN's recovery figures and decoding order, AF2's four trunk passes, AF3's 200 diffusion steps and Apache-2.0 code, the ESM licensing sweep, the WGK tryptophan's helix — all correct now, and I re-derived or re-sourced each of them rather than trusting either report.

The failure mode is the one the brief predicted: **a fix applied to `problem.md` and `theory.md` and forgotten in `solution.md` or `tips.md`.** Nine findings were corrected in one file and left standing in a sibling, and because the correction pass usually added an emphatic `**Pitfall:**` box debunking the old claim, the result is worse than the original error — the course now asserts a thing and its negation, a few hundred lines apart, with the wrong version carrying no warning label. The sharpest example: `21-proteinmpnn/theory.md` now contains a Pitfall reading "**AlphaFold3 does not do inverse folding** … It has no sequence-design mode", while `21-proteinmpnn/tips.md` still ended its reading list with "AlphaFold3 includes natively inverse-folding inference."

A second, smaller pattern: **the correction pass trusted the September report as ground truth, and inherited its errors.** The report itself was AI-produced, and three of its corrections were wrong or overstated. The course now says the Forge API "has been retired" and "a token for it cannot be issued" (it migrated to biohub.ai and still runs); it dates the CASP16 *assessment* to 2026 (that is the journal issue date; the assessment was 2024); and it gives top billing to an AF3-vs-CAMEO figure that cannot be traced to a primary source. One of these produced a self-contradiction the report had latent within it — the course simultaneously said Forge was dead and that ESM3's 7B/98B "remain API-gated".

Third: **two findings were answered with prose instead of a fix.** `13-esm2-scale/problem.md` gained an excellent warning telling the learner to guard the 15B load with a free-VRAM and disk check — and the reference solution the learner actually runs still called `from_pretrained` unguarded, which downloads ~60 GB across seven shards before it can raise the tidy `OutOfMemoryError` the expected output promises. Similarly, module 21's worked example had its arithmetic corrected (7/12 → 8/12) inside a block that, on execution, turns out to be fabricated end to end: the reference solution is fully seeded and deterministic, and prints nothing resembling it.

All defects found are fixed in this pass. Counts: **113 of the 122 Section-A findings verified as correctly fixed; 9 fixed-but-incomplete (now repaired); 0 not-attempted; 3 fixed-but-wrong inherited from the report (now repaired); 7 newly discovered errors that neither review caught (now repaired).**

---

## Section 1 — September findings, audited

Status key: **OK** correctly fixed · **PARTIAL** right in one file, contradicted in a sibling · **WRONG** the fix introduced or preserved an error · **N/A** out of scope.

### Critical (26)

| # | Subject | Status | Note |
|---|---|---|---|
| A-C1 | ESMFold backbone is 3B not 15B | OK | Fixed in `17/{module.yaml,problem,theory,tips}`, `04`, `13`, `11/tips`. Independently confirmed: `esm2_t36_3B_UR50D`, 690 M trunk. |
| A-C2 | Fabricated "15B-backbone ESMFold" variant note | OK | Replaced with a Pitfall naming `esmfold_v1` as the paper's model. |
| A-C3 | ESMFold recycles through a 48-block trunk | **PARTIAL** | Fixed in `17` and `15/theory`. **Left wrong in `18/problem.md` ("no recycling loop"), `18/solution.md` ("a single forward pass") and `24/tips.md`.** Repaired. |
| A-C4 | CASP14 lDDT 0.85 vs 0.68, not 7 GDT_TS points | OK | Confirmed against the paper. |
| A-C5 | ESMFold does not overtake AF2 on shallow MSAs | OK | Now an explicit Pitfall. Independently confirmed the paper supports no such result. |
| A-C6 | "AlphaFold-Inverse-Fold" does not exist; AF3 does no inverse folding | **PARTIAL** | Debunked properly in `21/theory.md`. **`21/tips.md:121` still read "AlphaFold3 includes natively inverse-folding inference."** Repaired (replaced with the LigandMPNN citation). |
| A-C7 | ProteinMPNN 52.4 % vs Rosetta 32.9 % | OK | Confirmed against the paper. |
| A-C8 | Random, not fixed, decoding order | OK | Confirmed: order-agnostic autoregressive, resampled per run. |
| A-C9 | Masked marginal is an approximation, not algebra | **PARTIAL** | Fixed in `20/{theory,problem,tips}`. **`20/solution.md:161` still taught "Cache wild-type logits … Speedup: L×" as exact.** Repaired. |
| A-C10 | Meier et al.: ρ ≈ 0.51, parity with DeepSequence | OK | |
| A-C11 | TM-score d₀ table | OK | **Independently recomputed:** 2.2561 / 3.6521 / 5.2655 / 7.9425 / 10.5377. Table and prose both correct; `tips.md` even shows the arithmetic. |
| A-C12 | AF3 runs 200 diffusion steps | OK | Confirmed in AF3 source (`DiffusionHead … steps=200`). |
| A-C13 | AF3 trunk: 4-block MSA module + 48-block MSA-free Pairformer | **PARTIAL** | Fixed in `24/problem.md` and `15/problem.md`. **`24/theory.md:50-79` still described a Pairformer containing "row attention with pair bias plus MSA transition plus outer-product mean", and the summary table said "deeper pair stack".** Repaired. |
| A-C14 | AF2 runs the trunk four times; 48×4 = 192 | OK | Consistent across `15`, `16`, `17`. Confirmed `num_recycle: 3` in AF2 config. |
| A-C15 | ESM line is MIT, EvolutionaryScale → CZ Biohub | **WRONG (inherited)** | Licensing, ownership, weights location and the still-live-old-licence-pages trap are all correct. But "**The Forge API has been retired**; a token for it cannot be issued" is wrong — it **migrated** to biohub.ai; `forge.evolutionaryscale.ai` redirects there and the client classes still say "Forge". Repaired in `14` and `23` (3 sites). |
| A-C16 | AF3 code Apache 2.0 (June 2026), weights restricted | OK | Confirmed: relicensed in v3.0.3, 2026-06-09. |
| A-C17 | ProteinGym: ProSST is rank 3, not leader | OK | **Verified against the live CSV:** AIDO Protein-RAG 0.518, VenusREM 0.518, ProSST K=2048 0.507. VespaG rank 16 at 0.458 and still top sequence-only. Every number in module 23 matches. |
| A-C18 | Wang & Cho superseded by Goyal et al. | **PARTIAL** | Fixed in `20/theory.md`. **`20/tips.md:133` still billed Wang & Cho as "Theoretical justification for PLL on MLMs".** Repaired. |
| A-C19 | SolubleMPNN / membrane-protein rationale | OK | |
| A-C20 | Wrong arXiv IDs, invented AMPLIFY title | OK | Both bad IDs gone; ProSST and AMPLIFY citations verified correct. |
| A-C21 | ESM3's seven tracks; sizes 1.4B/7B/98B | OK | Invented GO/EC vocabularies replaced; a Pitfall now names the error. |
| A-C22 | Perplexity 10.45 → 6.37 | OK | |
| A-C23 | Fabricated "ESMFold pTM" row | OK | Deleted, and replaced with a Pitfall explaining why it cannot be right. |
| A-C24 | Module 13's conclusion | OK | |
| A-C25 | Module 10's shallow-MSA claim | OK | |
| A-C26 | Module 11 mask off-by-one | OK | Prose, diagram and code now agree on token index 15. |

### Significant (47) — all checked

All **OK** except those listed:

| # | Subject | Status | Note |
|---|---|---|---|
| A-S4 | ESMFold speed 6× / up to 60× | **PARTIAL** | Prose correct and well-explained. But the comparison table still gave AF2's forward pass as "seconds to tens of seconds" against ESMFold's 14.2 s at 384 residues — which cannot be 6× slower. Repaired to ~85 s. |
| A-S14 | ESM-2 saw ~65 M unique sequences, not ~50 M | **PARTIAL** | Fixed in `10`, `13`, `17`. **Left at "~50 M" in `20/theory.md:85` and `22/problem.md` (mermaid node + body text).** Repaired. |
| A-S29 | Biopython gap-score default changed at 1.86 | **PARTIAL** | Fixed in `06/theory.md` and `06/tips.md`. **Left wrong in `06/solution.md`, `06/starter/python.py` and `06/solution/python.py`.** Repaired. Module 06 has no `expected_output`; re-ran the solution and its printed block still matches `problem.md` exactly. |
| A-S36 | 15B branch downloads ~60 GB before it can OOM | **PARTIAL (prose only)** | A correct warning was added to `problem.md` telling the learner to guard it — but the reference solution, starter and tips all still did the unguarded `from_pretrained`. Repaired: `solution/python.py` now requires `ESM_TRY_15B=1` and checks free disk and `torch.cuda.mem_get_info()` before touching the network; starter TODO, tips snippet and the illustrative output updated to match. |
| A-S41 | Hayduk series citation | **PARTIAL** | Fixed in `10`. `17/tips.md` still said "Hayduk's PLM primer Part III" with no URL. Repaired. Separately, `15` and `16` cited Part II's URL while describing Part I's content — repaired to Part I. |
| A-M23 | 37 % hydrophobic, not 38 % | **PARTIAL** | Fixed in `05/problem.md`; **left at "~38 %" in `05/solution.md`.** Repaired. Graded output is 57/154 = 37.0 %. |

Verified correct and worth recording because they were the load-bearing ones: A-S1 (esmGFP/tagRFP), A-S2/A-S3 (ESM3-open is the full 1.4 B; ESMC licences), A-S5 (LigandMPNN ~5,000× smaller — 2.62 M vs 15 B confirmed), A-S6 (RFdiffusionAA came first), A-S7 (OpenStructure is Schwede group / SIB / Biozentrum, explicitly not DeepMind), A-S8 (lDDT link now SWISS-MODEL, live), A-S9 (`scripts/fold.py`, archived-repo note), A-S10 (Verkuil is ESM2, not ESM-IF1), A-S11 (625 GPU-hours / 870 GPU-days), A-S12, A-S13 (DPO non-convex in θ), A-S15, A-S16 (Seq2Pair + attention maps), A-S17 (fabricated Ovchinnikov citation replaced with the real Science 2017 paper — Crossref-confirmed), A-S18/A-S26/A-S43 (the WGK tryptophan, below), A-S19, A-S20 (Extra MSA Stack), A-S21, A-S22, A-S23, A-S24 (api.colabfold.com), A-S25, A-S27, A-S28, A-S30 (Nobel citation), A-S31 (parameter counts), A-S32, A-S33, A-S34, A-S35, A-S37, A-S38, A-S39, A-S40, A-S42, A-S44, A-S45, A-S46, A-S47.

### Minor (49) — sampled, ~30 checked

All sampled items **OK**: A-M1, A-M3, A-M5, A-M6, A-M7, A-M8, A-M9, A-M10, A-M11, A-M12, A-M13, A-M14, A-M15, A-M16, A-M17, A-M18, A-M19, A-M21, A-M22, A-M24, A-M25, A-M26, A-M27, A-M28, A-M29, A-M31, A-M32, A-M33, A-M34, A-M35, A-M37, A-M38, A-M39, A-M40, A-M41, A-M42, A-M43, A-M44, A-M45, A-M46, A-M47, A-M48.

Two exceptions:

- **A-M2** — `15/theory.md` now correctly attributes the minutes to MSA search. OK.
- **A-M20** — the "~2020" mmCIF date was **deleted rather than corrected**; the section no longer says when mmCIF became authoritative (2014). Not wrong, but information was lost. Left as is.
- **A-M36** — the 1.4 GB attention term in `13/theory.md` was **not fixed**; it still assumed all 33 layers' maps are held simultaneously. Repaired with a Pitfall noting they are transient (~42 MB/layer) unless `output_attentions=True`.

### Section B (staleness) and Section D (inconsistencies)

Spot-checked; substantially all applied. Notable:

- **B10** ESMFold2 added to module 17 — but with unverifiable specifics; see Section 3.
- **B11** the `fair-esm` archived note landed in `09/theory.md` (date was wrong; corrected).
- **B15** CASP16 section added to module 24 — with two errors; see Section 3.
- **B17** co-folding memorisation section added — one number unsourceable; see Section 3.
- **B20 / D16** `course.yaml` now says "Thirty short modules"; there are exactly 30 module directories. Correct, and the description now names AlphaFold3, co-folding and CASP16.
- **D9/D10** `wt_bias` reconciled to 2.0 everywhere, and the 7/12 miscount fixed — but the surrounding block was fabricated; see Section 3.
- **D11** module 18's three VRAM figures reconciled to ~6–7 GB — but the reconciliation broke the table; see Section 3.
- **D17** all four previously-orphaned SVGs are now both referenced in prose and documented in `FIGURES.md`.
- **D18** the GDT_TS > 90 "experimental quality" folklore is now an explicit `**Aside:**` in module 4 flagging it as unsourced. Well handled.
- **D30** **not addressed.** `25-final-test` was not touched; it has 12 questions and still has no coverage of module 14 (ESM3, structure tokens, multimodal generation). Not an error — a coverage gap. Left for a content decision.

---

## Section 2 — independent re-verification of the highest-stakes numbers

Checked against primary sources without reference to either report.

| Claim | Course says | Verified | |
|---|---|---|---|
| ESMFold backbone | ESM-2 3B, 690 M trunk | 3B (`esm2_t36_3B_UR50D`), 690 M | ✓ |
| ESMFold recycling | recycles through a 48-block trunk | 48 folding blocks, `max_recycles = 4` (3 recycles), 8 IPA blocks | ✓ |
| ESMFold vs AF2, CASP14 | 0.68 vs 0.85; CAMEO 0.83 vs 0.88 | identical | ✓ |
| ESMFold speed | 14.2 s at 384 res on a V100, ~6× one AF2 forward pass, up to ~60× on short sequences | identical, and the conditions are stated correctly | ✓ |
| AF2 Evoformer | 48 blocks, c_m 256, c_z 128, 8 heads × 32 | confirmed in `alphafold/model/config.py` | ✓ |
| AF2 recycling | four trunk passes from `num_recycle = 3` | confirmed | ✓ |
| AF2 CASP14 | median GDT_TS 92.4 | confirmed (CASP14 companion paper; z-score 244.0 vs runner-up BAKER 90.8) | ✓ |
| AF3 diffusion steps | 200 at inference | confirmed in AF3 source | ✓ |
| AF3 trunk | 4-block MSA module, MSA discarded, 48-block Pairformer with no MSA | confirmed | ✓ |
| AF3 licensing | code Apache 2.0 since June 2026; weights restricted | confirmed (v3.0.3, 2026-06-09) | ✓ |
| AF3 inverse folding | cannot do it | confirmed — no sequence-generation head | ✓ |
| ProteinMPNN | random decoding order; 52.4 % vs 32.9 %; k=48; 3+3 layers, dim 128; ~1.7 M params | confirmed (1.66 M exactly; default checkpoint `v_48_020`) | ✓ |
| LigandMPNN | 2.62 M params; 63.3/50.5/77.5 recovery | confirmed | ✓ |
| ESM licensing | whole line MIT, weights at `huggingface.co/biohub`, CZ Biohub acquisition Nov 2025 | confirmed | ✓ |
| Forge API | "retired, no token can be issued" | **wrong — migrated to biohub.ai** | ✗ fixed |
| ESM3 sizes | 1.4 B / 7 B / 98 B; only 1.4 B has public weights | confirmed | ✓ |
| ProteinGym | 0.518 / 0.518 / 0.507, ProSST rank 3, VespaG rank 16 at 0.458 | confirmed against the live summary CSV | ✓ |
| TM-score d₀ | 2.26 / 3.65 / 5.27 / 7.94 / 10.54 | recomputed independently | ✓ |
| TM-score thresholds | > 0.5 same fold, ~0.17 random | confirmed (note: 0.20 also circulates, from Zhang & Skolnick 2005) | ✓ |
| WGK tryptophan | position A12, helix A | confirmed. UniProt P02144 W15 = mature Trp14 = **A12**, in the **A helix** (~res 3–18); the E helix is ~58–77, anchored by distal His64 = E7. Consistent in modules 6, 7, 11, 12 and 18. | ✓ |
| Module 13 scaling | perplexity 10.45 → 6.37, ~21 % cross-entropy reduction, no fitted power law | confirmed; the arithmetic checks | ✓ |
| Module 07 information content | ≈ 78.5 bits | recomputed from the module's own expected output: 78.47 | ✓ |

Three CASP16 / co-folding claims did **not** survive re-verification — see below.

---

## Section 3 — newly discovered errors (caught by neither review)

1. **`21-proteinmpnn` — the worked example is fabricated, and the code is deterministic.** `problem.md` and `solution.md` showed candidates recovering 12/12 (100 %), 10/12 and 8/12 at log-probs −3.142 / −8.917 / −14.583. The reference solution seeds a generator per sample, so it is fully reproducible — and it actually prints 5/12, 1/12, 1/12, 2/12, 3/12 at log-probs −22.0 to −33.3. The September review noticed the 7/12 miscount and that the block "reads as hand-written"; it did not run the code. Consequently `tips.md`'s sanity check ("recovery should average 30-50 %", "log-probability between −5 and −30") was also wrong — the real average is ~20 % and the range −20 to −35. **Fixed:** real output pasted in both files, sanity bands corrected in `tips.md` and `solution.md`, and the "the stub hovers in the 30–50 % range" claim in `problem.md` replaced with the honest ~20 % against a 5 % chance baseline.

2. **`18-esmfold-local/theory.md` — the VRAM table became non-monotone.** Reconciling D11 raised the 30-residue row from ~3 GB to ~6–7 GB but left 100 residues at ~4 GB, so memory *fell* with length. Fixed to ~7 GB, which also matches the ~6–7 GB weights floor the rest of the module now states.

3. **`18-esmfold-local/problem.md` — "for a 200-residue protein you'll need 16 GB and chunked attention"**, against theory.md's ~7–8 GB at 200–300 residues. Rewritten to point at the table.

4. **`17-esmfold-vs-msa/tips.md` — a leftover sentence negating the Pitfall directly above it.** The section correctly explained that the 690 M folding machinery is "not the 10⁷-scale thin decoder the summaries describe" and then closed with "This is why 'fold a protein' with ESMFold is essentially equivalent to 'run ESM-2' plus a thin decoder." Rewritten.

5. **`23-scaling-walls-and-modern-plms/theory.md` was never touched by the correction pass** and drifted from the corrected `problem.md`: it still listed Foldseek-3Di structure tokenisation as a speculative future direction, when SaProt exists, is benchmarked on ProteinGym, and `problem.md` now discusses the SaESM-2 / SaAMPLIFY retrofits. Its MLM-objective formula also used $x_{\setminus i}$ where module 11's corrected notation is $\mathbf{x}_{\setminus \mathcal{M}}$. Both fixed.

6. **`20-log-likelihood-scoring/solution.md` — "AlphaFold2 also has a 'predicted fitness' mode via ΔpLDDT".** No such mode exists. Replaced with a pointer to the MSA-based predictors (GEMME, EVmutation, DeepSequence) that ProteinGym actually benchmarks PLL against.

7. **A dead citation link and two wrong image attributions.** `19-structure-quality/tips.md` cited the original GDT_TS paper via a ScienceDirect PII that Elsevier's own article locator rejects — the PII prefix belongs to *Acta Cryst D*, which Elsevier never hosted; Zemla et al. 1999 is *Proteins* 37(S3):22–29. Replaced with the Wiley DOI. In `FIGURES.md` and prose, the 1EFN alpha-helix image was CC BY-SA 3.0 **with no author named** (attribution is the one thing BY-SA requires — it is Juergen Bode), and the 2QIP contact map was labelled CC BY-SA 3.0 when Commons has it as author-released public domain. Both corrected in `FIGURES.md` and in the two module captions.

---

## Section 4 — errors inherited from the September report

The correction pass applied these faithfully. The report was wrong.

1. **Forge is not dead.** The report said "the Forge API is dead (301-redirects to biohub.ai)". It migrated: the endpoint now lives at biohub.ai, `forge.evolutionaryscale.ai` redirects there, and the client classes still carry `Forge` in their names. The course had absorbed this as "retired; a token for it cannot be issued" — which then **contradicted its own statement, 14 lines earlier, that ESM3's 7 B and 98 B "remain API-gated"**. If the only API is dead, nothing is gating them. Corrected in `14/problem.md` (×2) and `23/problem.md` (×2) to say the API moved, and that the 7 B/98 B have no public weights and are reachable only through Biohub's hosted API.

2. **CASP16 was assessed in 2024, not 2026.** The course said "run in 2024, assessed in *Proteins* vol. 94 issue 1, 2026". Targets ran May–Aug 2024, assessment that autumn, conference December 2024; 2026 is the journal *issue* date. Corrected, with a parenthetical warning because this is an easy trap. CASP17 dates were also off (the course said the season closed 11 September 2026 with results on 30 November); the verified schedule is a season running from late April 2026 through the summer with the conference in Rome, 1–5 December 2026.

3. **"AF3 was 13th of 110 on protein domains" is one ranking among several, and the course presented it as the finding.** The official CASP16 assessment places the AF3 server *second* on protein domains, statistically indistinguishable from the other leaders, and describes specialised pipelines as showing "a small but sizable improvement over AF3" on assemblies. The 13th-of-110 figure comes from Elofsson's separate re-ranking, which scores differently. Both are in the literature; the course's framing ("everywhere else it was mid-field") is not supportable. Rewritten to present both, and to land on the defensible summary: AF3 is at or near the top almost everywhere, clearly first only on ligands, and where it is beaten it is beaten by pipelines that wrap it — or wrap AF2 — in far more sampling. The antibody–antigen, protein–ligand and nucleic-acid bullets all check out and were left alone.

4. **"AF3 scores ~76 % on PoseBusters but only ~40 % on live CAMEO drug-like ligands" — the second half is unsourceable.** The course billed this as "the single most teachable number here". The 76 % is solid (76.4 % on PoseBusters V1). The ~40 % CAMEO figure could not be traced to any primary source, and it must not be attributed to *Runs N' Poses*, which uses its own PDB-derived set rather than CAMEO. Rewritten to carry the verified contrast (PoseBusters vs post-cutoff novelty-stratified sets) and to flag the 40 % explicitly as uncited. The *Runs N' Poses* citation itself is correct: Škrinjar et al., *Nature Structural & Molecular Biology* 2026, doi 10.1038/s41594-026-01797-5, ~2,600 post-cutoff systems, conclusion as quoted.

5. **ESMFold2's specifics were over-asserted.** The course said "a 7 B folding model … with a looped architecture giving roughly an order of magnitude speed-up". Biohub publish no parameter count, and the architecture description does not match: ESMFold2 is diffusion-based and all-atom (proteins plus nucleic acids, modified residues and ligands — an AF3-class model), shipping as ESMFold2 (single-sequence *or* MSA-conditioned) and ESMFold2-Fast (single-sequence only). Rewritten to what is on the model card, with the parameter count flagged as not published. This also mattered pedagogically: the section's closing line claimed ESMFold2 "scales up" the single-sequence argument, when in fact it re-admits MSAs as an option — which is a more interesting ending, and is now what it says.

---

## Section 5 — cross-module consistency

Every claim appearing in more than one module was collected and diffed. After this pass all of the following agree everywhere they appear:

| Repeated claim | Modules | State |
|---|---|---|
| ESMFold backbone = ESM-2 3B | 4, 11, 13, 17, 18 | consistent |
| ESMFold recycles; only the MSA is removed | 15, 16, 17, 18, 24 | consistent **after this pass** (3 sites were still wrong) |
| ESMFold CASP14 0.68 vs AF2 0.85 | 4, 10, 13, 17 | consistent |
| AF2 = four trunk passes, 48×4 = 192 | 15, 16, 17 | consistent |
| c_m 256 / c_z 128 / 8 heads × 32 | 15, 16, figure script | consistent |
| AF3 Pairformer has no MSA | 15, 24 (problem + theory) | consistent **after this pass** |
| ESM-2 saw ~65 M unique sequences | 10, 13, 17, 20, 22 | consistent **after this pass** (3 sites said ~50 M) |
| ESM-2 650M = 652,357,590 params | 11, 12, 13 | consistent |
| WGK tryptophan = A12, helix A | 6, 7, 11, 12, 18 | consistent |
| ProteinMPNN 52.4 % / random order / k=48 | 21, 24 | consistent |
| ESM line MIT, weights at `biohub` | 13, 14, 17, 23 | consistent |
| ESM3 = 1.4 B / 7 B / 98 B | 14, 23 | consistent |
| Biopython gap defaults (0 → −1 at 1.86) | 6 (theory, tips, solution, both .py) | consistent **after this pass** |
| Masked marginal is an approximation | 20 (theory, problem, tips, solution) | consistent **after this pass** |
| pLDDT bands (>90 / 70–90 / 50–70 / <50) | 17, 18, 19 | consistent |
| TM-score 0.5 / 0.17 thresholds | 19 (theory, figure) | consistent |
| Myoglobin 154 aa (human) vs 1MBN 153 (sperm whale) | 1, 5, 18 | consistent, and the species mismatch is called out |
| Folding timescales | 2, 3, 4 | consistent |
| PDB size ~200,000 | 4 | consistent |
| CASP14 median GDT_TS 92.4 | 4, 19 | consistent **after this pass** (19 said "median domain score"; harmonised) |

One residual, left deliberately: `17/theory.md`'s AF3 section still frames the ESMFold-vs-AF3 choice in "2024-2025" terms. It is stale phrasing rather than a false claim, and `problem.md` already redirects the reader to module 24 for the current landscape.

---

## Section 6 — figures

`tools/course-figures/protein_folding_figures.py` runs clean and writes all **18** SVGs (three benign `tight_layout` warnings). Re-run after every edit in this pass; still 18.

- Every figure is referenced from prose. The four previously-orphaned SVGs (`01-side-chain-space`, `02-ramachandran`, `03-folding-funnel`, `04-levinthal`) are now wired into modules 1–4 and documented. **D17 resolved.**
- Captions were checked against what each figure actually computes. Spot-verified in the generator source: the d₀ figure's marker positions (L = 50, 100, 300, 800) match its caption and use the correct formula; `19-structure-metrics`'s three perturbations (1 Å noise / 30° hinge / 20-residue loose tail) match; `13-esm2-family`'s 24 GB reference line matches; `11-masked-prediction`'s 15 % and 80-10-10 split match.
- **The "diminishing returns" class of error is gone.** `22-campaign-rounds` plots a concave curve, and the prose beside it now says "Going from 1 % to 5 % buys more than going from 20 % to 35 %" — which is what the curve shows, and the figure's own in-panel annotation says the same thing.
- `FIGURES.md` accurately describes the 18-figure set. Two attribution errors found and fixed (see Section 3, item 7); the remaining 11 Wikimedia rows and all 8 PDBe renders verified correct.

---

## Section 7 — code and graded output

- **No solution logic was changed**, so no `expected_output` needed regenerating. Re-ran all four graded solutions that have one and can run here — `05`, `07`, `08`, `19` — and all four reproduce `expected_output/python.txt` byte-for-byte after this pass.
- `06` has no `expected_output`; re-ran it and its printed block still matches `problem.md` exactly (`Identity: 10/30 (33.3%)`).
- `13/solution/python.py` and `13/starter/python.py` were edited (the 15B guard) and both parse; module 13 has no `expected_output`, and the illustrative output in `problem.md` was updated to match the new skip message.
- `21` has no `expected_output`; its solution was executed and confirmed deterministic, which is what exposed the fabricated worked example.

---

## Section 8 — could not verify

1. **Modules 09, 11, 12, 13, 18 execution.** `uv` resolves to CPython 3.14 here, for which no `torch` wheel exists (`torch` 2.4.1 ships cp38–cp312 only). Module 09's solution could not be run. Findings for these modules rest on reading the code plus Hub metadata, as in the September review. Worth a run on a 3.12 environment — module 09 in particular has an `expected_output` that has never been executed by either pass.
2. **AF2's free-modelling median GDT_TS 88.5** (`04/problem.md`, `16/problem.md`). The overall 92.4 is confirmed; the free-modelling median could not be traced to a primary source. The widely-circulated alternative is 87.0, also unconfirmed. Left as is, flagged here.
3. **AF3's 20-step training-time mini-rollout.** The course cites it in a Pitfall contrasting it with the 200 inference steps. The 200 is confirmed in source; the 20 lives only in AF3's Supplementary Information, which could not be fetched. Multiple secondary sources agree. Low risk.
4. **AF3 ≈40 % on live CAMEO drug-like ligands.** Now explicitly flagged as uncited in the course text rather than asserted.
5. **ESMFold2's parameter count.** Not published by Biohub; the course no longer states one.
6. **`Runs N' Poses` per-method success percentages.** The paper's conclusion is verified; the per-method table is behind a paywall. The course quotes the conclusion, not the table — fine as it stands.
7. **The remaining `UNVERIFIED` items the September review listed** and the correction pass chose to keep with hedging language: the g-DPO cluster-size hyperparameters (`22/theory.md`), the Cradle predictor-ensemble claim, the wall-clock tables in `17/theory.md`, the sub-1 Å claim in `18/theory.md`, the ProSST "40 nearest residues" figure. All are now hedged in the text rather than asserted, which is the right treatment; none was independently confirmed here.
8. **Quiz keying.** Both `quiz.yaml` files were read but answers were not re-derived from scratch; the September review checked them exhaustively and found one ambiguous distractor (A-M34), which is fixed. Module 25's lack of module-14 coverage (D30) is unaddressed and is a content decision, not an error.
