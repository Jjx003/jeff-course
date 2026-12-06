# `protein-folding` — second, independent review of 14.5, 19.5, 21.5, 22.5

**Reviewed:** 2026-09-21 · **Scope:** `courses/protein-folding/14.5-distogram-to-coordinates/`,
`19.5-structure-metric-drill/`, `21.5-self-consistency/`, `22.5-sequence-optimisation/`.
Nothing outside these four directories was modified. · **Standing:** second pass, auditing
`docs/protein-folding-new-modules-review-2026-09.md` (hereafter "R1") as a set of claims
rather than as ground truth. · **Method:** every R1 edit re-checked against the primary
source — the Nature/Proteins PDFs for AlphaFold1, the BindCraft and ColabDesign
repositories at `main` plus the published Nature paper, the ProteinMPNN, lDDT, GDT,
TM-score and Xu & Zhang papers, the live AlphaFold DB FAQ, ExPASy and the UniProt release
statistics. All three solution scripts re-run; the drill's fourteen item types exhaustively
enumerated over their full parameter grids under the real `DrillView` sampling and
tolerance rules.

---

## Verdict

**R1's edits are, with one exception, correct.** I audited all twenty-four and overturned
none of the substantive corrections; three needed refinement and one enrichment claim had
to be deleted as unverifiable. The single most consequential thing to record is a negative
result: I went into this expecting R1's BindCraft helicity claim to be backwards, built a
case for it, and it was **wrong** — the claim is right, and four independent lines of
evidence say so. R1's AlphaFold1 rewrite is right down to the wording; its BindCraft loss
weights and ColabDesign quadratic anneal are verbatim correct against the repositories; its
ProteinMPNN, Kabsch, hydrophobic-moment and ESMFold-VRAM fixes all hold.

The defects I found are my own findings, not R1's reversals, and they cluster in the
places R1 declared out of bounds. Section B of R1 — "verified correct, so do not
re-check" — contained **two real errors**: the TM-score random-pair floor of 0.17 is the
gapless-threading baseline, not the structural-alignment one (TM-align on random pairs
returns ≈0.3, and the module attributed 0.17 to "a survey of structural alignments"), and
the lDDT definition omits its mandatory intra-residue exclusion. The drill, which R1
declared safe, has a **grid the taught mental-math method cannot actually solve**: 11 of
48 TM-contribution parameter combinations fail the tolerance if a student follows tips.md
exactly. And R1's own new BindCraft text quietly upgraded a *recommendation* in the paper's
Methods ("we usually pick 10 designs for experimental testing") into a statement of what
the campaign did (it tested 9 to 53 per target).

Counts: **1 R1 enrichment deleted** as unverifiable, **3 R1 edits refined**, **20 R1 edits
upheld unchanged**, **8 new defects found and fixed**. Nothing was found that changes any
printed number: `21.5/expected_output/python.txt` still reproduces byte-for-byte, and
`node tools/course-packs/manager.mjs validate` passes.

---

## Section A — audit of every R1 edit

### The three R1 called critical

| R1 | Verdict | Primary source and finding |
|---|---|---|
| **N-C1** AlphaFold1 reference network: features *removed*, not shuffled; sees only chain length and a glycine flag | **UPHELD, verbatim** | Senior et al. 2020 main text: "computed by training a small version of the distance prediction neural network on the same structures, **without sequence or MSA input features**." Methods, "Distance potential": "The reference distribution is not conditioned on the sequence, but to account for the atoms between which we are predicting distances, we do provide a binary feature δ to indicate whether the residue is a glycine (Cα atom) or not (Cβ) **and the overall length of the protein**." SI eq. (2) confirms the log-domain subtraction. R1's rewrite is right, including "smaller" (Nature says "a small version"). *Two footnotes for the record, neither worth an edit:* the companion Proteins paper says "the same network architecture" rather than a smaller one, and the paper's own notation is `P(d_ij | length, δ)` — the glycine flag is part of the conditioning, so `p_ref(d | L)` is a mild simplification that the surrounding prose repairs. |
| **N-C2** BindCraft hit-rate direction | **UPHELD in direction, REFINED in substance** | The old text (experimental hit rates *below* in-silico pass rates) was indeed backwards, and R1 was right to rewrite it. But the replacement carried two problems, both now fixed — see "R1 edits refined" below. |
| **N-C3** Random-24-mer hydrophobic moment is 0.54, not 0.1; now measured rather than asserted | **UPHELD** | Re-ran `22.5/solution/python.py` on the supplied venv (numpy 2.5.3, torch 2.4.1+cpu): prints `Hydrophobic moment: 2.653  (random 24-mers average 0.54)`. The value is computed from the same 200 seed-0 sequences used for the score baseline, so it cannot drift from the prose. `design_length = L` (N-S5) is present in both solution and starter and the length sweep restores correctly. |

### The ten R1 called significant

- **N-S1 — distogram is Cβ–Cβ, Cα for glycine; 64 bins, 2–22 Å; final bin a catch-all. UPHELD, verbatim.** Methods, "Distogram prediction": "The target is a quantification of the distance between the Cβ atoms of the residues (or Cα for glycine). We divide the range 2–22 Å into 64 equal bins," and "Because the final bin accumulates probability mass from all distances beyond 22 Å…". Glycine really is Cα, not a virtual Cβ. AF2's auxiliary distogram head uses the identical convention (AF2 SI §1.9.8), so 14.5's continuity claim holds. *Incompleteness, left alone:* DeepMind's released `alphafold_casp13` code clamps the **lowest** bin too ("distances lower than `min_range` were counted in the lowest bin"). The module's asymmetric phrasing is not wrong, and Cβ–Cβ under 2 Å does not occur.
- **N-S2 — elongation weakness demoted to an explicit inference. UPHELD, and the absence is confirmed.** A full-text sweep of the Nature paper (main text, every Methods subsection, all ten Extended Data legends, the SI) and the companion *Proteins* paper for `elongat`, `extended conformation`, `globular`, `radius of gyration`, `aspect ratio`, `compact` returns **zero** hits. No accuracy breakdown by target shape exists, and no weakness is attributed to the 22 Å cap anywhere. The two things the paper *does* say — the catch-all final bin, and the spline fitted only to 18 Å because "greater distances are harder to predict accurately" — are exactly what 14.5 now says in their place. This was the right call.
- **N-S3 — ProteinMPNN core recovery is 90–95 %, not 60–80 %. UPHELD.** Dauparas et al. 2022, PMC9997061, verbatim: "In all three cases, sequence recovery correlated closely with residue burial ranging from 90–95% in the deep core to 35% on the surface (Figure S1B)." **Context, since it was asked about specifically:** "all three cases" means the 690-monomer, 732-homomer and 98-heteromer test sets together, on **native PDB backbones without added noise** — the paragraph sits before the backbone-noise section. So it is *not* single-chain only; it spans all three oligomeric states. It is also a different experiment from the 402-monomer Rosetta comparison quoted two paragraphs earlier in `21.5/theory.md`. The module's wording ("ProteinMPNN's own recovery runs from 90–95 % in the deep core down to about 35 % on the surface") does not claim otherwise and is accurate as written. The 52.4 % / 32.9 % figure is confirmed verbatim, on 402 monomer backbones, Rosetta `PackRotamersMover` with `beta_nov16`.
- **N-S4 — $20^{100} \approx 10^{130}$, fifty orders of magnitude. UPHELD.** $100 \log_{10} 20 = 130.1$; against $10^{80}$ atoms that is fifty orders. Arithmetic re-done.
- **N-S5 — `set_length()` global-rebinding bug. UPHELD.** Both `22.5/solution/python.py:198` and `starter/python.py:182` capture `design_length = L` and restore it after the sweep. Re-ran; every printed value is unchanged, and the `(random {L}-mers average …)` line now prints 24 rather than 240.
- **N-S6 — BindCraft loss terms and weights. UPHELD, every number, verbatim.** `settings_advanced/default_4stage_multimer.json` at `main`: `weights_con_intra: 1.0`, `weights_con_inter: 1.0`, `weights_pae_intra: 0.4`, `weights_pae_inter: 0.1`, `weights_plddt: 0.1`, `weights_rg: 0.3`, `weights_iptm: 0.05`, `weights_helicity: -0.3`. Paper Methods lists the identical set. The keys are genuinely consumed — `functions/colabdesign_utils.py` `binder_hallucination` updates `af_model.opt["weights"]` with `pae`/`plddt`/`i_pae`/`con`/`i_con`, then `add_rg_loss`, `add_i_ptm_loss` and `add_helix_loss`.
  **The helicity direction — I tried to overturn this and failed.** I suspected "negative by default, biasing *away* from all-helical binders" was backwards, on the theory that ColabDesign's helix term is pre-negated. It is not. `add_helix_loss` is defined in BindCraft's own `functions/colabdesign_utils.py`, and the quantity weighted is `_get_con_loss(..., cutoff=6.0, binary=True)` averaged over `offset == 3` pairs — which is `-log P(d < 6 Å)`, a genuine loss that is *low* when the i,i+3 contact is present. ColabDesign minimises `sum(v * w[k])`, so a weight of −0.3 **maximises** that loss and suppresses i,i+3 contacts. The repo README says so outright ("negative values bias towards beta sheets"), the paper says so twice ("To mitigate the generation of purely alpha-helical binders, we apply a 'negative helicity loss'"; Extended Data Fig. 1b legend: "Negative values that discourage the formation of alpha-helices"), and the presets corroborate (`betasheet_4stage_multimer.json` → −2.0; `peptide_3stage_multimer.json` → +0.95). **R1 was right and I was wrong.** The module's phrasing — "away from *all-helical* binders" — is also the precisely correct strength: −0.3 is a mild de-biasing that avoids *purely* helical output, not an anti-helix push; BindCraft's defaults still produce predominantly helical binders.
- **N-S7 — soluble ProteinMPNN with a fixed interface; filters are AF2 confidence + Rosetta interface metrics + self-consistency RMSD. UPHELD.** Repo defaults: `mpnn_weights: "soluble"`, `mpnn_fix_interface: true`, `num_seqs: 20`, `sampling_temp: 0.1`, `backbone_noise: 0.00`. `settings_filters/default_filters.json` has 56 active thresholds reducing to 17 distinct metrics: five AF2 confidence (pLDDT, pTM, i_pTM, i_pAE, binder pLDDT), eight Rosetta (binder energy, surface hydrophobicity, shape complementarity, ΔG, ΔSASA, interface residues, interface H-bonds, unsatisfied H-bonds), two structure/composition, and **two RMSD-based** (`Binder_RMSD ≤ 3.5`, `Hotspot_RMSD ≤ 6`). R1's "2 of ~15" is right.
- **N-S8 — BindCraft title word order. UPHELD.** Crossref: "One-shot design of functional protein binders with BindCraft". Corrected in both `21.5/tips.md` and `22.5/tips.md`.
- **N-S9 — ESMFold VRAM 7–10 GB rather than 15–20 GB. UPHELD as an internally consistent cross-reference.** Module 18 says a 30-mer needs ~6–7 GB with an FP16 backbone, comments `~10 GB VRAM`, and recommends 16 GB; 7–10 GB for a 50-mer is the right interpolation and 21.5 now attributes it explicitly ("On module 18's numbers"). *Caveat for the record:* the underlying module-18 figure is itself on the low side — ESM-2 3B in FP16 is ~6 GB of weights and the folding trunk adds ~2.8 GB in FP32, so ~9 GB before activations. Module 18 is out of scope; the cross-reference is honest about where the number comes from.
- **N-S10 — Kabsch determinant correction credited to the 1978 note. UPHELD, and it resolved a real contradiction.** The 1978 abstract, verbatim: "A method is discussed for obtaining the best **proper** rotation to relate two sets of vectors." The 1976 abstract says only "A simple procedure is derived which determines a best rotation … by minimizing the weighted sum of squared deviations. The method is generalized for any given metric constraint on the transformation." The word "proper" appears only in 1978, and the note's whole two-page purpose is that case. *Honest limit:* I could not read the 1976 body — IUCr, Wiley and doi.org all 403 automated clients and Unpaywall reports no OA location — so I cannot prove the 1976 paper is silent on the determinant. Both modules as written only make the positive claim (the correction *is* in the 1978 note), which is well supported, so no edit was needed. Had either asserted "and not in the 1976 paper", I would have hedged it.

### The eleven R1 called minor

All eleven upheld. Spot-checks against the primaries:

- **N-M1 (36 → 33 rigid residues).** Confirmed by reading the code rather than the prose: `hinge_decoy(loop_index=1)` walks `SEGMENTS = [H14, L4, H14, L4, H14]` and lands on `i = 32`, twisting `psi2[32]`. `build_ca` places `ca[i]` using `psi[i-1]`, so residues 0–32 — **33** of them — are untouched and 33–49 swing. 33 is right; 36 was not.
- **N-M2 (43 residues inside 4 Å).** Run output: "Residues beyond 4 A: 7" of 50. 43 is right.
- **N-M3 (53 → 52 finite-difference calls).** $2(L-1) = 52$ variables at $L = 27$; SciPy's L-BFGS-B `2-point` default costs $n$ extra evaluations per gradient. Right.
- **N-M4 ("RMSD cost of that choice").** Present and consistent across `solution/python.py:269`, `starter/python.py:307` and `problem.md:127`. Run prints `0.00 A`.
- **N-M5 (compute, not wall clock).** Extended Data Fig. 4 legend: "Computation is measured as the product of the number of (CPU-based) machines and time elapsed." The UCL manuscript's corresponding figure has an extractable x-axis running 0 → 350 hours. R1's "hundreds of CPU-hours spread across a cluster" is defensible for the actual CASP13 protocol — 5,000 runs per chain balanced over $(50+L)/2$ workers — though the paper's own word for the budget is "modest" and the accuracy curve is flat past roughly 50 h.
- **N-M6 (650 bits is an upper bound).** $3.689 - 1.583 = 2.106$ nats $= 3.04$ bits; $\times 215 = 653$. The independence caveat is the right one.
- **N-M7 ($20L$ vs the $19L$ neighbourhood).** Correct, but it left a self-contradiction two sentences later — fixed, see new findings.
- **N-M8 (`hypot` → explicit `sqrt`).** Applied in `22.5/starter/python.py:70`. The remaining `np.hypot` at line 171 is in the provided numpy `describe()`, not the differentiable path, so tips.md's advice is not contradicted.
- **N-M9, N-M11 (19.5 wording and the lDDT title).** Both applied.
- **N-M10 (softened inverse-folding claim in `21.5/solution.md`).** Applied.

### R1's "enrichment added while fixing"

- **AlphaFold1 spline, first 51 of 64 bins, out to 18 Å, constant extrapolation. UPHELD, verbatim.** Methods: "the potential was only fitted up to 18 Å (determined by cross-validation), with a constant extrapolation thereafter." Extended Data Fig. 3 legend: "In CASP13, splines were fitted to the first 51 of 64 bins." Arithmetic agrees: $2 + 51 \times 0.3125 = 17.94$ Å.
- **CASP13 restart protocol. UPHELD, every figure.** Methods, "Structure realization by gradient descent": "A pool of the 20 lowest-potential structures is maintained and once full, we initialize 90% of trajectories from those with 30° noise added to the backbone torsions (the remaining 10% still being sampled from the predicted torsion distributions). … In CASP13, we obtained 5,000 optimization runs for each chain. … this work load was balanced across (50 + L)/2 parallel workers."
- **BindCraft stage names and the 75/45/5/15 budget. UPHELD as a budget; one nuance worth knowing.** The config keys are `soft_iterations: 75`, `temporary_iterations: 45`, `hard_iterations: 5`, `greedy_iterations: 15`; the stage *names* the module uses match BindCraft's own console output ("Stage 2: Softmax Optimisation", "Stage 4: PSSM Semigreedy Optimisation") and the ColabDesign calls (`design_logits`, `design_soft`, `design_hard`, `design_pssm_semigreedy`). The `4stage` path hand-rolls the schedule and never calls `design_3stage`, so there is no cumulative-argument trap. The one nuance: 75 is internally **50 + 25**, with a pLDDT > 0.65 termination gate at 50 — the paper says so ("After 50 iterations, we terminate trajectories showing poor AF2 confidence scores … continued for a further 25 iterations"). The module says "default budget is 75 / 45 / 5 / 15 iterations", which is true as a budget. Left as is.
- **Semigreedy, not Metropolis. UPHELD.** `design_pssm_semigreedy` is called with `soft_iters=0`, so only the semigreedy half runs; `tries = ceil(length * greedy_percentage/100)` candidates per step, each a single substitution biased by pLDDT, best one kept. The paper/repo discrepancy R1 noted in its Section C is real and has a date: `greedy_percentage` was reduced from 5 to 1 in commit `05702c4` on 2025-06-30, after the Nature version. No module cites the number.
- **ColabDesign anneals temperature quadratically from 1.0 to 0.01. UPHELD, verbatim.** `colabdesign/af/design.py`, in `design()`: `if k == "temp": self.set_opt({k:(e+(s-e)*(1-(i+1)/iters)**2)})`. Exponent 2; every other schedule variable ramps linearly on the `else` branch. BindCraft's `design_soft(..., e_temp=1e-2)` against the `temp=1.0` default gives the 1.0 → 0.01 endpoints. The paper's Methods states the same formula in closed form.
- **ESM-IF1 ICML 2022 citation. UPHELD** (`proceedings.mlr.press/v162/hsu22a.html`).
- **Pace & Scholtz scope caveat and the His discrepancy. SPLIT: scope UPHELD, His clause DELETED — see below.**

### R1 edits refined (3) and deleted (1)

1. **`21.5/theory.md` and `21.5/solution.md` — "tests about ten survivors per target" was a recommendation, not a result. FIXED.**
   R1 inserted "~10 filter-passing designs tested per target" as if it described the campaign. The paper's Methods says: "**We then usually pick 10 designs from the top 20 (ranked by i_pTM) for experimental testing**" — guidance, in a sentence that begins "For optimal results, we recommend". What the benchmark actually tested varies by nearly sixfold: 53 designs for PD-1, nine for PD-L1, nine for IFNAR2, 16 for CD45. Both passages now say it is BindCraft's own recommendation and that the reported rates are over "the designs actually tested".
2. **`21.5/theory.md` — the funnel skipped a stage, which made the 0.6–65.9 % denominator wrong. FIXED.**
   The text read "BindCraft samples hundreds to thousands of design trajectories, passes 0.6–65.9 % of its ProteinMPNN-redesigned candidates through in-silico filters". Those are not consecutive steps. The paper: "16.8–62.7% of initial AF2 trajectories showing satisfactory confidence metrics **and** 0.6–65.9% of MPNNsol-optimized designs passing the final computational filters after AF2 monomer complex reprediction." A trajectory-level pLDDT > 0.7 gate sits between them, and the MPNN designs that get scored come only from trajectories that already cleared it (with an early break at two acceptances per trajectory, `max_mpnn_sequences: 2`). As written a reader would compose the two rates, or read 0.6–65.9 % as a fraction of all designs. The passage now names both gates in order. *Note:* R1's report claims it inserted "16.8–62.7 %" into the modules — it did not; that number appeared nowhere in the four directories before this pass. The rest of R1's funnel numbers check out: "hundreds to thousands … to accumulate a hundred that pass" matches Methods verbatim ("at least 100 designs pass computational filters. This generally requires the sampling of about 300–3,000 trajectories") and the repo default (`number_of_final_designs: 100`); "46.3 % on average across targets" is correct, though it is in the Conclusions, not the abstract as R1's report states, and "success" means SPR-detected binding.
3. **`22.5/theory.md` — N-M7's caveat contradicted the sentence after it. FIXED.**
   R1 correctly added that $20L$ overcounts the neighbourhood by the $L$ entries for the residue already present, and then two sentences later called 480 "the size of the neighbourhood". Now: the *gradient* has 480 entries at $L = 24$ and 4,800 at $L = 240$; the *neighbourhood* is what the probes sample.
4. **`22.5/tips.md` — the Pace & Scholtz His clause DELETED as unverifiable.**
   R1 added: "His is 0.66 in Table 3 but 0.61 in the abstract (the average of its protonated and neutral forms, which is the value used here)." The second half is verified — the abstract does give His = 0.61. The first half is not, by any route I or a dedicated agent could reach: the PMC copy of this 1998 article is scanned-PDF-only behind a proof-of-work challenge, Cell Press and ScienceDirect return Cloudflare 403, NCBI E-utilities refuses XML ("The publisher of this article does not allow downloading of the full text in XML form"), browser navigation to both hosts was denied in this environment, and AAindex has no Pace/Scholtz entry. No secondary source anywhere states a separate Table 3 value of 0.66 for His, nor that 0.61 is a His⁰/His⁺ average. And there is a concrete competing explanation: the abstract's own list runs "…Ser = 0.50, Tyr = 0.53, Phe = 0.54, Val = 0.61, **His = 0.61, Asn = 0.65, Thr = 0.66**, Cys = 0.68…" — 0.66 is the value one row down but two. An adjacent-row slip is at least as likely as a genuine table discrepancy, and this is precisely the kind of confident specific that gets memorised. Deleted; the verified scope caveat is kept, and the code's His = 0.61 is the abstract's value, so nothing downstream changes.
   *Pro = 3.16 left in place.* R1 records reading it in Table 3 of the PDF and reverting an earlier wrong correction, the value is consistently attributed to this scale, and the abstract's "excluding proline" is consistent with Pro being tabled but dropped from the discussion. I could not independently confirm it — see Section C.

---

## Section B — new findings (8, all fixed)

These are mine; none appears in R1.

1. **`19.5/theory.md` — the 0.17 random-pair floor was attributed to the wrong kind of comparison.** The text said 0.17 "is what random unrelated pairs score" and sourced both thresholds to "Xu & Zhang's survey of structural alignments". Xu & Zhang 2010 gives *two* random baselines, and 0.17 is not the structural-alignment one. It is the gapless-threading figure: "When the TM-score < 0.17, the P-value is close to 1, which means that any protein structures or computer models at this level of similarity is indistinguishable from random structure pairs" (fitted EVD μ = 0.1512). For a real aligner the same paper says: "the average TM-score of the structural alignment by TM-align on random structure pairs is ∼0.3." A reader comparing TM-align output against 0.17 would call a random hit meaningful. The passage now distinguishes the two and says which to check against. *This was a Section B "do not re-check" item.*
2. **`19.5/theory.md` — the lDDT definition omitted the mandatory intra-residue exclusion.** Mariani et al. 2013: "It is computed over all pairs of atoms in the reference structure at a distance closer than a predefined threshold R₀ (called inclusion radius), **and not belonging to the same residue**." Anyone implementing from the module's description would include bonded intra-residue pairs, which are fixed by geometry and inflate the score. Added, with a note that the sequence-separation exclusion is optional and *off* by default (`sequence_separation=0`; OpenStructure: "considers all pairwise distances except intra-residue distances"). *Also a Section B item.*
3. **`19.5/tips.md` — the mental-math method the drill teaches fails 23 % of its own grid.** The TM-contribution item samples `d ∈ 1…12`, `d0 ∈ {2,4,6,8}` — 48 combinations — and its tolerance is `max(2, 5 % of the answer)`. tips.md gives four anchors (0.5 d₀ → 80 %, d₀ → 50 %, 2 d₀ → 20 %, 3 d₀ → 10 %) and says "Interpolating between those is close enough for the tolerance here." It is not. $1/(1+r^2)$ is convex between $r = 1$ and $r = 2$, so a straight line across that gap overshoots by 3–4 points; I enumerated all 48 combinations and **11 of them fail the tolerance** for a student following the tips exactly (worst: $d = 3, d_0 = 2$ → true 31 %, interpolated 35 %, tolerance 2). Adding a single anchor at $1.5\,d_0 \to 31\,\%$ takes the failure count to **0 of 48**; verified by re-enumeration. tips.md now carries that anchor and says why it cannot be dropped. No change to `drill.yaml`, so grading is untouched.
4. **`14.5/solution.md` — the gradient check costs twenty-four evaluations, not twelve.** `solution/python.py:231-236` loops over 12 randomly chosen coordinates and calls `energy_and_grad` twice each for a central difference. Twelve is the number of coordinates probed; the function-evaluation count is 24. Corrected, with the arithmetic spelled out.
5. **`14.5/problem.md` — an inverted bound on the simulated distogram's results.** The pitfall read "Treat the RMSDs you get here as an upper bound on what the method achieves." The blurred-truth distogram is kinder than any real prediction, so the RMSDs it produces are optimistically *low* — a floor, not a ceiling. As written a reader could take 0.19 Å as the most AlphaFold1 could ever manage. Reworded to "a floor — the best the pipeline could do on an unrealistically well-behaved input".
6. **`22.5/solution.md` — "only checks the true objective four times" is wrong on both readings.** The four-stage run calls `hard_score` three times (one `note()` per continuous stage) and then **200 more times** during the stage-4 polish, which is 200 of its 1,000 passes. The replacement states the real split — 800 surrogate passes, a 200-pass polish on the true objective — which preserves the argument and is checkable against the module's own `fwd/bwd passes` column.
7. **`22.5/solution.md` — "gets the exact answer" is contradicted by the module's own output.** The sentence claimed hill-climbing "examines the whole neighbourhood twice and gets the exact answer." It is strictly greedy, so it reaches a local optimum, and the run prints three different endpoints across three seeds (+3.210, +3.293, +3.242) — which is the demonstration that it is *not* finding the exact answer. (Separately, 1,000 uniform draws from a 456-member neighbourhood covers about 88 % of it, not 200 %.) Rewritten to claim a local optimum of the exact objective, with the three seed values cited as the evidence against a global one.
8. **`22.5/solution.md` — "reliably, across seeds" overstates a 3 × 3 comparison.** Four-stage finishes at +3.125, +3.125, +3.270; hill-climbing at +3.210, +3.293, +3.242. The best four-stage run beats the worst hill-climbing run, so it is not reliable seed for seed; the three-seed means (+3.173 vs +3.248) are what carry the result, and that is what the text now says. The headline conclusion — hill-climbing wins at $L = 24$ — is unaffected and is independently reproduced by the Method 3 table.

### Verified and left alone

- **Engh & Huber geometry.** N–CA 1.458, CA–C 1.525, C–N 1.329 Å; N–CA–C 111.2°, CA–C–N 116.2°, C–N–CA 121.7°. I rebuilt an ideal helix from `14.5/solution/python.py` and re-measured: bond lengths and angles return exactly, and the round trip gives φ = −57.0000, ψ = −47.0000, ω = −180.0000. τ = 111.2° is confirmed as the 1991 value against Touw & Vriend 2010, Table 3 (which also records the 2001 revision at 111.0°, not used here).
- **Handedness, and 22.5's 100°/residue wheel.** The CA–CA–CA–CA pseudo-dihedral is **+51.515°** — right-handed, matching the modules' "+51°" and "about +50°". R1's Section B also claims +99.7° of rotation per residue about the helix axis; I initially measured 105.9° with a crude SVD axis on eight residues and thought I had a reversal, but a proper circle-fit axis over thirty residues gives **99.31°/residue**, radius 2.277 Å, rise 1.558 Å, 3.625 residues/turn — a textbook α-helix. R1's figure stands; my first number was the artefact.
- **Kyte–Doolittle.** All 20 values in both modules match ExPASy ProtScale's reproduction of the 1982 scale exactly (I 4.5 … R −4.5).
- **$d_0$ and the 19.5 table.** $1.24\sqrt[3]{L-15}-1.8$ gives 2.2561 / 3.6521 / 5.2655 / 7.2207 / 9.6387 at L = 50/100/200/400/800; the table's 2.26 / 3.65 / 5.27 / 7.22 / 9.64 are all right. The tips' mental-math anchors (50 → 2.3, 100 → 3.7, 200 → 5.3, 400 → 7.2) and the $\sqrt[3]{2}$ extension to 800 → 9.6 are all within the drill's 0.2 Å tolerance at every one of the eight sampled lengths, including the four non-anchor ones (150, 250, 300, 350) — checked by enumeration.
- **GDT_TS / GDT_HA.** Zemla 2003 verbatim: "GDT_TS = (P1+P2+P4+P8)/4". GDT_HA's 0.5/1/2/4 Å set is **not** in Zemla 2003 (zero occurrences) but is verbatim in CASP's own documentation: "GDT_HA = (GDT_P0.5 + GDT_P1 + GDT_P2 + GDT_P4)/4". The modules do not attribute GDT_HA to Zemla, so no edit; worth knowing if that citation is ever reused. The drill's "GDT_HA … always scores lower on the same model" is provably right: $P$ is non-decreasing in cutoff, so GDT_HA ≤ GDT_TS termwise.
- **Contact separation bands.** Short $6 \le |i-j| \le 11$, medium 12–23, long $\ge 24$, verbatim in the CASP9 contact assessment and CASP's RR documentation — integer-equivalent to the half-open form the module uses.
- **pLDDT bands.** The AlphaFold DB FAQ's current wording confirms all four bands and, verbatim, "pLDDT < 50 is a reasonably strong predictor of disorder". One attribution nuance, not worth an edit: the ">90 means backbone *and side chains*" gloss is EMBL-EBI training-course wording rather than FAQ wording, and the live AFDB UI now labels 70–90 "High" rather than "Confident".
- **Swiss-Prot background composition.** The 1-decimal table in both modules is within 0.1 pp of UniProtKB/Swiss-Prot release 2026_03 at every residue. It sums to 100.2 % — a pure rounding artefact of the 1-dp table, which the code divides by 100, so the composition prior is a hair off normalised. The effect on the KL term is order $10^{-3}$ on a score of ~3.1. Not changed: it would perturb every printed number in 21.5 and 22.5 for no gain.
- **Recycling off-by-one, ProteinMPNN 52.4/32.9, TM > 0.5, AF1's 220 blocks / dilations 1-2-4-8 / L-BFGS / `score2_smooth` "as this incorporates a van der Waals term" / 52.8 vs 36.6 z-scores.** All confirmed verbatim against their primaries.
- **The two-networks nuance** R1 declined to fix (its Section C item 4) turns out to be more defensible than R1 realised. Methods, verbatim: "In practice during CASP13 we used distograms from a network that was trained to predict distograms, secondary structure and ASA. Torsion predictions were taken from a second similar network trained to predict distograms, secondary structure, ASA and torsions, as the former had been more thoroughly validated." So `14.5/problem.md`'s "AlphaFold1 had two trained networks" is literally correct for the CASP13 system, and `theory.md`'s "sharing the same trunk" is correct for the architecture. Leaving both was the right call.

### The drill, re-audited independently

I enumerated every parameter combination of all fourteen item types under the engine's real
rules — `randomParam` samples multiples of `step` between `round(min/step)` and
`round(max/step)`, and `tolerance = max(absolute, |correct| × tolerancePercent / 100)`
(`DrillView.svelte:157-160, 192-195`) — evaluating `correct_formula`, `prompt_template`
and `explanation_template` on each. 2,206 combinations in total.

- **No NaNs, no interpolation failures, no nonsensical prompts.** Every monotonicity
  constraint is respected by construction and with no slack to spare: GDT_TS's bands abut
  exactly (p1 ≤ 45 < 50 ≤ p2 ≤ 70 ≤ p4 ≤ 90 ≤ p8), lDDT's likewise, `correct ≤ predicted`
  in the precision item holds because max(correct) = 40 = min(predicted), and `n ≤ N` in
  the designability item holds because max(n) = 20 = min(N). No percentage exceeds 100.
- **`top_l_over_5`, `distogram_bin_index` and `recycling_passes` have `tolerance: 0`** and
  all three produce exact integers across their whole grids ($L$ is always a multiple of
  20; $d$ is always an integer, hence always a bin edge, which is what makes the
  explanation's "bin $n$ spans $[d, d+0.5)$" gloss correct).
- **Every explanation's factual content checks out**, including AlphaFold1's 64 bins over
  2–22 Å giving 0.3125 Å, GDT_HA always scoring lower, and `num_recycle = 3` being four
  passes.
- **The one defect is tolerance-vs-taught-method, not tolerance-vs-truth** — new finding 3
  above. Every other item's tolerance is comfortable for the method tips.md teaches,
  checked by enumeration rather than by eye.

### Code, re-run

All three solutions were executed and every quoted number re-derived.

- **14.5** — run via `uv run --with numpy --with scipy` (the supplied venv has no SciPy and
  no pip). Every line of the `problem.md` "Expected output" block reproduces exactly,
  including the stage-4 restart table, `RMSD cost of that choice: 0.00 A`, and stage 6's
  `Difference: 0.0000`. `solution.md`'s 215/300 pairs, 1.583 nats, three restarts at
  0.19 Å, restart 5 at 2.68 Å / TM 0.573 and the 3.53 Å mirror RMSD all match.
- **21.5** — run on the supplied venv, 13.5 s. `diff` against
  `expected_output/python.txt` is **empty, before and after this pass's edits**; the
  grader's 1e-3 relative tolerance has nothing to absorb. Every number in `solution.md`
  (7/12 and 9/12 passing, 3.52° / 5.36° / 3.02 Å, the 30° hinge at 2.77 Å and 0.537, 7
  residues within 1 Å, 7 beyond 4 Å, 48 % of the mean square, 33 rigid residues) verified
  against the run and, where it is a structural claim, against the code.
- **22.5** — run on the supplied venv, 16.8 s. Every figure in `problem.md` and
  `solution.md` matches, including the three-seed traces, the length sweep, the 264° face,
  `IIIILVV` / `KKRRRRRRR`, and 2.653 against 0.54.
- All three starters compile; `node tools/course-packs/manager.mjs validate` passes after
  every edit. No code file was modified in this pass, so no expected output needed
  regenerating.

### Overclaiming: what survived, and what did not

The simulated-data disclaimers are, on re-reading, unusually honest — `21.5/problem.md`'s
"those structures are not predictions", `21.5/solution.md`'s "none of them is evidence that
any sequence folds", and `22.5/problem.md`'s "Nothing here predicts a structure" are all
placed where a reader will hit them before the result. Three things did slip through and
are fixed: the inverted bound in `14.5/problem.md` (finding 5), and the two hill-climbing
overclaims in `22.5/solution.md` (findings 7 and 8), both of which asserted more than the
module's own three-seed output supports.

One modelling caveat I am flagging rather than editing: `22.5` counts a gradient step as
**two** passes (forward + backward) while `theory.md` states that a backward pass costs
"roughly twice its forward pass", i.e. three forward-equivalents. The budget accounting is
therefore generous to the gradient method by about 1.5×. This cuts *against* the module's
extrapolation ("real binder design … is well past the crossover"), since a truer cost model
would push the crossover to longer $L$ — the conclusion the module actually draws from the
toy (hill-climbing wins at 24) is the conservative one, so nothing is overstated in the
direction that matters. The `fwd/bwd passes` column makes the convention visible.

---

## Section C — could not verify, and why

1. **Pace & Scholtz 1998, Table 3 — Pro = 3.16.** Left in place on R1's testimony (it
   records reading the PDF and reverting an earlier bad correction) plus consistent
   secondary attribution, but I could not confirm it from the primary. Every route is
   closed to an automated client: the PMC copy (PMC1299714) is scanned-PDF-only behind a
   proof-of-work challenge, `cell.com` and `sciencedirect.com` return Cloudflare 403,
   NCBI E-utilities responds "The publisher of this article does not allow downloading of
   the full text in XML form", AAindex has no entry for this scale, and browser navigation
   to both publisher hosts was denied in this environment. The abstract's nineteen values
   are confirmed verbatim and match the code exactly. **A human with the scanned PDF should
   confirm Pro = 3.16 in Table 3 once, and record it, because this is now the second review
   in a row that could not.**
2. **Kabsch 1976, full text.** I could establish that "proper rotation" is the subject of
   the 1978 note and appears only in its abstract, which supports the modules as written,
   but not that the 1976 paper omits the determinant condition. IUCr, Wiley and doi.org
   all 403 automated clients and Unpaywall reports no open location. The modules make only
   the positive claim, so nothing rests on the stronger one.
3. **Whether R1's "16.8–62.7 %" ever entered the modules.** R1's report says it inserted
   that figure; no version of the four directories that I can see contains it. I have not
   reconstructed the intermediate state — the four modules are untracked in git, so there
   is no history to diff against. The number is now present, correctly attributed to the
   trajectory confidence gate.
4. **The ESMFold VRAM figure at 50 residues.** 7–10 GB is consistent with module 18 and is
   attributed to it, but neither number has been measured on hardware in this repository,
   and my own back-of-envelope (ESM-2 3B FP16 ≈ 6 GB plus a ~2.8 GB FP32 folding trunk)
   puts the weights alone near 9 GB. Module 18 is out of scope; worth one measurement next
   time someone has a GPU in front of them.
5. **BindCraft's 46.3 % averaging method.** The paper states the figure ("an average
   success rate of 46.3%") without saying whether it is the mean of per-target rates or an
   aggregate over all designs. The per-target counts are too unequal (53 / 16 / 9 / 9) for
   an aggregate to be plausible, and the module says "on average across targets", which is
   the reading the paper's own sentence structure supports. Not resolvable further from the
   published text.

---

### Method notes

- Three verification agents ran against primary sources in parallel — AlphaFold1 (the
  Nature PDF, the UCL author-accepted manuscript, both SIs, the companion *Proteins*
  paper); BindCraft and ColabDesign (the Nature text via Europe PMC plus raw files from
  both repositories at `main`); and the metric/scale citations (ProteinMPNN, lDDT, GDT,
  TM-score, Xu & Zhang, ExPASy, UniProt release statistics, a browser render of the
  AlphaFold DB FAQ). Where an agent's finding mattered I went back to the quoted source
  text rather than to the agent's summary.
- The drill audit, the helix-geometry re-measurement, the TM-contribution tolerance
  enumeration and all three script runs were done directly, in this session, against the
  modules' own code.
- **One suspicion raised and refuted.** I put a targeted follow-up to the BindCraft agent
  arguing that R1's negative-helicity claim was backwards, with a specific mechanism
  (ColabDesign pre-negating the helix term). It came back with the loss body, the
  minimisation line, the README, two paper sentences and the two presets. R1 was right.
  Recording it because the whole point of this pass was to catch a confident correction
  that had become fact, and the discipline has to cut both ways.
- Nothing outside the four in-scope directories was modified. Module 18, module 19,
  module 21 and module 24 were read where a cross-reference needed checking; none was
  touched.
