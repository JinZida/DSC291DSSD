REFEREE REPORT: mathematical foundation for "within-village relations transfer" (29 Nov 2026)

## 0. Bottom line
- The algebra is mostly correct. I checked these numerically and they hold exactly: the R² split, the nested-level orthogonality, the matrix-weighted average, the Mundlak form, Prop. 6 items 1–6, the Ridge form, the ceiling × alignment factorisation, Prop. 21 (checked by full enumeration), the Prop. 22 optimum and the anchor path.
- The transfer claims are weaker than the note says:
  - Theorem 1 holds in both settings. Alone, it cannot predict the interaction.
  - Corollary 17.1 is false under its own assumptions.
  - A2 is false in the data.
  - The Spearman orderings rest on a link that is proven only for Gaussian data.
- Empirically, the gain comes from removing the place levels above the village. The village level itself adds little. The hypothesis must be reworded.

## 1. Errors, gaps and overclaims

### MAJOR

**M1. Corollary 17.1 (I_d > 0 under A2 + A3) is false.**
- Counterexample inside A3 (free context, may vary by country):
  - The held-out data set has a large own village moment h_V,own that is Σ*-orthogonal to β*.
  - The training countries have h_V = h_D = h_C = 0.
  - Then tonnes is aligned in LOCO and misaligned in-country, so I_d < 0.
- Theorem 1 also makes c population-optimal in-country. So the theorem gives no sign for the interaction.
- Correct version: in the population (within Pearson),
  I_d > 0 iff [cos_Σ*(b_t^in, β*) − cos_Σ*(b_t^LOCO, β*)] > [cos(b_c^in) − cos(b_c^LOCO)].
  Under A2 the right side is 0. This is an empirical premise; call it A5. EMP1 supports A5 descriptively: tonnes alignment is 0.60–0.97 in the own country and 0.38–0.80 in a new country.
- Finite-sample confound:
  - LOCO trains on about 20k fields. In-country trains on hundreds (Malawi 2023 about 150).
  - Prop. 11 says the variance cost of c falls with N. So a positive DiD can appear with no country-level context at all.
  - Needed controls: a size-matched LOCO arm (subsample the pool to the in-country size), and a domestic cross-data-set arm (Malawi 2020+2022 → 2023; Lacuna ↔ Zimbabwe 2024).

**M2. A2 (exact within invariance) is false and stronger than the claim needs.**
- Evidence against it:
  - EMP1: I² is 0.55–0.93.
  - ndvi_max within slope in SD units: Kenya 0.037, Tanzania 0.032 and Rwanda 0.046, against 0.16–0.37 elsewhere.
  - The note's own check: Kenya split-half 0.88 vs cross-data-set 0.60.
- Replace A2 by relative invariance (R-INV):
  cos_Σ*(β_W^pool, β*) > cos_Σ*(b_t^pool, β*).
  With Prop. 13 this gives c > t in within Pearson exactly. It is nearly an identity, and its content is empirical: §6.4 finds it in 11 of 11 data sets (A1, OLS).
- If any form of A2 stays, it must be stated:
  - per scored data set (β* is per data set, but the held-out unit is a country);
  - for the observed, noisy inputs;
  - on the scored subset (cells ≥ 3);
  - in the φ coordinates of the training pool. Clipping at the training 1–99 % points is nonlinear on the held-out country.
- "Ridge with α/N → 0" does not match practice: α is picked by CV, and p is 180–192. The t and c heads are also penalised in different metrics.

**M3. Orderings for the scored metric are not proven.**
- Theorem 1(4), C6 and §6.3 order Spearman ranks through Prop. 14. The note itself proves the monotone link only for one bivariate normal.
- The pooled scored values are a scale mixture. For it, only Kendall's arcsin is exact (elliptical laws; the Lindskog et al. reference is MEM, not checked by LIT).
- Correct: the orderings are proven for within Pearson, for Kendall under a common elliptical shape, and only approximately for Spearman.
- EMP1: the arcsin link is off by up to ±0.035. That is larger than many head differences (0.01–0.03).

**M4. The Prop. 11(b) criterion is invalid where it is used.**
- Tonnes cosines are 0.41–0.79 (§6.4), so r² = 1/cos² − 1 = 0.6 to 4.9. The second-order expansion needs small r.
- Fix: use the exact Lemma 2 for the t-head and expand only for the near-aligned c-head (cos 0.89 gives r² 0.26). Compare E[cos], not E[r²], because the map is nonlinear.

**M5. Prop. 7 / C7 overclaim.**
- "0 of 9 z wins in-country is a theorem" is wrong. The theorem is that the per-fold rankings are identical and pooled differences come only from the per-fold σ_d. "0 clear wins" is an outcome.
- The z rows of §6.5 (clear: A1 5, M 2, GL 5) are NOT interaction evidence. The own-country gain is 0 by construction (EMP1 says the same). Delete them as interaction evidence.

**M6. The reason for small home gains is refuted.**
- Outline (d) and Prop. 16 say home gains are small because δ_V (or h_V) is small. EMP1: the Hausman test rejects in 8 of 9 data sets.
- Hausman tests δ_V = 0. Ranking cost depends only on P⊥ S⁻¹h_V (Lemma 2).
- EMP1 between slopes mostly have the same sign as the within slopes and are larger, which is close to parallel. At home, tonnes alignment is already 0.60–0.97.
- Restate: home gains are small because the home contextual bias is mostly parallel or down-weighted, and c pays a variance cost.

**M7. "Village" is not the special level.**
- Prop. 8 is correct for any nested level, but its predicted "cell ≥ region" fails for A1: cell − region = +0.003 (p 0.42); EMP1 E4 has 0.229 vs 0.226.
- For GL the village adds only in the pooled mean (+0.019, p 0.005, 0 clear single data sets).
- For M, the region → cell gain is a season effect: region_season 0.177 vs cell 0.173.
- The 2 km box is not nested with cells (most villages span several boxes), so Prop. 8 does not apply to it.
- Add this corollary to Prop. 12a: test-time centring is harmless only for groups made of whole scoring cells. Box centring adds −b'(x̄_box − x̄_cell), which varies inside a cell. This explains EMP2's box < box_slope result.

**M8. The displayed formula in Prop. 19 is wrong.**
- My numeric check: displayed 2.554, true 2.582.
- Correct: max Corr² = rel^y_W · (v'K̄v / v'v) · R*²_W, with v = Σ*^{1/2}β*. (The proof line is right; the display is not.)
- Σ* means the observed test covariance in §1 but the true-x covariance in §7. Rename one of them.

**M9. C8(i) is true only in a special case.**
- "Test-side noise lowers the ceiling of every head equally" holds only if Σ_u ∝ Σ*.
- In general, Corr(ỹ, b'x̃_obs) = b'Σ*β* / sqrt(b'(Σ*+Σ_u,W)b · Var ỹ). This penalises heads that load on noisy features, so test-side noise can change differences between heads.

**M10. §7 evidence overclaims.**
- Prediction (3), "between skill survives, inside skill dies", is not a signature of mislocation. Weak true within signal predicts the same pattern.
- Prediction (4), "the yield side is not binding":
  - It is shown only for Zimbabwe 2024 and Malawi 2023, which are signal data sets. Kenya has no two-cut data.
  - Two cuts in one field share placement and enumerator, so 0.87–0.93 is an upper bound on reliability against whole-field yield. Lobell et al. 2020 found r = 0.51 between crop cut and full plot.
- "Location accuracy relative to field size is the right variable" is an untested hypothesis; plot size is not in the open copy.
- "Mislocation is the most plausible main factor": EMP1's neighbour split does not explain Kenya (0.098 vs 0.088, p 0.74). The homestead flag and site_distance are still untested.

### MINOR / NIT
- **m1. Prop. 3 "τ̂ < s, gap ≈ (1−τ̂)/m" is not a test.** For balanced cells and large G it is an identity: s − τ̂ = 1/(F+m−1) = (1−τ̂)/m. Report it as a description.
- **m2. Corollary 2.1 is misapplied.** Kenya A1 has r_W > 0, so the reason is Prop. 2 (κ_W > 2r_W). κ ≈ 0.25 treats a Spearman over cells with n ≥ 3 as a Pearson over all cells; it is approximate.
- **m3. Wrong cross-references in §0.** C8 cites Prop. 21; it should be Prop. 20. C9 cites Prop. 22 for MSE(shifted); it should be Prop. 21.
- **m4. Lemma 2.** Add the case 1+t = 0 (cos = 0). Replace "ranks in reverse" with "negative within correlation"; an exact reversal needs r = 0.
- **m5. Remark A2′.** "Parallel only if" should be "parallel if": the condition is sufficient, not necessary.
- **m6. Prop. 6.5.** Centring y as well does not change the α picked on inner folds. The between error does not depend on α when x̃ sums to 0 in each cell and cells stay whole inside inner folds. The differences come only from the rows used and from clip and fill.
- **m7. "c-head = within/FE estimator" is approximate.** Clip, median fill and gap-removed rows inside cell means break exactness.
- **m8. Prop. 15(c).** The sentence about trees is heuristic: trees have zero gradient almost everywhere. Label it as a conjecture.
- **m9. Corollary 21.1.** The ratio is 1 − R²_W of the predictions as they stand (no rescaling), with cell weights (n_v−k)/(n_v−1), on eligible cells only. Do not call it "calibrated".
- **m10. Prop. 22 citation.** This is the unit-level nested-error model, so cite Battese, Harter & Fuller 1988 first. Fay–Herriot is the area-level analogue. With estimated variances the result is an EBLUP, and "≤ min" holds only asymptotically.
- **m11. Level-share heuristic.** "A tonnes fit pairs large input variation with little yield variation" does not fix the size or direction of h_C. EMP1's data-set-level ndvi_max slope is 2.18, against a within slope of 0.13.
- **m12. "γ = 0 is optimal for our metric".**
  - This needs A2 and no estimation noise. The data show estimators with γ > 0 that match or beat it: the y-only centring cosine in Kenya is 0.96 vs 0.89 for c, and box_slope beats cell for A1 (+0.007).
  - Do not invoke the anchor robustness theorem. Per LIT, γ = 0 is minimax only for no shift (C = {0}), and robustness to stronger shifts needs γ > 1, which moves toward the between/IV slope. Additive cell-level shifts leave the within risk unchanged for every b.
- **m13. References not verified by LIT.**
  - Not verified: Kruskal 1958 as the source of the arcsin formula, Lindskog et al. 2003, Rosenfeld et al. 2021 and Chamberlain & Leamer 1976.
  - For the three-level form, cite Antweiler 2001 or Baltagi, Song & Jung 2001, not Maddala.
  - IRM is a preprint.
- **m14. Numbers from scratch scripts.**
  - The numbers in §§3, 6.4, 6.5 and 8 come from scratch scripts s3–s6, not from results/. §6.4 uses test labels.
  - §6.5 (400 draws) is superseded by EMP1 (2,000 draws). EMP1's clear c counts are A1 3, M 2 plus 1 loss, GL 1, against the note's 2, 3 and 2.
- **m15. EMP1 E2 intervals.** The W-cosine point (0.459) lies above its own bootstrap interval, so p 0.021 is unreliable. Use a permutation or bias-corrected test before citing it.

## 2. The focus items you asked for

**F1. Matrix-weighted average: exact conditions.** It holds exactly when all of these are true (checked numerically, and by EMP1 with a gap of 1e-13):
1. OLS with an intercept, or x and y centred at the grand mean of the rows of the fit.
2. The levels are nested. A crossing partition such as the box gives nonzero cross terms; my check found 80.2 where 0 is needed.
3. Level means are field-weighted and computed on exactly the rows of the fit: no test rows and no gap-removed rows.
4. S ≻ 0. A level matrix S_L may be singular; then b_L is not unique, but S_L b_L = g_L is. Write the result with g_L (this is C3).
5. No nonlinear map (clip, fill) sits between the decomposition and the fit.
6. The weighting is plain least squares. For Ridge, use (S+αI)⁻¹ with an unpenalised intercept. For RE/GLS, use S_W + ψS_B. For weighted LS, use weighted means.

The weights W_L have eigenvalues in [0,1] and sum to I. The average need not lie between the level slopes element by element.

**F2. Spearman link and alignment.**
- Prop. 13 is exact for population Pearson only with the TEST set's Σ* and β*. The outline's formula with the training Σ_W and β_W needs A2.
- (6/π)arcsin(ρ/2) is exact only for a bivariate-normal population. The maximum gap |ρ_S − ρ| is 0.0181 (checked). The finite-n expectation is 6/(π(n+1))[arcsin ρ + (n−2)arcsin(ρ/2)].
- Prop. 12c (fold scales) applies only to the village setting. LOCO is one fit, so there its ranks are scale-invariant.

**F3. Transfer theorem.** See M1–M3. The valid version is R-INV + Prop. 13 (exact, Pearson). The interaction needs A5 and a size control.

**F4. Scale effect of the z-score.**
- b_z = S⁻¹ Σ_d σ_d⁻¹(g_V,d + g_W,d). The 1/σ_d weights enter only the numerator, so z is not a weighted regression.
- Even with exact invariance in t/ha, the scaling bends the direction unless the S_VW,d are proportional across data sets. It restores parallelism only if slopes scale with σ_d (A2′).
- EMP2: the scaling effect is tiny (A1 +0.002, GL −0.004, M +0.006), and centring x by data set has no clear effect. So, empirically, z ≈ centring y by data set. C6's Gram-side mechanism is correct algebra but negligible in practice.
- EMP1's slopes in SD units still differ about 5×, so a cz head will not repair Kenya, Tanzania or Rwanda.

**F5. Griliches–Hausman.**
- The direction is correct: λ_W < λ_tot < λ_B for field-level errors, when σ_a² > 0 and m > 1.
- Condition: the errors are not clustered by cell. A shared datum shift is removed by centring, which is the opposite effect.
- Scalar attenuation does not harm ranking.
- Measurement error and contextual effects both predict b_B > b_W with the same sign (EMP1). Hausman cannot separate them.
- Candidate explanation, not proven: different measurement quality across data sets breaks A2 for the observed inputs. Malawi 2023 has low-noise polygons and the only non-rejected Hausman test (p 0.385), so its slope may be unattenuated. That may be why z ≥ c there.

**F6. BLUP.** Correct (enumeration matches to machine precision). λ* = σ_D²/(σ_D² + S_d²/k) uses the variances of the MODEL errors (C9 is right). At finite n, zero-shot has S_d²(n−1)/n.

**F7. Anchor regression.** The path matches LIT's checked version:
- γ = 0 gives the within slope.
- γ = 1 gives OLS.
- γ → ∞ gives the between slope (2SLS), which needs G−1 ≥ p.
- γ = ψ gives RE (balanced cells).

Per LIT, a large γ is what gives robustness to strong anchor shifts, and γ = 0 is robust only to no shift. Use only the algebraic path.

## 3. Theory against EMP1 and EMP2

### HOLDS EXACTLY
- The R² split.
- z ≡ t in-country: correlation 1.0 and |gain_own| ≤ 0.004.
- The matrix-weighted average: gap 1e-13.
- Pearson = ceiling × alignment: gap 5e-16.
- The reproduction of 06: |Δp| = 0.

### HOLDS ON AVERAGE, WEAK PER DATA SET
- **t < z < c in LOCO.** It holds on pooled means and medians. Per data set, z < c fails in Kenya, Malawi 2023 and Rwanda (A1). Clear c-vs-t wins are A1 3, M 1, GL 5, with 0 clear losses.
- **The nested chain** tonnes → country → data set → region → cell rises in the pooled means for all three inputs. All four steps rise in only 3, 4 and 0 of 9 data sets (A1, GL, M). Region → cell has 0 clear wins.
- **The interaction.** The pooled c DiD is clear: A1 +0.056 [0.032, 0.080], M +0.065, GL +0.057. The own-country c gains are about 0, so the DiD is essentially the new-country gain. Per data set, 3, 2 and 1 are clear, with 1 clear loss (Kenya M, −0.054).
- **M breaks A2 (calendar months).** Consistent: Mc is below A1c and GLc in LOCO, Kenya Mc has a negative DiD, and M's region → cell gain is a season effect.
- **Data set ≈ country.** Only approximate: A1 +0.012 (p 0.006).
- **z ≈ data-set centring.** Holds.
- **Kenya vs Malawi 2023.** The gap is in the test-side ceiling, not in alignment: A1 ceiling 0.106 vs 0.529; Kenya A1c alignment 0.878 (new country) and 0.997 (own country).
- **The k-shot law.** The (1+1/k) baseline and the flat shifted/baseline ratio hold approximately; cell composition drifts at large k.

### FAILS → what must change
- **Exact A2** → use R-INV (M2).
- **"Small δ_V"** → use Lemma 2 (parallel bias) plus variance (M6).
- **"cell ≥ region" for A1** → the claim must be about place levels, not the village (M7).
- **c ≥ z per data set** (Kenya, Malawi 2023, Rwanda) → A2 fails there, or noise; see F5.
- **The box order** → it is not nested; add the corollary to Prop. 12a (M7).
- **Season centring at data-set level** hurts A1 (−0.008, 4 clear losses) → the between-season relation is aligned with the within relation (Prop. 17 logic: 0 is worse than the actual slope). Keep the season level in.
- **Intercropping as the Kenya cause** → not supported: strict vs other is 0.106 vs 0.079 (p 0.18), and the sign is opposite in Tanzania and Rwanda.
- **Neighbours/duplicates as the Kenya cause** → p 0.74. The −0.695 across data sets is n = 9 and descriptive only.
- **"The largest step is where the slope changes most"** → EMP2 tested the wrong quantity. Lemma 2 predicts that the gain follows the change in the Σ*-angle to β*, not the size of the slope change. Retest with the change in alignment.

### UNTESTED
- Size-matched LOCO, and a domestic cross-data-set arm.
- Monotonicity of the γ path.
- The cz head.
- The BLUP gain over shifted.
- DRO.
- κ_W > 2r_W on the stored predictions.
- The Kenya homestead flag and site_distance.
- Plot size.
- Polygon vs point beyond the 2 polygon data sets.
- Kenya two-cut reliability.
- Confirmation on fold 0.

## 4. What to write

### SAFE (5)
1. **The R² split.** For any predictor, R² = part_B + part_W exactly, and R² = s·R²_B + (1−s)·R²_W when SSB and SSW are > 0. Here s = SSB/SST is the sample η², not the ICC, and it is biased upward in small cells (Malawi 2023: s 0.381, ANOVA τ̂ 0.221). A predictor that is constant inside cells has R² ≤ s.
2. **Rank inside villages and the factorisation.** Rank inside villages ignores every cell-level additive term. For one linear fit, within Pearson = (linear within ceiling of the test set) × cos_Σ*(head slope, test within slope). This is exact. The Spearman link is only approximate (±0.035 in our data).
3. **Level algebra.** For nested levels, the OLS tonnes slope is exactly S⁻¹Σ_L S_L b_L (Ridge: (S+αI)⁻¹Σ_L S_L b_L), so it is pulled by the between-level moments. Centring x in cells gives the within slope; centring only y does not (Gormley & Matsa 2014). Inside one data set, z is an affine transform of tonnes, so in-country z-vs-tonnes comparisons carry no information.
4. **The main transfer result.** In leave-one-country-out transfer, targets with place levels removed rank fields inside villages better than tonnes for all three inputs. Cell centring: pooled A1 +0.056, M +0.070, GL +0.068; above 0 in 9/9 data sets for A1 and GL; no clear loss. The gain is clearly larger than in-country (pooled DiD +0.056 / +0.065 / +0.057, with in-country gains about 0), but it is clear in only a few single data sets. Most of the gain comes from removing the country, data-set and region levels. For A1, region centring gives almost all of the cell gain.
5. **Kenya vs Malawi 2023.** The difference is not in the heads: Kenya's heads are well aligned (A1c 0.88). The difference is the weak linear within signal in the observed Kenya data (A1 ceiling 0.106 vs 0.529). Its cause is not identified.

### SAFE WITH AN "EXPLORATORY" LABEL
- Within slopes agree more across data sets than between slopes in the within metric (cosine 0.459 vs 0.156). Fix the interval first (m15).
- Between ≠ within in 8 of 9 data sets. This fits contextual effects or measurement error; the two cannot be separated.
- The exact k-shot MSE identity and the BLUP λ*.
- Novelty: "to our knowledge, the first test of whether place-centred (within-village/within-region) yield relations from satellite data transfer across countries better than level relations". Confidence is medium (LIT).

### MUST NOT BE WRITTEN
- Within-village relations are invariant / identical across countries.
- "The transfer theorem proves that village centring transfers better", or that the interaction follows from the theory.
- "tonnes < z < c is a theorem", or "z removes the country level".
- In-country z results, or z-DiD values, presented as findings or as interaction evidence.
- "The village level is what matters", or "finer centring always helps / is monotone".
- "Home gains are small because contextual effects are small at home."
- That Kenya's low skill is caused by GPS mislocation, homestead points, intercropping, duplicates, point geometry, or location error relative to field size.
- "Yield measurement is not the limit" as a general statement.
- "Spearman = (6/π)arcsin(ρ/2)" for our metric, or rank orderings as proven.
- Anchor regression's robustness as a reason for γ = 0, or "centring = anchor-robust".
- "c-heads are exact fixed-effects estimators."
- "First to train satellite models on demeaned targets" (Sherman 2026 contradicts it).
- Guo & Yang 2026 cited as AgriEngineering.
- The §6.4 cosines (they use test labels) and the §6.5 400-draw counts as results.
- Prop. 20's "signature" (Kenya between 0.51 vs inside 0.003) as evidence of mislocation.
- "cz restores A2", "IRM solution attained", or "BLUP beats both" as results.

## 5. Things the lead should check (no action taken by me)
- EMP1 reports a process (PIDs 29248 and 35640) that opens data/team_share_full_v1/team_data_full_v1.duckdb, the full data file. Check whether it touches fold 0.
- EMP2's script exists only in the scratchpad. Two other sessions own experiments/12 and experiments/13. Numbers for the paper must come from a committed repo script.

## 6. My checks
Script: C:\Users\flori\AppData\Local\Temp\claude\44c598d555ba2a3f\3e76c3ad-3b34-4de9-9e74-8305e2bb576c\scratchpad\referee_checks.py

| Check | Result |
|---|---|
| Prop. 19 display vs true form | 2.554 vs 2.582: display is wrong |
| Prop. 21, full enumeration | exact match |
| Prop. 22 argmin and MSE* | exact match |
| Max \|ρ − (6/π)arcsin(ρ/2)\| | 0.0181 |
| r² at cos 0.41, 0.65, 0.89 | 4.95, 1.37, 0.26 |
| γ = 1 equals OLS; matrix-weighted average | true |
| Centring only y gives S⁻¹S_W b_W; centring only x gives b_W | true |
| Box (crossing) cross term | nonzero (80.2) |

I did not change any repo files.