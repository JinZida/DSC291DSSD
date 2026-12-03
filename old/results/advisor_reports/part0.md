LITERATURE CHECK FOR THE MATHEMATICAL FOUNDATION (29 Nov 2026)

Verification levels used below:
- FULL: I read the full text, or the relevant section of it.
- ABS: I read the abstract or record page only.
- SNIP: I saw search-result snippets only.
- MEM: from memory, not checked.

I used WebSearch and WebFetch only, with no Scholar or Scopus citation chase. Nature, MDPI, PMC (for Yeh), preprints.org and some PDFs blocked WebFetch. For three of those PDFs I pulled the text from files that WebFetch had already saved, using a small zlib script in my scratchpad: Yeh 2020, Lobell 2020 and the Freedman note. The Freedman note had nothing useful.

## A. REFERENCES TABLE

| # | Reference (as verified) | What it actually shows (relevant part) | How verified |
|---|---|---|---|
| 1 | Mundlak, Y. (1978). On the pooling of time series and cross section data. Econometrica 46(1):69-85. doi:10.2307/1913646 | He objects to the FE/RE split. He sets alpha_i = xbar_i'pi + w_i. Then GLS with xbar_i added gives the within estimator for beta, and the between estimator estimates beta + pi (the contextual effect). | Bibliography: ABS (Econometric Society, econbiz). Content: MEM, consistent with the Bell & Jones abstract. |
| 2 | Hausman, J.A. (1978). Specification tests in econometrics. Econometrica 46(6):1251-1271. doi:10.2307/1913827 | Under H0, an efficient estimator has zero asymptotic covariance with its difference from a consistent but inefficient one. The paper includes tests for a time-series/cross-section (FE vs RE) model. It is about consistency of parameters, not about prediction risk. | ABS/SNIP |
| 3 | Maddala, G.S. (1971). The use of variance components models in pooling cross section and time series data. Econometrica 39(2):341-358. doi:10.2307/1913349 | Uses W_xx and B_xx (within and between cross-products). OLS "just adds up" within and between variation, and LSDV ignores the between part. GLS = (W_xx + theta B_xx)^-1 (W_xx b_W + theta B_xx b_B), and theta = 1 gives OLS. In the multi-regressor case GLS need not lie between b_W and b_B. | Bibliography ABS. Notation and "adds up" phrase from SNIP of the paper. GLS formula from SNIP of lecture notes. Full text not read. |
| 4 | Griliches, Z. & Hausman, J.A. (1986). Errors in variables in panel data. J. Econometrics 31(1):93-118. doi:10.1016/0304-4076(86)90058-8 | Abstract: within results are often "too low". Measurement errors' relative importance "gets magnified in the within dimension". EIV models can be identified without outside instruments. NBER lists 1985 and the subtitle "A Note with an Example"; use 1986. | ABS (NBER t0037 read). The differences-of-different-lengths identification is MEM. |
| 5 | Bell, A. & Jones, K. (2015). Explaining fixed effects: random effects modeling of time-series cross-sectional and panel data. Political Science Research and Methods 3(1):133-153 (online 2014). doi:10.1017/psrm.2014.7 | Within-between RE ("REWB" = the Mundlak form with group-mean-centred x plus the group mean) does everything FE does, gives within and between (contextual) effects separately, and allows random slopes. | ABS/SNIP (open access, not read in full) |
| 6 | Robinson, W.S. (1950). Ecological correlations and the behavior of individuals. American Sociological Review 15(3):351-357 | States the exact relation between the individual, within-area and ecological correlations; they need not agree. 1930 census example: ecological 0.77 vs individual 0.20. The term "ecological fallacy" came later (Selvin 1958). A 2011 re-analysis found wrong state data in one example. | Bibliography ABS/SNIP. The PDF is a scan, so I could not read it. The formula is algebra/MEM (see C1). |
| 7 | Rothenhaeusler, D., Meinshausen, N., Buehlmann, P. & Peters, J. (2021). Anchor regression: heterogeneous data meet causality. JRSS-B 83(2):215-246. doi:10.1111/rssb.12398 (arXiv 1801.06229 says "meets") | Objective: b^gamma = argmin E[((I-P_A)(Y-X'b))^2] + gamma E[(P_A(Y-X'b))^2]. gamma=1 is OLS. gamma=0 is partialling out (regress A out of X and Y, use residuals). gamma->inf is IV/2SLS. 0<=gamma<=1 interpolates PA to OLS; gamma>=1 interpolates OLS to IV. Thm 1, for any b: the objective = sup over v in C^gamma of E_v[(Y-X'b)^2], with C^gamma = {v: vv' <= gamma M E[AA'] M'} (PSD order). Shifts are additive (v in span M), with B and the eps law fixed. Smaller gamma gives smaller shift sets: gamma<1 covers only shifts weaker than training, gamma>1 covers stronger ones. PA solves the minimax only for C={0} and "may overfit" to P_train; any gamma>0 gives shift guarantees. Discrete anchors: use dummy coding. Unbalanced groups: Sec 4.3 uses an equal-weight objective. | FULL (ar5iv, first half; Thm 1, Sec 2-3 read) |
| 8 | Arjovsky, M., Bottou, L., Gulrajani, I. & Lopez-Paz, D. (2019). Invariant Risk Minimization. arXiv:1907.02893 (v3 2020; preprint, no peer-reviewed venue) | Learns a representation such that one classifier is optimal in all training environments. Cows/camels shortcut example. | ABS |
| 9 | Fay, R.E. & Herriot, R.A. (1979). Estimates of income for small places: an application of James-Stein procedures to census data. JASA 74(366):269-277 | Area-level model: direct estimate = theta_v + e_v with known sampling variance psi_v. Shrinkage gamma_v = s_v^2/(s_v^2 + psi_v). Places under 1,000 people; used for revenue sharing and later SAIPE. | ABS/SNIP. Shrinkage formula MEM. |
| 10 | Battese, G.E., Harter, R.M. & Fuller, W.A. (1988). An error-components model for prediction of county crop areas using survey and satellite data. JASA 83(401):28-36 | Unit-level nested-error model: survey segments in counties, corn and soybean hectares on satellite pixel counts. The predictor has a much smaller SE than the survey-regression predictor. Shrinkage gamma_v = s_v^2/(s_v^2 + s_e^2/n_v). USDA NASS used it from 1982. | ABS/SNIP. Formula MEM. |
| 11 | Lobell, D.B., Azzari, G., Burke, M., Gourlay, S., Jin, Z., Kilic, T. & Murray, S. (2020). Eyes in the sky, boots on the ground: assessing satellite- and ground-based approaches to crop yield measurement and analysis. AJAE 102(1):202-219. doi:10.1093/ajae/aaz051 | Eastern Uganda (Iganda/Mayuge), 45 EAs, MAPS II, 2016, Sentinel-2A plus one SkySat image. Crop cut (8x8 m) vs full plot: r = 0.51 overall (CC catches about 1/4 of FP variance), r = 0.70 on pure stands. The cut is about 6 % of the median plot (0.11 ha). Self-reports more than double. Satellite yields sometimes beat crop cuts at tracking FP and give similar production-function coefficients. No within/between-village split. | FULL (extracted text). Author list from my query, not contradicted. |
| 12 | Burke, M. & Lobell, D.B. (2017). Satellite-based assessment of yield variation and its determinants in smallholder African systems. PNAS 114(9):2189-2194. doi:10.1073/pnas.1616919114 | Western Kenya only: One Acre Fund clients, Bungoma and Kakamega, 2014-2015, 1 m Terra Bella/SkySat. R2 up to 0.4 against GPS-area-corrected self-reports (15-40 % on plots of at least 0.5 acre). Detects fertilizer and hybrid responses. No villages, village FE or within/between analysis. | FULL (PMC fetch summary) |
| 13 | Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M. & Wichmann, F.A. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence 2(11):665-673. doi:10.1038/s42256-020-00257-z | Perspective paper. Shortcuts are decision rules that work on standard tests but fail to transfer. | ABS (record). Content MEM. |
| 14 | Sagawa, S., Koh, P.W., Hashimoto, T.B. & Liang, P. (2020). Distributionally robust neural networks for group shifts: on the importance of regularization for worst-case generalization. ICLR 2020 (arXiv:1911.08731) | Group DRO minimizes worst-group loss. It needs strong L2 or early stopping in over-parameterized nets; worst-group accuracy gains of 10-40 points. | ABS |
| 15 | Guo & Yang 2026, AgriEngineering 8(11):496 | NOT VERIFIED. No AgriEngineering record and no "496" found. Closest match: preprints.org 202611.0180 (Nov 2026). It has 6,016 field-years in Kenya 2017-2020, Sentinel-2 + climate + soil + terrain + location + survey management + 64-d satellite embeddings (probably AlphaEarth), 11 algorithms, XGBoost/SHAP. Embeddings match conventional RS with about 77 % fewer dimensions. Authors were not visible; the page gives 403. Within-village evaluation unknown. Do not cite as AgriEngineering until checked. Kenya 2017-2020 may overlap with OAF data. | SNIP only |

### Extra references found useful

| # | Reference | Relevance | Verified |
|---|---|---|---|
| 16 | Gormley, T.A. & Matsa, D.A. (2014). Common errors: how to (and not to) control for unobserved heterogeneity. Review of Financial Studies 27(2):617-661 | Demeaning only y by group (or adding the group mean of y) gives inconsistent estimates; use true FE, i.e. demean x as well. | ABS |
| 17 | Antweiler, W. (2001). Nested random effects estimation in unbalanced panel data. J. Econometrics 101(2):295-313. Companion: Baltagi, Song & Jung (2001), same issue, pp. 357-381 | Nested (three-level) error components, e.g. station-city-country. Correct cite for the three-level extension of Maddala. | ABS |
| 18 | Heinze-Deml, C. & Meinshausen, N. (2021). Conditional variance penalties and domain shift robustness. Machine Learning. doi:10.1007/s10994-020-05924-1 | Uses a group ID and penalizes within-ID conditional variance (CoRe). The closest ML relative of "use the group structure for robustness". | ABS |
| 19 | Spearman under bivariate normality | Large n: rho_S = (6/pi) arcsin(rho/2). Exact for finite n: E r_s = 6/(pi(n+1)) [arcsin rho + (n-2) arcsin(rho/2)]. Kruskal (1958) JASA 53(284):814- is confirmed; whether it derives the formula is not. | SNIP (SAS blog, Encyclopedia of Mathematics, arXiv 2008.01200) |
| 20 | Chamberlain, G. & Leamer, E.E. (1976). Matrix weighted averages and posterior bounds. JRSS-B 38:73-84 | A matrix-weighted average need not lie between its parts element by element. | NOT VERIFIED (MEM; search did not find the record) |
| 21 | Yeh, C. et al. (2020). Using publicly available satellite imagery and deep learning to understand economic well-being in Africa. Nature Communications 11:2583 | See B3. | FULL (extracted text) |
| 22 | Sherman, L., Proctor, J., Druckenmiller, H., Tapia, H. & Hsiang, S. (2026). Global high-resolution estimates of the UN Human Development Index using satellite imagery and machine learning. Nature Communications 17:1315. doi:10.1038/s41467-026-68805-6 (NBER w31044, 2023) | See B1. | SNIP |
| 23 | Molitor, C., Cohen, ..., Proctor, J. & Carleton, T. (2025). Monitoring maize yield variability over space and time with unsupervised satellite imagery features. Remote Sensing 17(21):3641 | See B2. | SNIP/ABS |
| 24 | Aiken, E., Rolf, E. & Blumenstock, J. (2023). Fairness and representation in satellite-based poverty maps: evidence of urban-rural disparities and their impacts on downstream policy. IJCAI 2023, pp. 5888-5896 | See B4. | ABS |
| 25 | Adjei, Y.O. (2026). Do foundation model embeddings improve cross-country crop yield generalisation? A leave-one-country-out evaluation in Sub-Saharan Africa. arXiv:2605.08113 | See B5. | ABS |
| 26 | Proctor, J., Carleton, T. & Sum, S. (2023). Parameter recovery using remotely sensed variables. NBER w30861 | Remotely sensed regressors and outcomes bias FE and panel regressions; over 3/4 of 95 % CIs miss the true value; fix with multiple imputation. Downstream use, not training. | ABS |
| 27 | Jean, N. et al. (2016). Combining satellite imagery and machine learning to predict poverty. Science 353(6301):790-794 | Five countries; nightlight transfer learning; up to 75 % of variation explained. Cross-country transfer details are MEM. | ABS |
| 28 | Deines, J.M. et al. (2021). A million kernels of truth. Remote Sensing of Environment, doi:10.1016/j.rse.2020.112174 | US yield-monitor data. Skill rises with aggregation: pixel 0.31-0.40, field 0.45, county 0.69. RF fails on unseen years and places. | ABS |
| 29 | Jin, Z. et al. (2017). Mapping smallholder yield heterogeneity at multiple scales in Eastern Africa. Remote Sensing 9 | Western Kenya. Calibrated R2 0.3-0.6 at aggregated administrative units. No within/between-village split. | ABS |
| 30 | Burke, M., Driscoll, A., Lobell, D.B. & Ermon, S. (2021). Using satellite imagery to understand and promote sustainable development. Science 371(6535):eabe8628 | Review. | Record only |

## B. CLOSEST PRIOR WORK ON CENTRED, DEMEANED OR DIFFERENCED TARGETS

1. Sherman et al. 2026 (Nat Commun 17:1315; HDI). This is the closest. The main model is MOSAIKS plus ridge, trained on subnational HDI minus the national mean, with the known national mean added back. It explains 52 % of within-country provincial variation. The paper says the weights are tuned to the smaller within-country variation. Differences from us: group = country (not village-season), labels are admin-unit aggregates, the aim is downscaling (not transfer to an unseen country), and there is no rank-inside metric. I could not confirm whether the features are demeaned too (snippets only).
2. Molitor et al. 2025 (Remote Sensing 17(21):3641; Zambia district maize, MOSAIKS). "When explicitly trained on temporal anomalies, the models predict exclusively temporal variation" (R2 0.74; overall 0.83). The target is demeaned over time inside a district, not across fields inside a village.
3. Yeh et al. 2020 (Nat Commun 11:2583), read in full:
   - Trains CNNs on differenced targets (changes in wealth, from stacked image pairs). Village-level changes: r2 0.15-0.17. Index of differences: 0.35 at village level, 0.51 weighted at district level.
   - Reports pooled r2 0.67 in held-out countries vs 0.70 as the mean of within-country r2.
   - Says "much of the model's explanatory power ... appears to be in separating wealthier clusters from poorer clusters", and performance is "somewhat worse in settings where within-village variation in wealth is high".
   - Location jitter costs about 0.07 r2. This is direct support for outline point (f).
4. Aiken, Rolf & Blumenstock 2023. Poverty maps rank worse within urban and within rural groups than at national scale. It is an evaluation precedent for between-group skill inflating headline R2.
5. Adjei 2026 (arXiv 2605.08113). Field maize, 6,404 observations, 5 SSA countries, LOCO. All feature sets give negative R2, Prithvi gives no gain, and the paper blames the shift in the yield distribution (levels). No within-village evaluation is stated. This is the natural foil: their failure is in levels, and our claim is that ranking inside villages transfers.
6. Gormley & Matsa 2014. The methodological guard (demean x too).
7. Field-yield satellite papers have no within/between-village split: Burke & Lobell 2017, Lobell et al. 2020, Jin et al. 2017, Deines et al. 2021. I found no paper that reports between- vs within-village R2 for yield.
8. Precision agriculture often normalizes yield maps per field ("relative yield"). I found no specific cross-domain transfer paper for this. Not verified.

## C. NOVELTY VERDICT

The question: "village-centred training targets for cross-country transfer of field-level yield ranking".

- The method is NOT new. The within/FE transformation goes back to Mundlak 1978 and Maddala 1971. Demeaned targets for satellite ML exist (Sherman 2026 for HDI by country; Molitor 2025 with temporal anomalies), and so do differenced targets (Yeh 2020).
- The application and the empirical claim look new. I found no prior work that does all of these together:
  - trains field-level crop-yield models on village-season-demeaned targets, with the features demeaned too;
  - tests leave-one-country-out transfer of within-village ranking;
  - reports the exact between/within R2 split.
- Confidence: medium. This was web search only, with no citation chase.
- Safe wording: "To our knowledge, this is the first test of whether within-village yield relationships learned from satellite data transfer across countries better than level relationships."
- Do NOT write "first to train satellite models on demeaned targets". Sherman 2026 contradicts it.

## D. CORRECTIONS TO THE LEAD'S OUTLINE

Code check: in C:\Dev\DSC291DSSD\experiments\06_targets.py the "c" heads centre the inputs in the cells as well (lines 11, 86-92 and 183: `X = centred[name] if kind == "c" else inputs[name]`). The z heads use raw, uncentred inputs.

**(a) Three levels and the R2 identity**
- s = SSB/SST (field-weighted) is the sample correlation ratio eta^2, not an ICC. With few fields per cell it is biased upward: E[eta^2] is about ICC + (1-ICC)(J-1)/(N-1).
- The identity is exact for any predictor, because the cross term is zero inside each cell. It does not need a model.
- The correlation analogue (Robinson-type) is pure algebra:
  r_T = sqrt((1-eta_x^2)(1-eta_y^2)) r_W + eta_x eta_y r_B
  I did not read Robinson's own equation (the paper is a scan).

**(b) Pooled slope as a weighted average**
- Maddala 1971 gives the two-level form: OLS = (W+B)^-1 (W b_W + B b_B).
- The three-level form (S_W + S_V + S_C) is an exact extension by nested projections. Cite Antweiler 2001 or Baltagi, Song & Jung 2001 for nested error components; do not call it Maddala's.
- With 180 or 192 features and few countries, S_C has rank at most #data sets - 1, so b_C is undefined. Write X_C'y_C instead of S_C b_C.
- A matrix-weighted average does not lie between the level slopes element by element (Chamberlain & Leamer 1976, not verified).

**(c) Rank inside depends only on b**
- The arcsin formula is the large-n result under bivariate normality. The one pooled Spearman mixes cells with different within-variances. Centring with n_v = 3 also links residuals inside a cell. So "monotone in rho_W" is only approximate.
- The alignment should be measured in the target country's Sigma_W.

**(d) Ordering tonnes < z < c**
- The c heads are a true FE only because X is centred too. Good, and this is confirmed in the code.
- The z target is not "remove the country level". It z-scores only y; x stays raw. That is the Gormley & Matsa "demean only y" case:
  b_z = (S_W + S_V + S_C)^-1 Σ_c [X_c'(I-P_c) y_c] / sd_c
  The country cross-products leave the numerator, but S_C stays in the denominator. This shrinks and distorts the directions with between-country x variation. The 1/sd_c factor also reweights the data sets.
- So tonnes < z < c is still predicted, but for this reason.
- Arms the reviewer asked for:
  - data-set centring of y AND x, no scaling (proper data-set FE);
  - z-score of y with x centred per data set;
  - village-centred y with raw x, as a Gormley & Matsa negative control.
- What c learns is the pooled within slope, an S_W-weighted average of the country within slopes. Transfer needs beta_W to be the same across countries. That is the hypothesis itself, so test it:
  - estimate b_W,c and b_V,c per data set (Mundlak/REWB, Bell & Jones);
  - test b_W equality across countries, and test delta_V = b_V - b_W per data set.
- The "domestic vs international interaction" is a 2x2 (setting x target) contrast:
  [c - tonnes]_LOCO - [c - tonnes]_in-country, with a paired bootstrap over villages.
- Hausman is a test of parameter consistency, not of prediction risk, so the bias-variance claim is an analogy. Because the rank metric removes levels, the tonnes target can only gain precision in the slope direction.

**(e) Ridge**
- b = (S_T + lambda I)^-1 Σ_l X_l'y_l.
- Lambda acts on a different scale under the c target (within variance only). Tune lambda separately for each target, or the comparison is unfair.

**(f) Measurement error**
- The Griliches & Hausman abstract confirms that error is "magnified in the within dimension". The condition is that true x is more clustered within villages than the error.
- Errors shared by a whole village (GPS offset, co-registration) are removed by centring, so they do not hurt the inside score.
- Point-location contamination (Kenya points: x_obs = (1-w) x_i + w x_neighbour) is non-classical. After centring it attenuates more and mixes neighbours.
- Add the y side: label noise does not bias b, but it caps the attainable inside score. Max R2_inside is about 1 - s_noise^2/s_W^2(y), which is lower than the total reliability.
  - Lobell 2020: 8x8 m cuts vs full plot r = 0.51 (0.70 on pure stands).
  - The project's two-cut reliability of 0.87-0.93 is cut-to-cut repeatability, not cut-vs-field validity.
- To explain Kenya vs Malawi 2023, compare per data set:
  - eta^2 of y;
  - within variance of x vs noise;
  - point vs polygon;
  - field size;
  - within-cell y variance.
- Yeh 2020 supports this: about 0.07 r2 lost to jitter, and worse skill where within-village variation is high.

**(g) Local calibration**
- lambda = s_v^2/(s_v^2 + s_e^2/k) is the Battese, Harter & Fuller 1988 unit-level shrinkage, not Fay & Herriot's. FH is area-level, with gamma = s_v^2/(s_v^2 + psi_v).
- BHF shrinks the village mean residual from the synthetic regression prediction, not the raw level: ŷ_i = p_i + gamma (ȳ_k - p̄_k).
- With a centred head you also need a level model m̂_v (a tonnes head or the data-set mean):
  ŷ_i = m̂_v + gamma (ȳ_k - m̂_v) + (p^c_i - p̄^c_v)
- The level MSE is about gamma s_e^2/k plus estimation terms (Prasad-Rao 1990, MEM). Here s_e^2 is the within-cell residual variance of y - p.
- Score only fields that were not used as local cuts.

**(h) Anchor regression and the other links**
- The gamma semantics in the outline are correct (gamma=1 OLS, gamma=0 PA, gamma->inf IV).
- But the robustness theorem is about squared-error (level) risk under additive anchor shifts. Rank inside does not change under any shift that is constant within a village. So Thm 1 does not argue for the c target.
- The real link: c = PA with village dummies = argmin E[((I-P_A)(Y-Xb))^2]. Under the anchor SEM (B fixed) this argmin is the same after an anchor shift. Slope changes across countries (B differs) are outside anchor regression's model.
- Useful experiment: an anchor path with A = data-set dummies and A = village dummies, gamma in {0, 0.25, 0.5, 1, 2, 5}. This gives the reviewer's scale-sensitivity continuum, plus a level-MSE arm for gamma > 1.
- IRM is a preprint and has known weaknesses (Rosenfeld et al. 2021; Gulrajani & Lopez-Paz 2021, both MEM). CoRe (Heinze-Deml & Meinshausen 2021) and ICP (Peters, Buehlmann & Meinshausen 2016, JRSS-B, MEM) are closer relatives.
- Group DRO targets worst-group loss, not within-group relations. Cite it only as an alternative.

**Citation fixes**
- Burke & Lobell 2017 is Kenya only. Uganda is Lobell et al. 2020 AJAE.
- Griliches & Hausman: 1986.
- Bell & Jones: 2015, 3(1).
- Anchor title: "meet" in JRSS-B, "meets" on arXiv.
- Guo & Yang 2026: unverified.

## FILES

All files are in the scratchpad: C:\Users\flori\AppData\Local\Temp\claude\44c598d555ba2a3f\3e76c3ad-3b34-4de9-9e74-8305e2bb576c\scratchpad
- Extracted full texts: C:\Users\flori\AppData\Local\Temp\claude\44c598d555ba2a3f\3e76c3ad-3b34-4de9-9e74-8305e2bb576c\scratchpad\yeh.txt and C:\Users\flori\AppData\Local\Temp\claude\44c598d555ba2a3f\3e76c3ad-3b34-4de9-9e74-8305e2bb576c\scratchpad\lobell.txt (raw text, no spaces).
- Extraction script: C:\Users\flori\AppData\Local\Temp\claude\44c598d555ba2a3f\3e76c3ad-3b34-4de9-9e74-8305e2bb576c\scratchpad\tools\pdftxt.py
- Code checked: C:\Dev\DSC291DSSD\experiments\06_targets.py

Sources (main URLs):
- https://ar5iv.labs.arxiv.org/html/1801.06229
- https://econpapers.repec.org/RePEc:bla:jorssb:v:83:y:2021:i:2:p:215-246
- https://www.econometricsociety.org/publications/econometrica/1978/01/01/pooling-time-series-and-cross-section-data
- https://www.econometricsociety.org/publications/econometrica/1978/11/01/specification-tests-econometrics
- https://econometricsociety.org/publications/econometrica/1971/03/01/use-variance-components-models-pooling-cross-section-and-time
- https://nber.org/papers/t0037
- https://ideas.repec.org/a/eee/econom/v31y1986i1p93-118.html
- https://www.cambridge.org/core/journals/political-science-research-and-methods/article/explaining-fixed-effects-random-effects-modeling-of-timeseries-crosssectional-and-panel-data/0334A27557D15848549120FE8ECD8D63
- https://www.stats.uwo.ca/faculty/aim/2015/9938/articles/Robinson1950AmericanSociologicalReview.pdf
- https://arxiv.org/abs/1907.02893v3
- https://jpsm.umd.edu/publication/fay%2C-re-and-herriot%2C-ra-%281979%29%2C-estimates-income-small-places-application-james-stein
- https://www.rti.org/publication/error-components-model-prediction-county-crop-areas-using-survey-satellite-data
- https://web.stanford.edu/~mburke/papers/lobell_et_al_AJAE_2019.pdf
- https://econpapers.repec.org/RePEc:wly:ajagec:v:102:y:2020:i:1:p:202-219
- https://pmc.ncbi.nlm.nih.gov/articles/PMC5338538
- https://link.springer.com/article/10.1038/s42256-020-00257-z
- https://arxiv.org/abs/1911.08731v2
- https://www.preprints.org/manuscript/202611.0180
- https://ideas.repec.org/a/oup/rfinst/v27y2014i2p617-661..html
- https://ideas.repec.org/a/eee/econom/v101y2001i2p295-313.html
- https://link.springer.com/article/10.1007/s10994-020-05924-1
- https://arxiv.org/pdf/2008.01200
- https://par.nsf.gov//servlets/purl/10214710
- https://www.nature.com/articles/s41467-026-68805-6
- https://nber.org/papers/w31044
- https://www.mdpi.com/2072-4292/17/21/3641
- https://arxiv.org/pdf/2305.01783
- https://arxiv.org/abs/2605.08113
- https://nber.org/papers/w30861
- https://pubmed.ncbi.nlm.nih.gov/27540167/
- https://fse.fsi.stanford.edu/node/22165
- https://reap.fsi.stanford.edu/publication/mapping-smallholder-yield-heterogeneity-multiple-scales-eastern-africa-0