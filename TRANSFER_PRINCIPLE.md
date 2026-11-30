# What carries to a new country, and at what price

*29 Nov 2026. Synthesis of two rounds with a research advisor (Fable 5.2), a strict math referee, a literature
check, and the decisive tests `experiments/12b`, `14`–`19`. The full math, proofs and literature are in
[`THEORY.md`](THEORY.md) (written by another session; this file agrees with it). All numbers come from folds 1–4.
Fold 0 is still locked. Every test script first reproduced piece 06 exactly (gap 0 to 1e-14).*

---

## 1. The principle, in one sentence

**When data sets from several countries are pooled, a head trained on tonnes loses skill at ranking the fields
inside a village of a new country; a head trained on yield centred below the data-set level keeps it
(about +0.06 rank inside villages, for three input families).**

**The mechanism that fits all the facts.** Within-village slopes are only *partly* shared across data sets.
Pooling many foreign villages averages the slope noise away. A tonnes head cannot use this, because pooling also
creates level slopes *between* data sets and countries, and these do not average out. Centring removes them, so
group-centred learning mitigates the loss of local predictive relationships that comes with pooling
heterogeneous surveys. (It cannot remove differences in the relations themselves, in measurement quality or in
how crops are grown.)

**Fallback (if a reviewer pushes):** in this sample, the centring scale of the target changes what a pooled model
carries to a new country. The effect is absent for a single source, absent at small training size, and absent
inside one country.

## 2. What survived every attack, and what was refuted

**Survived.** (c − tonnes) abroad, with the full foreign pool: **+0.056 (A1), +0.068 (GL), +0.070 (M)** rank inside
villages. It holds:

| Attack | Result | File |
|---|---|---|
| The pipeline alone makes it (null simulation, real X, one slope, levels not tied to X) | No: 0 of 20 repeats reach the real value; the artefact goes the other way (A1 −0.014, GL −0.017) | `results/14_semi_synthetic/` |
| Kenya drives it | No: without Kenya it is larger (+0.063 / +0.074) | `results/16_transfer_matrix/` |
| The Ridge penalty makes it | No penalty lets tonnes reach c abroad; with oracle penalties for both heads it shrinks but stays (+0.035 / +0.042) | `results/17_artefacts/` |
| Different X preparation, empty values, different rows | Common preparation +0.065 / +0.058; same rows +0.054 / +0.051; complete rows the same | `results/17_artefacts/` |
| It is only the in-country home gain | Home gain of c ≈ 0; the effect is the new-country gain | `results/12b_within_between/` |

**Refuted (do not write these):**

| Earlier claim | What refutes it | File |
|---|---|---|
| Within slopes are the same in every country | At the **same** training size, abroad c is far below local c (A1c −0.072, GLc −0.103); I² 0.55–0.93 | `15_size_matched`, `12b` |
| A foreign field is as good as a local field | One local field = **3.7** foreign fields (A1c), **7.4** (GLc) | `15_size_matched` |
| Foreign data helps | Only with all ~20,000 foreign fields, and only for GLc (+0.036 on top of local) | `15_size_matched` |
| The interaction appears at any size | At matched size it is gone: A1 +0.001, GL −0.021 | `15_size_matched` |
| Transfer from ONE other country works with c | 82 single-source pairs: interaction ≈ 0; c loses as much as tonnes | `16_transfer_matrix` |
| The village is the special scale | A1: region-season 0.227 vs cell 0.229; GL: cell − region only +0.019 | `13` (THEORY.md), `12b` |
| The lift grows smoothly with distance | Unseen villages ≈ 0, unseen regions ≈ 0, new country +0.06: a **step** at the data-set border | `19_shift_curve` |
| A learned head is needed to rank inside villages | One raw index, no fit (`ndre_max`): median 0.233, right sign in 9 of 9, as good as every local Ridge head | `15_size_matched` |
| Intercropping explains Kenya | "strict" = "not flagged intercropped"; strict Kenya fields are also near 0; the sign is opposite in Tanzania and Rwanda | `12b` |

**One weak spot stays.** Leave-one-family-out (train on the other data family *and* other countries) gives only
+0.021 / +0.036, with the interval above 0 in 1 of 9. Part of the benefit comes from sources of the same family.

## 3. The theory: random-coefficient pooling with one extra bias

Data set $d$, village $g$, field $i$:

$$y = \alpha_d + \alpha_{dg} + \beta_d^\top x + \varepsilon,\qquad \beta_d = \bar\beta + \eta_d,\quad E\,\eta_d = 0,\quad \mathrm{Var}(\eta_d)=\Delta .$$

This is the random-coefficient model of Swamy (1970) and Pesaran & Smith (1995). On a pool of $S$ source data sets:

$$b_c \to \bar\beta + \bar\eta_S,\qquad b_T \to \bar\beta + \bar\eta_S + \bar c_S + k_S .$$

- $\bar\eta_S$: the mean slope deviation of the sources; its variance is $\Delta/S_{\text{eff}}$.
- $\bar c_S$: the village-level contamination $A_{V,d}\gamma_d$. It is small: home tonnes and home c point almost the same
  way inside villages (cosine 0.91 / 0.88).
- $k_S$: the slope **between data sets**. It exists only when the pool crosses data sets. Its sample size is the
  number of data sets (about 10), not the number of fields, so it never shrinks with more fields.

**Risk** = squared sine of the angle between the head's slope and the target's within slope (in the target's
within metric). With $n_t$ local and $n_f$ foreign fields:

| Head | Risk |
|---|---|
| home, c | $v_c / n_t$ |
| home, tonnes | $\lVert c_t\rVert_\perp^2 + v_T/n_t$ |
| abroad, c | $\underbrace{\lVert\eta_t\rVert^2 + \Delta/S_{\text{eff}}}_{B_c} + v_c/n_f$ |
| abroad, tonnes | $B_c + \lVert \bar c_S + k_S\rVert_\perp^2 + v_T/n_f$ |

**Every result follows from this table:**
- **One source** ($S=1$, no $k_S$): both heads carry $\eta_s-\eta_t$, so the interaction is ≈ 0.
- **Matched size:** the variance term $v/n$ dominates, and $v_c > v_T$ (centring costs one degree of freedom per
  village), so the interaction is ≈ 0.
- **Full pool:** $v/n_f \to 0$. c falls to its floor $B_c$ (cosine to the home c slope 0.944 / 0.885); tonnes stops at
  the higher floor $B_T$ (0.787 / 0.742). So c gains 2.5–3 times more from extra foreign fields.
- **Shift curve:** $k_S$ appears only when the pool crosses data sets, so the lift is a step, not a slope.
- **Centring ladder:** most of the gain comes from removing the country, data-set and region levels: that is $k_S$.

**The exchange rate (the key quantity).** $n_f$ foreign fields equal $n_t$ local fields when
$v_c/n_t = B_c + v_c/n_f$:

$$E(n_t)=\frac{n_f}{n_t}=\frac{1}{1-n_t/n^*},\qquad n^*=\frac{v_c}{B_c}.$$

$n^*$ is the break-even local sample: above it, no amount of foreign data replaces local data. For tonnes,
$B_T > B_c$, so $n^*_T$ is small; this is why tonnes abroad almost never reaches local tonnes. GL has a higher rate
(7.4) than A1 (3.7): more dimensions, more room for $\eta_d$.

**What the simulation does and does not show.** The null worlds (one common slope) make both heads *gain* abroad.
A world with only different slopes makes both heads lose. The real pattern needs both at once: slopes that differ by
data set **and** a level slope between data sets that differs between pool and target. No simulated world had both,
so the mechanism is *consistent* with every result but not *reproduced* by simulation. The paper must say this.
(One more world, with data-set-specific $\gamma_d$ and the real level spread, would close it.)

**Referee corrections kept:** the orderings are proven for within **Pearson**, not Spearman (the Gaussian link
is off by up to ±0.035 here). Exact invariance (A2) is replaced by *relative* invariance:
$\cos(\bar\beta_W^{\text{pool}},\beta_t) > \cos(b_T^{\text{pool}},\beta_t)$, which held in 8 of 9 (A1) and 9 of 9 (GL).

## 4. How RQ2 and RQ4 form one core

The exact R² split is orthogonal: the level of a village and the order of fields inside it are two separate
estimation problems.

1. **Where the skill is (RQ2).** After the ANOVA correction, villages hold a median of **0.32** of the yield
   variance (observed 0.49; small villages inflate it). So about two thirds of the variance lies *inside* villages,
   and pictures explain almost none of it (R² inside 0.00–0.18).
2. **Why a tonnes head ignores that part.** Nearly all the R² a tonnes head can win lies between villages (part
   between 0.05–0.46, part inside 0.00–0.11). Its weights serve the levels (it also picks about 10× smaller
   penalties).
3. **What carries (RQ4).** Levels do not carry to a new country. The ranking inside villages carries if the target
   is centred and the pool is large and mixed: +0.06 over tonnes.
4. **The price.** One local field is worth 4–7 foreign fields. A raw red-edge index with no fit already gives 0.233;
   only GLc on the full pool clearly beats it.

**Suggested title claim:** *"Satellite models learn villages, not fields: what carries to a new country, and at
what price."*

## 5. The fold-0 plan: ONE primary hypothesis

**Freeze H1 for GL:** the pooled mean over the 9 data sets of (GLc − GL), rank inside villages, held-out country,
full foreign pool. Power 0.87–0.93 at the folds 1–4 effect (`results/18_fold0_power/`). It was the main test of
piece 06, so it is not a new choice, and it survived every artefact check.

Rules to hash **before** the unlock:
- Heads frozen; train on folds 1–4 of the other countries only.
- Test rows: locked fields of the held-out country in cells of 3 or more (fix the exact row rule first).
- Equal weight per data set; 2,000 village re-draws; two-sided 95 % interval.
- Confirmed = the interval is above 0.
- Write down now that the estimate will probably shrink: the detectable effect is about the size of the effect
  itself (power 0.39 at half the effect).

Secondary, descriptive only, no claim: A1c − A1; GLc against `ndre_max`; per data set; non-inferiority (power
0.54–0.69) and the interaction (0.49–0.77). Fold 0 gives new **villages** in the same 6 countries; it does not test
a seventh country.

## 6. Must not claim

1. "The within-village relation is invariant across countries." It is partly shared.
2. "Foreign data is as good as local data" or "transfer is free."
3. "Foreign data helps" without "only GLc, only with the full pool."
4. "Village-level centring is the key." Any centring at or below the data set or region gives most of it.
5. "Transfer from one country works."
6. "The spatial scale of the objective solves distribution shift." The lift is a step at the data-set border.
7. "Pictures rank fields inside a village well." Rank 0.04–0.46; one raw index does most of it.
8. Practical value for visit lists inside villages (a picture head beats the best no-picture model in 1 of 144).
9. "Nine replications" or "six independent countries." Leave-one-family-out is weak; the country-level test has
   p ≈ 0.09.
10. z-score wins as interaction evidence (inside one data set z is an affine copy of tonnes: home gain 0 by
    construction).
11. "0 of 9 home wins is a theorem."
12. "Label noise is not the limit" for Kenya (no two-cut data there; two cuts share field-level error).
13. "Position error explains Kenya." It is not separated from a weak true signal.
14. That the theory *predicts* the interaction. It explains it after the fact; no simulation reproduced tonnes
    losing abroad.
15. Spearman orderings as proven (Pearson only).
16. Piece 06 as confirmation. Only fold 0 can confirm, and only H1.
17. Anything from M as support (calendar months do not line up across countries).
18. "First" or "a new decomposition." The R² split is in Snijders & Bosker and Rights & Sterba (2019); the c target
    is the within/FE transformation (Mundlak 1978), and centred targets for satellite ML exist (Sherman et al. 2026,
    Nature Communications, HDI). Safe wording: *"To our knowledge, this is the first test of whether within-village
    yield relations learned from satellite data transfer across countries better than level relations."*

## 7. Sources in this repository

| What | Where |
|---|---|
| Math, proofs, literature, must-not-claim list | `THEORY.md` |
| Strict referee report on the math | `results/advisor_reports/part4.md` |
| Literature check (Sherman 2026, Yeh 2020, Adjei 2026, Guo & Yang unverified) | `results/advisor_reports/part0.md` |
| Within/between slopes, Hausman, Kenya vs Malawi 2023, "strict" | `experiments/12b_within_between.py`, `results/12b_within_between/` |
| Null simulation | `experiments/14_semi_synthetic.py`, `results/14_semi_synthetic/` |
| Size-matched transfer, learning curves, raw-index floor, trees | `experiments/15_size_matched.py`, `results/15_size_matched/` |
| Transfer matrix, without Kenya, family hold-out, cosines | `experiments/16_transfer_matrix.py`, `results/16_transfer_matrix/` |
| Penalty path, X preparation, variance components, two-cut reliability | `experiments/17_artefacts.py`, `results/17_artefacts/` |
| Fold-0 power (counts only) | `experiments/18_fold0_power.py`, `results/18_fold0_power/` |
| Shift curve (random / village / region / country) | `experiments/19_shift_curve.py`, `results/19_shift_curve/` |
| All raw agent reports | `results/advisor_reports/` |
