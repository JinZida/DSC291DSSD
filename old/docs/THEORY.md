# THEORY — the within/between foundation of the transfer result

> **Status.** Final research note, 29 Nov 2026. It corrects a draft after a strict referee report. Where they disagree, this note follows the referee; in three places I refined the referee (footnotes give the reason).
>
> **Companion.** [`TRANSFER_PRINCIPLE.md`](TRANSFER_PRINCIPLE.md) (another session) holds the follow-up tests 14–18 and links back here. This file holds the math and the evidence of pieces 04, 06, 09, 12, 13 and 19.
>
> **Data.** Open folds 1–4 only; fold 0 was not read or scored; all p-values and Holm counts are exploratory; no model was refitted. "E*n*" points to the evidence table (§9).

---

## 0. Summary for a team member

Most of the $R^2$ of a yield model is *level*: between villages, regions and data sets. The skill to rank fields *inside* a village is small and separate. A raw-tonnes model learns a slope that is mostly the between slope. If we train on "yield minus a group mean", the coarse cross products leave the slope, and in a held-out country the rank inside villages goes up. Removing the coarse levels (country, data set, region, region-season) does the work. The village cell adds little beyond region-season.

### 0.1 Five safe statements

**S1. The $R^2$ split is exact; $s$ is not an ICC.**
- *Plain:* $R^2$ is a weighted sum of a between-cell part and an inside part. The weight $s$ is the between-cell share of yield variance *in this sample*; with small cells it is too large, even for random labels.
- *Math:* $R^2=sR^2_{\rm b}+(1-s)R^2_{\rm in}$; $R^2_{\rm in}=r_W^2-(\kappa-r_W)^2$; $s=\eta^2$; shuffle: $E[s]=(J-1)/(N-1)$; random effects: $s\to\mathrm{ICC}+(1-\mathrm{ICC})/\bar n$.
- *Evidence:* identity error $\le4\times10^{-16}$ (E1); shuffle law consistent in 9 of 9 (E2); Kenya $s=0.389$, ICC ≈ 0.31 (E3).

**S2. The tonnes slope is an exact matrix-weighted mix of level slopes.**
- *Plain:* A raw-tonnes slope mixes the slopes inside cells, between cells and between data sets. With at most 10 data sets the data-set slope cannot be estimated; only its cross product enters. For A1 the inside slope is only 4–28 % of each one-feature pooled slope.
- *Math:* $b_T=S^{-1}(S^{xy}_W+S^{xy}_V+S^{xy}_D)=\sum_\ell S^{-1}S_\ell b_\ell$ (nested levels, same rows); $\mathrm{rank}\,S_D\le D_{\rm tr}-1\le9\lt p$.
- *Evidence:* error $1.9\times10^{-12}$ (E5); 4–28 % (E7).

**S3. The rank inside villages sees only the slope direction; no level can move the c slope.**
- *Plain:* For one linear model the rank inside villages depends only on the slope direction. The c target is a squared loss on differences between fields of one village, so no village, data-set or country level moves its slope. The tonnes slope moves with them.
- *Math:* $\rho_{\rm in}(a+Xb)$ depends on $b/\lVert b\rVert$ only; Gaussian: $\rho_{\rm in}=\tfrac6\pi\arcsin(\cos_t(b,\beta_t)R_\ast/2)$; $\sum_{i\lt j\in v}((y_i-y_j)-b^\top(x_i-x_j))^2=n_v\sum_{i\in v}(\tilde y_i-b^\top\tilde x_i)^2$; $E\,b_T-\beta=S^{-1}(a_V+a_D)$.
- *Evidence:* Gaussian link, 162 cases, mean gap 0.014, max 0.041 (E12).

**S4. Empirical, held-out country.**
- *Plain:* Training on yield minus group means raises the rank inside villages of a new country. Region-season centring gives almost all of the gain. Centring X or rescaling y changes it by ≤ 0.010. The gain is larger abroad than at home on average, but clear per data set in only 1–3 of 9, and Kenya with M reverses.
- *Math:* pooled mean $\rho_{\rm in}$ over 9 data sets; $I_d=[\rho_{\rm in}(c)-\rho_{\rm in}(T)]_{\rm country}-[\rho_{\rm in}(c)-\rho_{\rm in}(T)]_{\rm village}$.
- *Evidence:* A1 0.173 → 0.229, M 0.103 → 0.173, GL 0.185 → 0.253, 0 Holm-clear losses (E14, E15); region-season 96/105/86 % of the gain (E16); pooled $I_d$ 0.056 [0.032, 0.080], 0.065 [0.018, 0.112], 0.058 [0.029, 0.082] (E23); Kenya Mc −0.054 [−0.084, −0.027] (E26).

**S5. Local calibration follows an exact law.**
- *Plain:* With $k$ measured fields in a village, "model plus their mean error" beats "their mean" by the factor $\sqrt{1-R^2_{\rm in}}$, for every $k$. The best shrinkage is the small-area EBLUP, with the prior level from a *level* model.
- *Math:* $\mathrm{RMSE}_S/\mathrm{RMSE}_B=\sqrt{1-R^2_{\rm in}}$; $\phi_k=\tau^2/(\tau^2+\sigma_r^2/k)$.
- *Evidence:* $k=1$: mean gap 0.004, max 0.008 (E37).

*Sanity check, not evidence:* in-country, z equals tonnes up to fold scale (max gap 0.0044, E11).

### 0.2 Five things we must not claim
1. "Within-village relations are invariant across countries" or "more invariant than between-village ones" (E31–E33).
2. "The village scale is essential" or "local within-village slopes drive the gain" (E15, E16).
3. "The theory proves tonnes < z < c", "c always beats z", or "the interaction is clear per data set" (E19, E25, E26).
4. "GPS points, measurement error or polygons explain Kenya's low and Malawi 2023's high inside skill" (§6.6).
5. "$s$ is the ICC" or "the between-village share of yield variance" (E3).

Full list: §11.1.

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| $i,v,r,d,t$ | field; cell = village-season; region-season; data set; target data set (Malawi has 3 data sets, Zimbabwe 2) |
| $n_v,J,N,D_{\rm tr},\bar n$ | fields in $v$; cells; fields; training data sets ($\le10$ in LOCO); $N/J$ |
| $y$, $X\in\mathbb R^{N\times p}$ | yield (t/ha); inputs A1 ($p=10$), M ($p=180$, calendar months), GL ($p=192$, Galileo) |
| $A$; $Q_W=I-P_V$, $Q_V=P_V-P_D$, $Q_D=P_D-P_1$ | cell indicators; within-cell, between-cell, between-data-set projections ($P_\cdot$ projects onto group constants) |
| $S_\ell=X^\top Q_\ell X$, $S^{xy}_\ell=X^\top Q_\ell y$, $b_\ell=S_\ell^+S^{xy}_\ell$ | level cross products ($S=\sum_\ell S_\ell$, $S_B=S_V+S_D$); level slope |
| $\alpha$, $a_\ell=X^\top Q_\ell A\alpha$ | cell intercepts (incl. data-set and country intercepts); their cross product with $X$ |
| $\beta,\beta_d,\beta_t$ | common within slope; slope of $d$; target's within best linear predictor on observed $x$ |
| heads | T = tonnes; z = $(y-m_d)/\mathrm{sd}_d$, raw X; d0 = $y-m_d$, raw X; ct, ds, rg, rs = $y$ and X centred per country, data set, region, region-season; c0 = $y-\bar y_v$, raw X; c = $y-\bar y_v$, X centred in cells |
| $s,R^2_{\rm b},R^2_{\rm in}$; $r_W,\kappa,g$ | between share $\eta^2$, $R^2$ between and inside cells; within Pearson, spread ratio $\mathrm{sd}(\tilde p)/\mathrm{sd}(\tilde y)$, calibration slope $r_W/\kappa$ |
| $\rho_{\rm in}$ | one Spearman of pooled cell-centred $y$ and $p$, cells with $n_v\ge3$ |
| $\Sigma_t,\sigma_t^2,R_\ast,\cos_t$ | target within covariance of $x$; target within residual variance; oracle within correlation; cosine in the $\Sigma_t$ inner product |
| settings | *country* = leave one country out (LOCO; Burundi, Uganda always train); *village* = in-country, four village folds |

**Code facts** (checked by draft and referee): Ridge imputes the training median, clips to the training 1–99 % range, standardises (ddof 0), and uses the target mean as intercept. Every head picks its penalty (17 values) by the MSE of its *own* target on inner village folds that mix all training data sets. An empty c input gets the median of the centred column (≈ 0). c (and every centred level in piece 13) trains only on groups with ≥ 3 training fields.

---

## 2. The exact $R^2$ split

**Definition 2.1** (`split_r2`, one data set). With $\tilde y_i=y_i-\bar y_{v(i)}$ and $\tilde p_i=p_i-\bar p_{v(i)}$:
$$\mathrm{SST}=\underbrace{\textstyle\sum_vn_v(\bar y_v-\bar y)^2}_{\rm SSB}+\underbrace{\textstyle\sum_i\tilde y_i^2}_{\rm SSW},\qquad\mathrm{SSE}=\underbrace{\textstyle\sum_vn_v(\bar y_v-\bar p_v)^2}_{\rm EB}+\underbrace{\textstyle\sum_i(\tilde y_i-\tilde p_i)^2}_{\rm EW},$$
$s=\mathrm{SSB}/\mathrm{SST}$, $R^2_{\rm b}=1-\mathrm{EB}/\mathrm{SSB}$, $R^2_{\rm in}=1-\mathrm{EW}/\mathrm{SSW}$.

**Proposition 2.1 (exact split).** If $\mathrm{SSB},\mathrm{SSW}>0$: $R^2=sR^2_{\rm b}+(1-s)R^2_{\rm in}$.
*Proof.* Cross terms vanish since $\sum_{i\in v}\tilde y_i=\sum_{i\in v}(\tilde y_i-\tilde p_i)=0$; so $R^2=[(\mathrm{SSB}-\mathrm{EB})+(\mathrm{SSW}-\mathrm{EW})]/\mathrm{SST}$. $\blacksquare$
A global bias enters only EB; a one-field cell counts only as "between"; two-field cells enter $R^2_{\rm in}$ but not $\rho_{\rm in}$ (`MIN_CELL = 3`), so the two use different fields.

**Lemma 2.2.** $R^2_{\rm in}=2r_W\kappa-\kappa^2=r_W^2-(\kappa-r_W)^2$. So $R^2_{\rm in}\le r_W^2$ (equality iff $g=1$), and for $r_W>0$, $R^2_{\rm in}\lt0$ iff $g\lt1/2$.
*Proof.* $\mathrm{EW}=\mathrm{SSW}-2\sum\tilde y\tilde p+\sum\tilde p^2$; divide by SSW. $\blacksquare$

**Corollary 2.3.** A cell-level term $p_i\mapsto p_i+h_{v(i)}$ changes only EB. A cell-constant predictor has $R^2_{\rm in}=0$ and $R^2\le s$. Since $R^2\le s+(1-s)R^2_{\rm in}$, $R^2>s$ implies $R^2_{\rm in}>0$.

**Proposition 2.4 ($s$ is a correlation ratio $\eta^2$, not an ICC).** (a) If $y$ is permuted uniformly over the $N$ fields, $E[s]=(J-1)/(N-1)$ exactly. (b) In the one-way random-effects model, $E\,\mathrm{SSB}=(J-1)\sigma_e^2+(N-\sum n_v^2/N)\sigma_a^2$, $E\,\mathrm{SSW}=(N-J)\sigma_e^2$, and $s\to\mathrm{ICC}+(1-\mathrm{ICC})/\bar n$ as $J\to\infty$.
*Proof.* (a) $\bar y_v$ is a mean of $n_v$ draws without replacement from $N$ values of variance $\mathrm{SST}/N$, so $E\,\mathrm{SSB}=\frac{\mathrm{SST}}{N}\sum_v\frac{N-n_v}{N-1}=\mathrm{SST}\frac{J-1}{N-1}$. (b) Law of large numbers over cells. $\blacksquare$
One permutation per data set: the data are *consistent with* (a) (m10; E2). With $\bar n\approx2.5$ (Zimbabwe 2024), pure noise gives $s\approx0.40$.

**Corollary 2.5 (Robinson's form; exact).** With $\eta_y^2=s$, $\eta_p^2$ the between share of $p$ and $r_B$ the field-weighted correlation of cell means, $r(y,p)=\eta_y\eta_p\,r_B+\sqrt{1-\eta_y^2}\sqrt{1-\eta_p^2}\,r_W$. This is eq. (1) of Robinson (1950): a high total correlation can come from $r_B$ alone. (Total covariance = between + within; divide by the sds.)

**Corollary 2.6 (three-level split).** Pooled over data sets, with $E_D=\sum_dn_d(\bar y_d-\bar p_d)^2$, $E_V=\sum_vn_v[(\bar y_v-\bar p_v)-(\bar y_d-\bar p_d)]^2$, $E_W=\mathrm{EW}$ and $\mathrm{SS}_\ell$ the same for $y$: $R^2=\sum_\ell s_\ell R^2_\ell$, $s_\ell=\mathrm{SS}_\ell/\mathrm{SST}$, $R^2_\ell=1-E_\ell/\mathrm{SS}_\ell$ (Lemma 3.2 for $y$ and $y-p$; the grand bias goes into $E_D$). Not computed yet.

**Corollary 2.7 (label-noise ceiling; M4).** For independent field-level noise in $y$, $R^2_{\rm in}\le r_W^2\le\mathrm{rel}_W(y)$ (population). In the sample, $E\,\mathrm{SSW}_e=(N-J)\sigma_e^2$ and $E\,\mathrm{SST}_e=(N-1)\sigma_e^2$, so $1-\mathrm{rel}_W=(1-\mathrm{rel}_T)\frac{N-J}{(N-1)(1-s)}$. The noise factor is $\approx(1-J/N)/(1-s)$, not $1/(1-s)$ (E4).

---

## 3. Levels and slopes

### 3.1 Nested projections
**Definition 3.1.** For nested groupings, $Q_\ell=P_\ell-P_{\ell-1}$ and $Q_W=I-P_V$. Chains used: (i) cell ⊂ data set; (ii) cell ⊂ region-season ⊂ region ⊂ data set ⊂ country (needs each village in one region, as `13_centring_scale.py` builds the groups). The 2 km box is **not** in a chain (M9): it is finer than the cell and cuts 61–95 % of scored cells (E20). A village over all seasons spans data sets, so it is not in chain (ii).

**Lemma 3.2.** The $Q_\ell$ are pairwise orthogonal projections summing to $I-P_1$. So $\mathrm{SST}=\sum\mathrm{SS}_\ell$, $S=\sum S_\ell$, $S^{xy}=\sum S^{xy}_\ell$, $\mathrm{rank}\,S_\ell\le\mathrm{rank}\,Q_\ell$. *Proof:* for $U_1\subset U_2$, $P_{U_2}-P_{U_1}$ projects onto $U_2\ominus U_1$. $\blacksquare$

### 3.2 The matrix-weighted identity
**Proposition 3.3 (exact).** Assume (a) the same rows and preprocessed $X$ at every level, (b) nested groups, (c) unweighted OLS with an intercept, (d) $S\succ0$. Then $S_\ell b_\ell=S^{xy}_\ell$ and
$$b_T=S^{-1}S^{xy}=\textstyle\sum_\ell W_\ell b_\ell,\qquad W_\ell=S^{-1}S_\ell,\qquad\sum_\ell W_\ell=I .$$
For $p=1$ the weights $S_\ell/S$ are convex (Maddala 1971, two levels).
*Proof.* $S^{xy}_\ell=(Q_\ell X)^\top Q_\ell y\in\mathrm{range}(S_\ell)$, so $S_\ell S_\ell^+S^{xy}_\ell=S^{xy}_\ell$; sum, multiply by $S^{-1}$. $\blacksquare$

**Remark 3.4 (not identified).** In LOCO $D_{\rm tr}\le10$, so $\mathrm{rank}\,S_D\le9\lt p$ even for A1 (m1); with countries, $\le6$. $b_D$ is not identified; only $S^{xy}_D$, a sum of at most 10 terms, enters $b_T$.

**Remark 3.5 (hull caveat).** For $p>1$, $b_T$ need not lie between the level slopes; a matrix-weighted average can fall outside the hull of its parts (Chamberlain & Leamer 1976). "Tonnes is pulled toward $b_V$ and $b_D$" is a one-dimensional statement. The coded c head is not this $b_W$ (other rows, Ridge, other penalty).

**Proposition 3.6 (Ridge as coded).** With $\Lambda=\mathrm{diag}$(training sd), $b_\nu=(S+\nu\Lambda^2)^{-1}S^{xy}=\sum_\ell(S+\nu\Lambda^2)^{-1}S_\ell b_\ell$. The total weight is not symmetric; it is similar to $S^{1/2}(S+\nu\Lambda^2)^{-1}S^{1/2}$, whose eigenvalues lie in $[0,1)$ (m3). $\Lambda^2=\mathrm{diag}(S)/N$ for T and z, $\mathrm{diag}(S_W)/N$ for c, so Ridge rotates them differently. Clipping and imputation are outside the formula.
*Proof.* With $\tilde X=(I-P_1)X\Lambda^{-1}$: $b=\Lambda^{-1}(\tilde X^\top\tilde X+\nu I)^{-1}\tilde X^\top y=(S+\nu\Lambda^2)^{-1}S^{xy}$. $\blacksquare$
For A1, Ridge ≈ OLS in LOCO (E10), so the OLS algebra applies directly.

### 3.3 Contextual effects and the Hausman test
**Assumption A1.** $y=\mu\mathbf 1+A\alpha+X\beta+\varepsilon$, $\alpha$ arbitrary, $E[\varepsilon\mid X,\alpha]=0$, $\mathrm{Var}\,\varepsilon=\sigma^2I$. Contextual coefficients: $\hat\delta_\ell=S_\ell^+a_\ell$.

**Proposition 3.7 (Mundlak; exact).** In the OLS of $y$ on $[\mathbf 1,X,P_VX]$, the coefficient on $X$ is $b_W=S_W^{-1}S^{xy}_W$ and on $P_VX$ it is $b_B-b_W$, $b_B=S_B^{-1}S^{xy}_B$.
*Proof.* $Q_WX\perp\mathrm{span}\lbrace\mathbf 1,P_VX\rbrace$, so FWL gives $b_W$; the centred normal equations of $P_VX$ give $S^{xy}_B=S_B(b_W+\gamma)$. $\blacksquare$

**Proposition 3.8 (exact slopes under A1).** $b_W=\beta+S_W^{-1}X^\top Q_W\varepsilon$ (unbiased, variance $\sigma^2S_W^{-1}$) and $b_T=\beta+S^{-1}(a_V+a_D)+S^{-1}X^\top(I-P_1)\varepsilon$. With $D$ fixed, $a_D/N=\sum_d\pi_d(\bar x_d-\bar x)(\bar\alpha_d-\bar\alpha)+o(1)$ is a sum over $D$ data sets with no law of large numbers. *Proof:* substitute A1; $Q_\ell\mathbf 1=0$, $Q_WA=0$. $\blacksquare$

**Proposition 3.9 (invariance; efficiency only under A1).** For $\hat b=Ly$: (i) $\hat b$ is unchanged by all $y\mapsto y+Ag$ iff $LA=0$; (ii) under A1, among $L$ with $LA=0$, $LX=I$, $\mathrm{Var}(Ly)\succeq\sigma^2S_W^{-1}$, with equality iff $L=S_W^{-1}X^\top Q_W$; (iii) tonnes has $L_TA\neq0$ and a bias unbounded over $\alpha$.
*Proof of (ii).* $LA=0$ gives $L=LQ_W$; with $L=S_W^{-1}X^\top Q_W+\Delta$, unbiasedness gives $\Delta Q_WX=0$, so $\mathrm{Var}(Ly)=\sigma^2(S_W^{-1}+\Delta Q_W\Delta^\top)$. $\blacksquare$
*Scope (M10).* The coded c head is Ridge (still $L_\nu A=0$), drops cells with < 3 training fields, and its fields are dependent (roughly 19–49 % of within-cell yield variance lies between 2 km boxes in a cell; approximate, as boxes are not nested in cells), so GLS, not OLS, is efficient. Write **"unbiased and invariant to intercepts; efficient only under A1."**

**Remark 3.10 (Hausman as a robust Wald test; m4).** Bell & Jones (2015) stress that the Hausman test asks whether within and between effects are similar, not "FE or RE". The Mundlak Wald test equals the FE−RE contrast under RE-GLS or in cluster-robust form, not for pooled OLS with i.i.d. variance. Piece 12 uses $H=(b_W-b_B)^\top\hat V^{-1}(b_W-b_B)$, $\hat V$ from 2,000 village re-draws: a cluster-robust Wald test of "no contextual effect". With random cell effects uncorrelated with $x$, the efficient estimator is RE-GLS, $(S_W+\theta S_B)^{-1}(S^{xy}_W+\theta S^{xy}_B)$ (Maddala 1971), not pooled OLS.
*Data:* within ≠ between in 8 of 9 data sets; Malawi 2023 (p 0.385) is **no detected gap, not absence** (E9). All 10 A1 contextual effects are positive (E8).

---

## 4. Ranking inside villages

**Definition 4.1.** $\rho_{\rm in}(p)$ is one Spearman of the pooled $\tilde y_i$ and $\tilde p_i$ over fields in cells with $n_v\ge3$. The country setting uses one fit; the village setting pools four fold fits.

**Proposition 4.2 (invariances).** (i) $\rho_{\rm in}(p+h)=\rho_{\rm in}(p)$ for cell-level $h$. (ii) $\rho_{\rm in}(cp+h)=\mathrm{sign}(c)\rho_{\rm in}(p)$ for a global $c\ne0$. (iii) Not invariant to a cell- or fold-specific scale, or to a non-affine $f(p)$.
*Proof.* (i), (ii): $\tilde p$ is unchanged or scaled by $c$. (iii): two cells with $p$-deviations $\pm1$, $\pm2$ and $y$-deviations $\pm2$, $\pm1$; scaling one cell reorders the pooled values. $\blacksquare$

**Corollary 4.3 (one global linear fit).** If $p=a+b^\top x$, then $\tilde p=b^\top\tilde x$, so $\rho_{\rm in}$ depends on the training data only through the direction and sign of $b$; no metric is involved (m14). Group means matter only through how they shape $b$.
*Fold-scale caveat.* In the village setting z is one affine map of $y$ per fold, and Ridge picks the same penalty, so $\tilde p_z=\tilde p_T/\mathrm{sd}_k$ in fold $k$; pooled ranks differ only through these four factors (E11). A sanity check, not evidence.

**Proposition 4.4 (alignment; exact).** In target $t$, with $\tilde y=\beta_t^\top\tilde x+\tilde\varepsilon$, $\Sigma_t=\mathrm{Var}\,\tilde x$, $\sigma_t^2=\mathrm{Var}\,\tilde\varepsilon$:
$$\rho_W(b)=\frac{b^\top\Sigma_t\beta_t}{\sqrt{b^\top\Sigma_tb\,(\beta_t^\top\Sigma_t\beta_t+\sigma_t^2)}}=\cos_t(b,\beta_t)\,R_\ast,\qquad 1-\cos_t^2=\frac{\lVert B_\perp\rVert_t^2}{\lVert\beta_t+B\rVert_t^2}\ \ (b=\beta_t+B),$$
$B_\perp$ = the part of $B$ $\Sigma_t$-orthogonal to $\beta_t$, $R_\ast^2=\beta_t^\top\Sigma_t\beta_t/(\beta_t^\top\Sigma_t\beta_t+\sigma_t^2)$. *Proof:* factor $\rho_W$ and work in the coordinates $\Sigma_t^{1/2}b$. $\blacksquare$
*Caution (sign).* $1-\cos_t^2$ is a correct identity but a **bad error measure**: it ignores the sign. A slope that points exactly backwards ($b=-\beta_t$, $\cos_t=-1$) has $1-\cos_t^2=0$, yet it reverses every rank ($\rho_W=-R_\ast$). Measure misalignment with the **signed** $1-\cos_t$ (or report $\cos_t$ itself); then a reversed slope costs the most (2). Lemma 5.5 is not affected: there $I-G_S\succ0$, so the cosine is positive.
A parallel bias changes only $\kappa$ (so $R^2_{\rm in}$), not the rank. Use the exact form, not a small-bias expansion (M8): a large parallel bias makes a given $B_\perp$ cost *less*. $\beta_t$ is the target's within BLP on observed $x$; exogeneity is not needed for prediction (M14).

**Proposition 4.5 (Gaussian link).** For a bivariate normal with correlation $\rho$, Spearman is $\frac6\pi\arcsin(\rho/2)$ (Pearson 1907; Kruskal 1958) and Kendall's $\tau$ is $\frac2\pi\arcsin\rho$; Kendall's formula holds for every elliptical law (Lindskog, McNeil & Schmock 2003), hence for scale mixtures of cells with one shape. If correlations differ between cells, $\rho_{\rm in}$ is a mixture weighted toward wide cells. So $\rho_{\rm in}\approx\frac6\pi\arcsin(\cos_tR_\ast/2)$ (E12). The S1+ scale loss $(2\sin(\pi\rho_{\rm in}/6))^2-R^2_{\rm in}$ is largest in Malawi 2023, then Malawi 2022, Rwanda, Kenya (m11; E13).

**Proposition 4.6 (c is a pairwise loss inside villages; exact).** For any $b$ and cell $v$:
$$\textstyle\sum_{i\lt j\in v}\big((y_i-y_j)-b^\top(x_i-x_j)\big)^2=n_v\sum_{i\in v}(\tilde y_i-b^\top\tilde x_i)^2 .$$
So the c objective is a pairwise squared ranking loss inside villages, each village weighted by $1/n_v$. It is invariant to every additive shift of $y$ or $x$ that is constant in a cell: cell, region, data-set and country intercepts, and cell-level input offsets. Tonnes has none of these invariances: $E\,b_T-\beta=S^{-1}(a_V+a_D)$.
*Proof.* $\sum_{i\lt j}(e_i-e_j)^2=n\sum_i(e_i-\bar e)^2$ for $e_i=y_i-b^\top x_i$. $\blacksquare$
*Scope.* The c penalty is chosen by within MSE, also invariant. c differs from tonnes in four ways (target, X centred, rows in cells with ≥ 3 fields, Ridge geometry): say "the within transformation", not only "the target".

**Remark 4.7 (nonlinear heads).** (a) Smooth $f$: $\tilde p_i=\nabla f(\bar x_v)^\top\tilde x_i+(R_i-\bar R_v)$, $\lvert R_i-\bar R_v\rvert\le\frac12\mathrm{Lip}(\nabla f)(\lVert\tilde x_i\rVert^2+n_v^{-1}\sum_j\lVert\tilde x_j\rVert^2)$ (m5): gradients are taken at the village means. (b) Trees are piecewise constant in absolute $x$; a cell inside one leaf gives ties; nothing in §3–§5 carries over exactly. (c) In linear stacks, cell-constant members drop out.

---

## 5. Transfer to a new country

This replaces the draft's "transfer theorem" (M14): proved (5.2), conditional (5.3), data (5.4–5.5), not shown (5.6).

### 5.1 Assumptions
A country is held out; the pool is the other data sets plus Burundi and Uganda; each target is scored alone.
- **T0** Each input means the same in every country (doubtful for calendar-month M and processing baselines).
- **T1** A1 holds in each $d$ with slope $\beta_d$; $\beta_t$ is the target's within BLP on observed $x$; fields in a cell are independent.
- **T2** $\beta_d=c_d\beta$, $c_d>0$. **T2s:** $c_d\equiv1$.
- **T3** Intercepts at every level are free.
- **T4** $J_d\to\infty$, $D$ fixed, $S_{W,d}/N_d\to\Sigma_{W,d}\succ0$; $\pi_d$ = share of the c training rows (cells with ≥ 3 training fields) in $d$ (M1).

### 5.2 What is proved (no slope assumption)
Let $S_{\lt G}=\sum_{\ell\text{ finer than }G}S_\ell$ (contains $S_W$) and $S_{\ge G}=S-S_{\lt G}$, for $G$ in chain (ii).

**Proposition 5.1 (what each head estimates; exact).** (i) c: $b_c=S_W^{-1}\sum_dS_{W,d}b_{W,d}\to(\sum\pi_d\Sigma_{W,d})^{-1}\sum\pi_d\Sigma_{W,d}\beta_d$. (ii) Tonnes: $b_T=S^{-1}\sum_\ell S^{xy}_\ell=\beta+S^{-1}(a_V+a_D)+$ noise (common $\beta$). (iii) Two-sided centring at $G$: $b_G=S_{\lt G}^{-1}S^{xy}_{\lt G}=\beta+S_{\lt G}^{-1}\sum_{W\ne\ell\lt G}a_\ell+$ noise. (iv) $y$-only centring at $G$: $b_{G,y}=S^{-1}S^{xy}_{\lt G}=S^{-1}S_{\lt G}b_G$ (d0: $G$ = data set; c0: $G$ = cell). (v) z: $b_z=S^{-1}\sum_d\mathrm{sd}_d^{-1}(S^{xy}_{W,d}+S^{xy}_{V,d})$; with one common sd, $\mathrm{sd}\cdot b_z=b_{d0}$; unequal $\mathrm{sd}_d$ rotate $\beta$ unless the $S_{W,d}$ are proportional.
*Proof.* Centring removes $P_Gy$ (and $P_GX$); projections finer than $G$ act inside $G$-groups, so Lemma 3.2 and Prop. 3.8 apply group by group. For (v), $P_Dz=0$ and $Q_\ell z=\mathrm{sd}_d^{-1}Q_\ell y$ on the rows of $d$. $\blacksquare$

**Proposition 5.2 (invariance to intercepts; exact).** A head trained on $y$ centred at $G$ (two-sided or $y$-only) is unchanged by every intercept at level $G$ or coarser, whatever its relation to $\bar x$; c by all intercepts; tonnes by none. *Proof:* such an intercept lies in $\mathrm{col}(P_G)$. $\blacksquare$
This is the only transfer result without a slope assumption. **It does not show that within relations transfer better.**

### 5.3 What is conditional
**Proposition 5.3.** Under T1–T4, $b_c\to M\beta$, $M=(\sum\pi_d\Sigma_{W,d})^{-1}\sum\pi_dc_d\Sigma_{W,d}$. $M\beta\parallel\beta$ iff $\beta$ is an eigenvector of $M$.[^m1] Sufficient: T2s, or T2 with proportional $\Sigma_{W,d}$. Under T2 alone the limit is rotated. Kantorovich's bound $\cos(M\beta,\beta)\ge2\sqrt{c_{\min}c_{\max}}/(c_{\min}+c_{\max})$ holds in the pooled metric $\sum\pi_d\Sigma_{W,d}$ (where $M$ is self-adjoint with eigenvalues in $[c_{\min},c_{\max}]$), not in $\Sigma_t$.

**Corollary 5.4 (the ordering is conditional).** Under T2s (or T2 with proportional $\Sigma_{W,d}$) the c limit reaches $\cos_t=1$; it then beats tonnes iff $(B_T)_\perp\ne0$. Nothing orders z against tonnes ($b_T-\mathrm{sd}\cdot b_z=S^{-1}S^{xy}_D$). In finite samples c can lose through variance, Ridge rotation and the penalty choice.

**Lemma 5.5 (why the denominator hardly matters).** Let $G_S=S^{-1/2}S_{\ge G}S^{-1/2}$, eigenvalues in $[0,\lambda_{\max}]$, $\lambda_{\max}\lt1$. Then $b_{G,y}=(I-S^{-1}S_{\ge G})b_G$; it is parallel to $b_G$ iff $b_G$ is an eigenvector of $S^{-1}S_{\ge G}$; and in the $S$ inner product
$$\sin^2\angle(b_{G,y},b_G)\le\frac{\lambda_{\max}}{(1-\lambda_{\max})^2}\cdot\frac{b_G^\top S_{\ge G}b_G}{b_G^\top Sb_G}.$$
*Proof.* With $u=S^{1/2}b_G$, $S^{1/2}b_{G,y}=(I-G_S)u$; its part orthogonal to $u$ has norm $\le\lVert G_Su\rVert\le\sqrt{\lambda_{\max}u^\top G_Su}$, and $\lVert(I-G_S)u\rVert\ge(1-\lambda_{\max})\lVert u\rVert$. $\blacksquare$
*Reading.* "$y$ minus the group mean" keeps the direction of the two-sided head when the fitted index varies little between groups (the case for $G$ = data set, where $\mathrm{rank}\,S_D\lt p$), or when $S_{\lt G}\approx\omega S$ (possible for $G$ = cell).[^m12] So **deleting $S^{xy}_{\ge G}$ from the numerator is the active step** (M12). The angle is in the training metric, not $\Sigma_t$: a guide, not a proof.

### 5.4 What the data support (country setting, pooled over 9 data sets)

Pooled $\rho_{\rm in}$ (`13_centring_scale/pooled.csv`):

| | T | ct | ds | d0 | z | rg | rs | c0 | c | box |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.173 | 0.195 | 0.207 | 0.211 | 0.213 | 0.226 | 0.227 | 0.223 | 0.229 | 0.194 |
| M | 0.103 | 0.137 | 0.146 | 0.145 | 0.151 | 0.148 | 0.177 | 0.184 | 0.173 | 0.130 |
| GL | 0.185 | 0.204 | 0.211 | 0.215 | 0.211 | 0.234 | 0.243 | 0.252 | 0.253 | 0.182 |

1. **Coarse-level removal does the work.** Every level except the box beats tonnes (intervals above 0); 0 Holm-clear losses (E14, E15).
2. **Region-season ≈ cell.** rs − c: −0.003, +0.004, −0.010 (p .41, .55, .061), 0 Holm-clear losses; 96/105/86 % of c's gain (E16). For M, region → region-season adds +0.029 (p .004): calendar months need the season out.
3. **ds ≈ d0 ≈ z** (gaps ≤ 0.006; E17). z gains neither by scaling $y$ nor by raw X, but by deleting $S^{xy}_D$ from the numerator (Lemma 5.5).
4. **c0 ≈ c** (E18). This refutes "clipping or imputation explains c's advantage" (M11); likely because cloud gaps are scene-level, so constant in a cell.
5. **Not monotone per data set.** 0 of 9 rise at every step (E19). Holm-clear wins over tonnes: c 3, 1, 5; z 5, 4, 5; rs 4, 1, 5 (E15). c − z is clear for A1 and GL, not M (p .17).
6. **OLS level slopes (A1).** Target $\rho_{\rm in}$: within 0.229, pooled 0.173, between 0.166 (E22). Tonnes transfers like the between slope.
7. **The box is finer than the cell and loses** (E20). *Descriptive:* $y$ has 8 % of its variance between countries, X 22–32 % (E21).

**Three mechanisms.**

| Route | Claim | Status |
|---|---|---|
| 1. Numerator | Coarse cross products $S^{xy}_{\ge G}$ do not follow the within relation; deleting them removes their pull. | Supported (items 1–4, 6) |
| 2. Preprocessing | Clipping and median imputation on raw X hurt tonnes abroad. | Refuted as an explanation (c0 ≈ c); caveat only |
| 3. Penalty choice (M13) | Tonnes tunes its penalty by MSE on folds that mix data sets, rewarding levels that do not transfer. | Untested (§10, test 1) |

**Restated hypothesis $H_{\rm RS}$.** What transfers is **the slope net of region-season and coarser levels**. It is not shown that the village scale is needed.

### 5.5 Home versus abroad
In-country $a_D=0$. $I_d$ is defined in S4, on the same fields and $y$ in both settings.
- *Theory.* Under T2s, the country-setting tonnes slope carries the extra $S^{-1}a_D$ while c is unbiased in both settings, which suggests $I_d>0$. Under T2 alone, the country-setting c head estimates the rotated $M\beta$, so the sign of $I_d$ depends on $\lVert(B_T)_\perp\rVert$ against the rotation (M2). The country c head does not always have more data: with Kenya out the pool has about 9.3k fields plus Burundi and Uganda; in-country Kenya trains on about 11.5k.
- *Data.* Pooled $I_d>0$ for all inputs; home gains of c ≈ 0 (E23, E24). Holm-clear per data set in only 3, 2, 1 of 9 (E25). **Kenya Mc reverses** (E26): +0.041 at home, −0.014 abroad. So T2 fails for calendar-month features in Kenya; state invariance per input.
- *In-country* contextual effects exist (E9), yet home gains are ≈ 0: mostly the bias acts on scale ($g_T\lt g_c$ in 8 of 9; E29). Not always: c wins are Holm-clear for Kenya GL, Kenya M and Lacuna GL (E27), where the tonnes direction is clearly off.[^m7] Parallelism is untested. "Tonnes beats c in Malawi 2023" is not shown (E28).
- *Shift curve (piece 19, written by another session; numbers checked here).* The same fields, the same re-draws and heads fitted exactly as in 06, on four splits. The lift of c over tonnes is **flat inside a data set**: ≈ 0 for unseen villages and for unseen regions (all intervals include 0; E39). It **jumps only when the training pool crosses data sets or countries**: +0.056, +0.070, +0.068 (E39). z behaves the same, with smaller jumps (E40). This is what §3 predicts: in-country there is no $S_D$ term, so there is little to remove. The prediction that the lift "opens up" on unseen regions fails. Do not report a 4-step linear trend as a distance curve: the country step alone drives it. On the random split (a diagnostic, too easy on purpose) c also gains +0.02 to +0.04 (E41). **This is mostly a scoring artefact:** in a random split the fields of one cell sit in different folds, so they are predicted by different fold models; the pooled $\rho_{\rm in}$ is not invariant to fold-specific level and scale (Prop. 4.2(iii), m7). A tonnes head carries a fold-specific level and suffers; a centred head has almost none. Do not interpret E41; score per fold or remove fold levels before any claim (an outside run that scored symmetrically found +0.005 for GL).
- *Magnitudes.* LOCO calibration slopes of c heads run from 0.44 to 3.6 (E30); within slopes are heterogeneous (E31). So T2s is rejected **for slopes on observed $x$**; unequal input reliabilities give the same pattern (§6), so T2s may hold for true $x$ (m12). Kenya is 62–70 % of every pool that contains it, so the pooled c slope is close to Kenya's.

### 5.6 What is not shown
- **That within relations are more invariant than between relations** (E31–E33: cosine p 0.28; Q/df 4.18 vs 5.04; I² lower within for 5 of 10). These cosines are Euclidean on collinear indices, pulled toward 0 by noise, and the wrong metric for ranks. Needed: a rank-1 test and $\Sigma_t$-metric cosines (§10, test 4).
- Piece 12's within→within vs between→within test cannot separate invariance from matching the training target to the score; a between→between test is needed.

---

## 6. Measurement error

**Assumption E1.** $x=x^\ast+u$, $u$ field-level, mean 0, covariance $\Sigma_u$, independent of everything and across fields; likewise $y=y^\ast+e$. A part of $u$ common to a cell is a level, removed by centring. $\Sigma^\ast_W,\Sigma^\ast_B$: within and between covariance of $x^\ast$; $\lambda_W,\lambda_B$: within and between reliability.

**Proposition 6.1 (Griliches–Hausman direction; m6).** Observed within covariance: $\Sigma^\ast_W+\Sigma_u$; observed means of $n$ fields: $\Sigma^\ast_B+(\Sigma^\ast_W+\Sigma_u)/n$. Scalar: $\mathrm{NSR}_W=\mathrm{NSR}_T/(1-s^\ast_x)$, so $\lambda_W\lt\lambda_T$ and $\lambda_W\lt\lambda_B$. Limits:
$$b_W\to\Gamma_W\beta,\ \Gamma_W=(\Sigma^\ast_W+\Sigma_u)^{-1}\Sigma^\ast_W;\qquad b_V\to\big(\Sigma^\ast_B+\tfrac{\Sigma^\ast_W+\Sigma_u}{n}\big)^{-1}\big(\Sigma^\ast_B(\beta+\delta_V)+\tfrac{\Sigma^\ast_W\beta}{n}\big).$$
With 3–8 fields per cell the $\Sigma^\ast_W\beta/n$ term pulls $b_V$ toward $\beta$ (Lüdtke et al. 2008). *Proof:* $u$ is all within and averages out at rate $1/n$. $\blacksquare$

**Proposition 6.2 (ceiling).** $\rho_W(b)^2\le R^2_{\ast,\rm true}\cdot\mathrm{rel}_W(y)\cdot\frac{\beta^\top\Sigma^\ast_W(\Sigma^\ast_W+\Sigma_u)^{-1}\Sigma^\ast_W\beta}{\beta^\top\Sigma^\ast_W\beta}$, with equality at $b\propto\Gamma_W\beta$ (Cauchy–Schwarz in the $\Sigma^\ast_W+\Sigma_u$ inner product).

**Corollary 6.3 (input noise and the inside score; corrects M3).** (a) If training and target share $\Sigma^\ast_W$ and $\Sigma_u$, the target's within BLP on observed $x$ is $\Gamma_W\beta$, and c estimates exactly that: only the ceiling is lost. (b) Tonnes mixes $\Gamma_W\beta$ with the less attenuated between slope; in general these differ in direction (they agree if, e.g., $\Sigma^\ast_B,\Sigma^\ast_W,\Sigma_u$ are proportional), so tonnes is misaligned and too wide in cells ($g_T\lt1$). (c) If $\Sigma_u$ differs between data sets (points vs polygons, field size), invariance on observed $x$ fails; scalar $g_t\approx\lambda_{W,t}/\bar\lambda_{W,\rm train}$.
**Safe wording:** input noise lowers every head's ceiling; for $\rho_{\rm in}$ and $R^2_{\rm in}$ it does not favour tonnes, and with non-isotropic shared noise it favours c; it favours tonnes only for levels ($R^2_{\rm b}$).

**Proposition 6.4 (three signatures; scalar, in-country).** With $b_T=\omega b_W+(1-\omega)b_B$, $\omega=S_W/S$, $g_T=b^{\rm BLP}_W/b_T$: (a) label noise leaves $g_T$ unchanged (it lowers $r_W$ only); (b) input noise gives $g_T=\lambda_W/(\omega\lambda_W+(1-\omega)\lambda_B)\le1$; (c) context $\delta$ gives $g_T=\beta/(\beta+(1-\omega)\delta)$, $\lt1$ iff $\delta$ has the sign of $\beta$. So $g_T\lt1$ argues against "label noise only" but cannot separate (b) from (c). $1/g_T$ is pooled/within, not between/within (M5); the heuristic between/within is $(1/g_T-\omega)/(1-\omega)$.

**Remark 6.5 (non-classical errors; m15).** A footprint larger than the field (mixed pixels) smooths $x$; the error then correlates negatively with $\tilde x^\ast$ (Berkson-like) and across neighbours, and the formulas above fail. Intercropping (Kenya 67 %) is a further non-classical error in $x$.

### 6.6 Kenya vs Malawi 2023: a hypothesis, not a finding
*Facts* (E4, E9, E34–E36): similar $s$ (0.389 vs 0.381), within sd of $y$ (1.42 vs 1.37 t/ha) and within share of A1 variance (0.65 vs 0.56). Different own-slope within $R^2$ of A1 (0.010 vs 0.215): for A1 Kenya's problem is the ceiling, not alignment ($(2\sin(\pi\cdot0.099/6))^2\approx0.011$). Noise amplification is **not** equal (1.44 vs 1.27; M4). Kenya's in-country $g_T=0.24$–0.36 means pooled/within 2.8–4.2 (heuristic between/within 6–10); Malawi 2023 has "no detected gap". "Kenya is not a transfer failure" holds **for A1 and GL only** (M6).

*Reading.* Kenya's low inside skill fits noisy field-level inputs, or village factors that green a whole village without ordering its fields. But the causes are confounded: Kenya has GPS points (1 pixel) and 67 % intercropping; Malawi 2023 has polygons (median 58 pixels) and none. Only Malawi 2022 and 2023 are polygons, from one source (FAO/NASA Harvest). With 9 data sets, the correlations with pixels (0.64) and polygon share (0.62) miss the 0.68 needed for p < 0.05. Crop-cut reliability exists only for Malawi 2023 and Zimbabwe 2024. **Status: hypothesis** (§10, test 7).

---

## 7. Local calibration with $k$ cuts

*Setting.* A target cell has $n_v\ge k+2$ fields; $k$ are cut at random (set $C$). $y_i=\mu_v+w_i$, $p_i=m_v+q_i$, $r_i=w_i-q_i$, $\ell_v=\mu_v-m_v$; $\sigma_r^2=\sigma_w^2(1-R^2_W(p))$; $\tau^2=E\ell_v^2$. **L1:** fields in a cell are exchangeable; $\ell_v$ is independent of $(w,q)$.

**Proposition 7.1 (exact MSE, field not cut).** Baseline $\bar y_C$: $\sigma_w^2(1+1/k)$. Zero-shot $p_i$: $\tau^2+\sigma_r^2$. Shifted $p_i+\overline{(y-p)}_C$: $\sigma_r^2(1+1/k)$. Shrunk $p_i+\phi\overline{(y-p)}_C$, known $\phi$: $(1-\phi)^2\tau^2+\sigma_r^2(1+\phi^2/k)$, best at $\phi_k=\tau^2/(\tau^2+\sigma_r^2/k)$.
*Proof.* The errors are $w_i-\bar w_C$, $\ell_v+r_i$, $r_i-\bar r_C$, $(1-\phi)\ell_v+r_i-\phi\bar r_C$ ($i\notin C$). $\blacksquare$

**Corollary 7.2 (ratio law).** $\mathrm{RMSE}_S/\mathrm{RMSE}_B=\sqrt{1-R^2_W(p)}$ for every $k$. Shifted beats baseline iff $R^2_W>0$ ($g>1/2$ when $r_W>0$): the scale-sensitive $R^2_{\rm in}$ decides, not the rank. Both RMSEs scale as $\sqrt{1+1/k}$; shifted beats zero-shot iff $k\tau^2>\sigma_r^2$. An additive offset cannot change $\rho_{\rm in}$; with $k\ge2$ the scale can be refitted too (oracle ratio $\sqrt{1-r_W^2}$).

*Data* (GLc shifted/baseline, `09_use/kshot.csv`; predicted $\sqrt{1-R^2_{\rm in}}$ of the country GLc head, computed by the draft):

| | Lacuna | Zambia | MWI22 | MWI20 | Kenya | Tanzania | Rwanda | ZWE24 | MWI23 |
|---|---|---|---|---|---|---|---|---|---|
| $k=1$ | 0.938 | 0.950 | 0.956 | 0.957 | 1.003 | 0.991 | 0.998 | 0.975 | 0.953 |
| $k=2$–5 | .940–.942 | .938–.945 | .955–.957 | .959–.962 | 1.003 | .995–1.001 | .992–.996 | .961–.962 | .959–.961 |
| predicted | 0.939 | 0.948 | 0.952 | 0.963 | 1.004 | 0.998 | 0.990 | 0.971 | 0.958 |

At larger $k$ fewer cells qualify while the prediction uses all cells, so the gap grows (Zambia $k=10$: 0.928 on 22 cells). Sign check: tonnes A1 in Kenya has $\rho_{\rm in}=0.077>0$ but $g\approx0.20$, so $R^2_{\rm in}\approx-0.081$: predicted 1.040, observed 1.035–1.039 (E38).

**Remark 7.3 (EBLUP; m9).** The shrunk arm is the unit-level EBLUP of Battese, Harter & Fuller (1988); Fay & Herriot (1979) is the area-level analogue. For a c head $m_v\approx0$, so the prior level must come from a **level model** (tonnes, z or place), with $\tau^2$ = **that model's level-error variance** and $\sigma_r^2$ = the within residual variance after the within model. Then L1's independence must be checked (both models use the same inputs). With $\phi$ estimated, "$\le\min(\mathrm{MSE}_Z,\mathrm{MSE}_S)$" is not guaranteed.

---

## 8. Links to other fields

Every citation here is in §12 with its check level. Abstract only: Mundlak, Hausman, Maddala, Lüdtke, Arjovsky, Rosenfeld, Sagawa, Fay & Herriot, Battese–Harter–Fuller.

- **Fixed effects.** c is the within (cell fixed-effect) estimator, fitted by Ridge (Prop. 3.9). Mundlak's "individual" is our cell, his "time period" our field.
- **Mundlak (1978).** Adding $\bar x_v$ makes the $x$ coefficient the within estimator and the $\bar x_v$ coefficient the contextual effect $b_B-b_W$ (Prop. 3.7).
- **Hausman (1978).** Contrasts an efficient and a consistent estimator; in panels, a Wald test of the within−between gap. We use the cluster-robust form (Remark 3.10).
- **Maddala (1971).** $(W+\theta B)^{-1}(W_{xy}+\theta B_{xy})$: $\theta=1$ pooled OLS, $\theta=0$ within; two levels (Prop. 3.3 is the three-level algebra).
- **Bell & Jones (2015).** The within-between RE model $y=b_0+b_1(x-\bar x_j)+b_4\bar x_j$ separates the two effects; a plain RE slope mixes them. **Lüdtke et al. (2008):** small-group means are unreliable, which biases contextual effects.
- **Ecological fallacy (Robinson 1950).** Group and individual correlations can differ greatly (.946 across 9 divisions vs .203 for individuals in his data). Cor. 2.5 is his eq. (1). We see the mild form: same sign, steeper between slope.
- **Anchor regression (Rothenhäusler et al. 2021).** $b^\gamma=\arg\min E[((I-P_A)(Y-Xb))^2]+\gamma E[(P_A(Y-Xb))^2]$: $\gamma=1$ OLS, $\gamma=0$ partialling out, $\gamma\to\infty$ IV (if unique). With cell dummies, $b^\gamma=(S_W+\gamma S_B)^{-1}(S^{xy}_W+\gamma S^{xy}_B)$: c is $\gamma=0$, tonnes $\gamma=1$, RE-GLS $\gamma=\theta$. *Limits (m8):* Theorem 1 covers shifts $vv^\top\preceq\gamma M\,E[AA^\top]M^\top$ of the training anchor, so $\gamma=0$ gives **the weakest guarantee** (the set $\lbrace0\rbrace$). **New villages and countries are new anchor levels**, outside Theorem 1. $\gamma\to\infty$ (2SLS on $J$ small-cell dummies) has no IV meaning here. The $\gamma=0$ loss is the within MSE, not $\rho_{\rm in}$.
- **IRM (Arjovsky et al. 2019).** Seeks a predictor optimal in every environment via a cross-environment penalty. **The c head is not IRM:** no such penalty; it removes intercepts by a fixed transform. Linear IRM often fails (Rosenfeld, Ravikumar & Risteski 2021).
- **Group DRO (Sagawa et al. 2020).** Worst-group loss: a baseline for levels, not ranking. A worst-country c head is untested.
- **Small-area estimation.** Battese, Harter & Fuller (1988), unit level with satellite covariates; Fay & Herriot (1979), area level (§7).
- **Measurement error.** Griliches & Hausman (1986): the within transform can worsen measurement-error bias.
- **Precedent and novelty.** Chi et al. (2022): labels standardised within each country, scored LOCO (the country analogue of z). Adjei (2026): negative LOCO $R^2$ for yield in sub-Saharan Africa; country normalisation proposed, not tested. Aiken, Rolf & Blumenstock (2023): within-group rank skill below national skill, fixed post hoc. Safe claim: "to our knowledge, the first systematic test of within-village targets for cross-country transfer of field-level yield ranking, with a formal link to Mundlak/Maddala and anchor regression." Never "first to". Say that most of the gain comes from removing coarse levels.

---

## 9. Evidence table

Under `C:\Dev\DSC291DSSD\results\`: `04` = `04_ladder`, `06` = `06_targets`, `09` = `09_use`, `12` = `12_within_between`, `13` = `13_centring_scale`, `19_shift_curve` (by another session). Triples are A1, M, GL. "Draft" = computed by the draft from that file, checked by the referee, not recomputed.

| # | Claim | Number [95 % interval] | File (rows): columns |
|---|---|---|---|
| E1 | Lemma 2.2 identity | max error $4\times10^{-16}$, 72 pairs | `06/predictions.parquet`: y, p, cell (draft) |
| E2 | shuffle law | 9 of 9 inside the re-draw interval; MWI23 0.244 [0.154, 0.350] vs 0.211 | `04/metrics.csv` (shuffled, S1+): s, s_low, s_high, n_cells, n_fields |
| E3 | $s$ above ICC | ICC 0.31, 0.21, 0.17, 0.46 vs $s$ 0.389, 0.381, 0.201, 0.680 (KEN, MWI23, MWI20, ZWE24) | `04/metrics.csv` (new, S1+): s, n_cells, n_fields |
| E4 | noise factor | 1.44 (KEN), 1.27 (MWI23) | same |
| E5 | three-level identity | $1.9\times10^{-12}$; per data set $\le1.3\times10^{-13}$ | `12/e2_identity.csv`: multi_largest_gap |
| E6 | $y$ variance, 11-set pool | W 0.495, V 0.367, D 0.138 | `12/e2_pool_levels.csv`: y_share_W/V/D |
| E7 | within part of A1 slopes | 4–28 % | same: part_W, slope_pooled |
| E8 | contextual effects > 0 | 10 of 10; V−W 0.10–0.42, D−W 0.36–2.98 t/ha per SD | same: contextual_V_minus_W, contextual_D_minus_W |
| E9 | within ≠ between in-country | 8 of 9 (H 24–169, 10 df); MWI23 p 0.385 | `12/e2_hausman.csv` (between): h, df, p |
| E10 | Ridge ≈ OLS (A1) | 0.2290 vs 0.2287; 0.1727 vs 0.1726 | `13/pooled.csv`: mean; `12/e2_transfer_pooled.csv`: rank_within, rank_pooled |
| E11 | z ≡ T in-country | max gap 0.0044, 27 pairs | `06/families.csv` (village, z): difference |
| E12 | Gaussian rank link | mean gap 0.014, max 0.041, 162 cases | `12/e1_pearson_rank.csv`: rank_inside, rank_from_pearson |
| E13 | stack scale loss | 0.047 MWI23, 0.019 MWI22, 0.007 RWA, 0.006 KEN | `04/metrics.csv` (new, S1+): rank_inside, r2_inside |
| E14 | c − tonnes, LOCO | +0.056 [0.038, 0.076], +0.070 [0.031, 0.108], +0.068 [0.047, 0.090] | `13/pooled.csv` (against tonnes): mean, low, high |
| E15 | Holm wins / losses | c 3, 1, 5; z 5, 4, 5; rs 4, 1, 5; 0 losses | `13/summary.csv`: vs_tonnes_clear_wins, vs_tonnes_clear_losses |
| E16 | rs ≈ c | −0.003 [−0.008, 0.004], +0.004 (p .55), −0.010 (p .061); 96, 105, 86 % | `13/pooled.csv` (against c; rank): mean, low, high, p |
| E17 | ds ≈ d0 ≈ z | ds − d0 −0.0035, +0.0015, −0.004; d0 − z −0.002, −0.006, +0.004 | `13/pooled.csv` (side): mean, low, high, p |
| E18 | c0 ≈ c | +0.006 [0.0003, 0.012], −0.010 [−0.028, 0.008], +0.001 [−0.007, 0.008] | `13/pooled.csv` (side): mean, low, high |
| E19 | rises at every step | 0 of 9 | `13/ladder.csv`: data_sets_with_every_step_up |
| E20 | box finer, loses | 9,146 boxes vs 3,624 cells, median 2; rs → box −0.033 [−0.054, −0.013], −0.047, −0.061 | `13/variance.csv`: groups, median_fields_per_group; `13/pooled.csv` (ladder step) |
| E21 | between countries | $y$ 8 %; X 26, 32, 22 % | `13/variance.csv` (all, country): y_share_left, *_share_left_mean |
| E22 | OLS within vs between | 0.229 / 0.166 / 0.173; +0.063 [0.043, 0.084]; 4 of 9 Holm; 54 of 72 | `12/e2_transfer_pooled.csv`, `e2_transfer.csv`, `e2_transfer_pairs.csv`: rank_*, within_minus_between* |
| E23 | pooled $I_d$ | 0.056 [0.032, 0.080], 0.065 [0.018, 0.112], 0.058 [0.029, 0.082] | `12/e1_pooled.csv` (interaction, c): mean, mean_low, mean_high |
| E24 | home gain of c | 0.000 [−0.015, 0.016], 0.005 [−0.029, 0.032], 0.011 [−0.011, 0.035] | same (gain_village) |
| E25 | $I_d$ Holm-clear | 3, 2, 1 of 9 | `12/e1_interaction.csv`: interaction, interaction_p_holm |
| E26 | Kenya Mc reversal | −0.054 [−0.084, −0.027], Holm 0.009 | same (kenya_oaf, M, c) |
| E27 | in-country c wins | KEN GL +0.032 [0.015, 0.051]; KEN M +0.041 [0.023, 0.060]; Lacuna GL +0.059 [0.037, 0.084] | `06/families.csv` (village): difference, low, high, p_holm |
| E28 | MWI23 tonnes vs c | p 0.13, 0.77, 0.20; Holm 1.0 | same: p, p_holm |
| E29 | $g_T\lt g_c$ in-country | 8 of 9 (not MWI23) | `06/predictions.parquet` (village): y, p, cell (draft) |
| E30 | LOCO $g$ of c heads | 0.44 (KEN) to 3.6 (MWI22) | `06/predictions.parquet` (country): y, p, cell (draft) |
| E31 | within slopes heterogeneous | Q/df 4.18 within, 5.04 between, 6.60 pooled (80 df, p ≈ 0) | `12/e2_multivariate.csv`: q_over_df_t_ha, q_p_t_ha |
| E32 | cosines | within 0.209 [0.079, 0.296], between 0.068 [−0.034, 0.248]; diff. p 0.28 | same: mean_cosine, _low, _high, _p |
| E33 | I² lower within | 5 of 10 features | `12/e2_heterogeneity.csv` (t_ha, single): i2 |
| E34 | Kenya vs MWI23 facts | §6.6 | `12/e3_data_sets.csv`: s, sd_y_within, w_x_mean, fit_r2_within, polygon_share, pixels_median, intercropped_share |
| E35 | correlations, 9 sets | pixels 0.64, polygon 0.62 | `12/e3_rank_correlations.csv`: spearman |
| E36 | Kenya, abroad vs home | A1c 0.093 vs 0.099; GLc 0.110 vs 0.106; Mc −0.020 vs 0.102 | `12/e1_interaction.csv` (kenya_oaf): rank_country_target, rank_village_target |
| E37 | k-shot law (GLc) | $k=1$: mean gap 0.004, max 0.008 | `09/kshot.csv` (GLc, baseline): rmse |
| E38 | k-shot sign check | Kenya A1 1.035–1.039 vs 1.040 | `09/kshot.csv` (A1, baseline): rmse |
| E39 | shift curve, c lift over tonnes (A1, M, GL) | unseen village +0.000 [−0.014, +0.016], +0.005 [−0.029, +0.032], +0.011 [−0.011, +0.035]; unseen region +0.009 [−0.007, +0.027], +0.003 [−0.019, +0.025], +0.001 [−0.022, +0.022]; new country +0.056 [+0.038, +0.076], +0.070 [+0.031, +0.108], +0.068 [+0.047, +0.090], p = 0.001 | `19_shift_curve/pooled.csv` (target c): mean_lift, low, high, p |
| E40 | shift curve, z lift over tonnes | village and region within ±0.002 (intervals include 0); new country +0.040 [+0.028, +0.053], +0.048 [+0.029, +0.066], +0.026 [+0.014, +0.040] | `19_shift_curve/pooled.csv` (target z) |
| E41 | random split (diagnostic), c lift - **artefact, do not interpret** (cells span folds; see §5.5) | +0.022, +0.038, +0.031 | `19_shift_curve/pooled.csv` (target c, step random) |

---

## 10. Open tests, ranked by value

Expected signs are under $H_{\rm RS}$. Tests 14–18 in [`TRANSFER_PRINCIPLE.md`](TRANSFER_PRINCIPLE.md) may cover some; results belong there.

1. **Penalty-choice arm (M13)**, the one untested rival mechanism. Tonnes with the penalty chosen by inner leave-one-data-set-out MSE ($T_{\rm LODO}$) or by inner within MSE. Quantity: $\rho_{\rm in}(T_{\rm LODO})-\rho_{\rm in}(T)$. *Expected* ≈ 0, with c − $T_{\rm LODO}$ still near 0.056 / 0.070 / 0.068.
2. **Label-free misalignment.** $\psi_t=1-\cos_t(b_T,b_{\rm rs})$ (signed; see the caution after Prop. 4.4), $\Sigma_t$ from target inputs only. *Expected:* Spearman($\psi_t$, $\rho_{\rm in}(\mathrm{rs})-\rho_{\rm in}(T)$) over 27 cases $>0$.
3. **Planted shift.** Add $h_d=c(\bar x_d-\bar x)^\top u$ to training $y$, then $h_v=c(\bar x_v-\bar x_r)^\top u$. *Expected:* with $h_d$, all heads centred at data set or finer are exactly unchanged and $\Delta\rho_{\rm in}(T)\lt0$, growing with $c$; with $h_v$, only c and c0 are unchanged.
4. **Invariance.** (a) Between→between: $\rho_{\rm in,t}(b_{W,d})/\rho_{\rm in,t}(b_{W,t})$ against the same ratio for between slopes ranking cell means; *expected if within is more invariant:* higher within. (b) Rank-1 test $Q_1=\min_{\beta,c_d}\sum_d(b_d-c_d\beta)^\top\hat V_d^{-1}(b_d-c_d\beta)$ on $(D-1)(p-1)$ df; *expected under T2:* $Q_1/\mathrm{df}\approx1$ within, larger between. (c) $\Sigma_t$-metric cosines (within correlation of $b_d^\top x$ and $b_t^\top x$ on target fields); *expected* higher within.
5. **Generalized eigenvalues** of $(S_D,S)$, $(S_{\ge R},S)$, $(S_W,S)$ per pool, with $b^\top S_{\ge G}b/b^\top Sb$ for $b_{\rm ds}$, $b_c$. *Expected* (Lemma 5.5): small for $b_{\rm ds}$; $(S_W,S)$ eigenvalues clustered along $b_c$.
6. **Pool without Kenya.** $g_t$, $\rho_{\rm in,t}$ of c heads for the other 8. *Expected (T2, proportional $\Sigma_{W,d}$):* $g_t\to1$, $\Delta\rho_{\rm in}\approx0$.
7. **Jitter and pair slope** (§6.6). (a) Shift polygon footprints 10/20/30 m: *expected* $\rho_{\rm in}(e)/\rho_{\rm in}(0)\approx\sqrt{\lambda_W(e)/\lambda_W(0)}$, falling (not for points; m15). (b) Slope $b(h)$ of $y_i-y_j$ on $x_i-x_j$ for pairs in a cell at distance $h$: noise gives a low flat $b(h)$; context gives $b(h)$ falling toward the within slope as $h\to0$.
8. **One-column test** (country setting; village setting per fold, m7). *Expected:* $\lvert\rho_{\rm in}(c)-\rho_{\rm in}(T)\rvert\approx0$ unless a sign flips.
9. **k-shot arms.** g-rescaled shifted: *expected* between the shifted ratio and $\sqrt{1-r_W^2}$. Shrunk with a level-model prior: *expected* near $\min(\mathrm{RMSE}_Z,\mathrm{RMSE}_S)$.
10. **Three-level $R^2$ split** of pooled LOCO predictions (Cor. 2.6). *Expected:* tonnes draws most $R^2$ from the coarse level; c none.

---

## 11. What the math does not show

- **Causality.** $\beta$ is a predictive within-cell slope, not an intervention effect.
- **Transfer of slopes.** Proved: invariance to intercepts (Prop. 5.2). Not proved: that slopes transfer; that rests on T2 or stronger, and T2 fails for M in Kenya.
- **Few countries.** $a_D$, $S^{xy}_D$ are sums over at most 10 data sets. The 9 Holm tests are not 9 independent countries (Malawi 3 data sets, Zimbabwe 2; Kenya 62–70 % of every pool it is in).
- **Linearity, independence, selection.** Exact results hold for linear heads on fixed features (trees only to first order). Fields in a cell are spatially dependent. c trains on cells with ≥ 3 training fields (62 % of fields in Zimbabwe 2024). The Spearman–Pearson link is exact only under normality.
- **Fold 0.** Not read or scored; folds 1–4 are exploratory. Fold 0 should test once, with frozen arms: c and rs above tonnes (pooled LOCO $\rho_{\rm in}$); rs − c ≈ 0; pooled $I_d>0$; the k-shot ratio $\sqrt{1-R^2_{\rm in}}$, flat in $k$.

### 11.1 Statements we must not write
- On $s$ and slopes: "$s$ is the ICC / the between-village share"; "the between-country slope is estimated"; "the pooled slope lies between the within and between slopes"; "village centring is consistent for the within direction under direction invariance".
- On transfer: "within-village relations are invariant / more invariant than between ones"; "the theory proves tonnes < z < c"; "z never loses to tonnes"; "c always beats z"; "the interaction is clear per data set"; "the village scale is essential"; "local within-village slopes drive the gain"; "2 km boxes are a coarser centring level".
- On mechanisms: "z helps because it rescales yields or leaves x raw"; "clipping or imputation explains c's advantage"; "in-country contextual effects are absent, small or parallel" (in general); "input noise favours tonnes heads" (inside score).
- On data sets: "Malawi 2023 has no contextual effect / pooling is efficient there / tonnes beats c there"; "noise amplification is equal in Kenya and Malawi 2023"; "GPS points, measurement error or polygons explain Kenya vs Malawi 2023"; "Kenya is not a transfer failure" without "for A1 and GL".
- On theory links: "pooled OLS is the efficient (RE) estimator"; "Hausman shows tonnes is efficient"; "the c head is BLUE"; "anchor regression guarantees the c head's robustness"; "the c head is IRM"; "$\gamma\to\infty$ is causal"; "first to …".

---

## 12. References

Check, as in `lit.md` (29 Nov 2026): **F** full text, **S** scanned pages, **A** abstract or metadata only, **M** memory, **N** not in `lit.md` (from referee or draft; verify before citing).

- Adjei, Y.O. (2026). Do Foundation Model Embeddings Improve Cross-Country Crop Yield Generalisation? A Leave-One-Country-Out Evaluation in Sub-Saharan Africa. arXiv:2605.08113. **F**
- Aiken, E., Rolf, E., Blumenstock, J. (2023). Fairness and representation in satellite-based poverty maps. IJCAI 2023; arXiv:2305.01783. **F**
- Arjovsky, M., Bottou, L., Gulrajani, I., Lopez-Paz, D. (2019). Invariant Risk Minimization. arXiv:1907.02893. **A**
- Battese, G.E., Harter, R.M., Fuller, W.A. (1988). An Error-Components Model for Prediction of County Crop Areas Using Survey and Satellite Data. JASA 83(401):28–36. **A**
- Bell, A., Jones, K. (2015). Explaining Fixed Effects: Random Effects Modeling of Time-Series Cross-Sectional and Panel Data. Political Science Research and Methods 3(1):133–153. **F**
- Chamberlain, G., Leamer, E.E. (1976). Matrix weighted averages and posterior bounds. JRSS-B 38(1):73–84. **N**
- Chi, G., Fang, H., Chatterjee, S., Blumenstock, J.E. (2022). Microestimates of wealth for all low- and middle-income countries. PNAS 119(3):e2113658119. **F**
- Fay, R.E., Herriot, R.A. (1979). Estimates of Income for Small Places: An Application of James-Stein Procedures to Census Data. JASA 74(366):269–277. **A**
- Griliches, Z., Hausman, J.A. (1986). Errors in Variables in Panel Data. J. Econometrics 31(1):93–118. **S**
- Hausman, J.A. (1978). Specification Tests in Econometrics. Econometrica 46(6):1251–1271. **A**
- Kruskal, W.H. (1958). Ordinal measures of association. JASA 53:814–861. **M**
- Lindskog, F., McNeil, A., Schmock, U. (2003). Kendall's tau for elliptical distributions. In *Credit Risk*, Physica, 149–156. **N**
- Lüdtke, O., et al. (2008). The multilevel latent covariate model. Psychological Methods 13(3):203–229. **A**
- Maddala, G.S. (1971). The Use of Variance Components Models in Pooling Cross Section and Time Series Data. Econometrica 39(2):341–358. **A**
- Mundlak, Y. (1978). On the Pooling of Time Series and Cross Section Data. Econometrica 46(1):69–85. **A** (key statement read in Bell & Jones)
- Pearson, K. (1907). Drapers' Company Research Memoirs, Biometric Series IV. **M**
- Robinson, W.S. (1950). Ecological Correlations and the Behavior of Individuals. American Sociological Review 15(3):351–357. **S**
- Rosenfeld, E., Ravikumar, P., Risteski, A. (2021). The Risks of Invariant Risk Minimization. ICLR 2021. **A**
- Rothenhäusler, D., Meinshausen, N., Bühlmann, P., Peters, J. (2021). Anchor regression: heterogeneous data meet causality. JRSS-B 83(2):215–246. **F**
- Sagawa, S., Koh, P.W., Hashimoto, T.B., Liang, P. (2020). Distributionally Robust Neural Networks for Group Shifts. ICLR 2020. **A**

[^m1]: Referee M1 says $M\beta\parallel\beta$ "only if" $c_d$ is constant or the $\Sigma_{W,d}$ are proportional. The exact condition is weaker: $\beta$ must be an eigenvector of $M$. A third sufficient case: $\beta$ is an eigenvector of every $\Sigma_{W,d}$ (eigenvalue $\mu_d$), so $M\beta=(\sum\pi_dc_d\mu_d/\sum\pi_d\mu_d)\beta$. The referee's practical point stands: under T2 alone, do not claim consistency for the direction.

[^m12]: Referee M12 says "if $S_D\approx\delta S$, then $b_{d0}=(1-\delta)b_{\rm ds}$ exactly". Since $\mathrm{rank}\,S_D\le9\lt p$ (180, 192 for M, GL), $S_D$ cannot be near $\delta S$ in all directions for any $\delta>0$. The exact relation is $b_{d0}=S^{-1}(S_W+S_V)b_{\rm ds}$; Lemma 5.5 gives a condition that can hold (the fitted index varies little between data sets, or $b_{\rm ds}$ is near an eigenvector of $S^{-1}S_D$). For c vs c0, $S_W\approx\omega S$ is possible since $S_B$ has full rank. The referee's check (generalized eigenvalues) is right.

[^m7]: Referee M7 reads the three Holm-clear in-country c wins as "the bias has a clear off-direction part". The data show the tonnes *direction* is off there, but c also differs in rows, X centring and Ridge geometry (Prop. 4.6, scope), so the win cannot be laid on contextual bias alone. I write "the tonnes direction is clearly off" and leave the cause open.
