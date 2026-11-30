# Mathematical foundation: why within-village relations transfer across countries

*Research note for the paper's method section. 29 Nov 2026. Source code: `C:\Dev\DSC291DSSD` (`crop/scores.py`, `crop/models.py`, `experiments/06_targets.py`, `experiments/09_use.py`). The numbers quoted come from `results/`. Numbers marked **[computed for this note]** come from short exploratory scripts I ran on open rows only (`crop.data.load_fields()`). They are diagnostics, not model scores, and they are not saved in `results/` (see §11).*

---

## 0. Summary and corrections to the lead's outline

The outline is mostly right. These are the places I correct or sharpen it, in outline order:

- **C1 (a).** The data have **four** nested levels, not three: country $c$, data set $d$ (Malawi has 3, Zimbabwe has 2), cell $v$ (village-season) and field $i$. The z-score works on data sets, so the data-set level is needed.
- **C2 (a).** $s=\mathrm{SSB}/\mathrm{SST}$ is the sample correlation ratio $\eta^2$ of a one-way ANOVA. It is *not* an ICC. When cells are small it overstates the population between-share $\tau$: $\mathbb E$-ratio $\approx \tau+(1-\tau)/m$ (Prop. 3). In Malawi 2023, $s=0.381$ but the ANOVA ICC is $\hat\tau=0.221$.
- **C3 (b).** Cross-country data have rank $\le K-1$: 6 or 7 dimensions, while the inputs have $p=10$, 180 or 192. So $b_C$ is **not identified**. Only $S_C b_C=g_C$ is. Every bias formula below therefore uses the *contextual moment* $h_C=g_C-S_C\beta_W$, which always exists.
- **C4 (c).** The exact invariances hold for one model. The scored rank pools **four folds with four different slopes**, and pooled Spearman is *not* invariant to a scale factor that differs per fold or per cell (Prop. 12). The arcsin link is exact only for Gaussian data. The pooled centred values form a scale mixture of normals, for which the Kendall version stays exact (Prop. 14).
- **C5 (c).** For the slope, **centring $x$ in cells is sufficient**: with centred inputs, raw $y$ and centred $y$ give the same OLS and Ridge slope (Prop. 6v). Centring only $y$ gives the different estimator $S^{-1}S_Wb_W$.
- **C6 (d).** The z-score does **not** remove the country level. It sets the yield side of the country and data-set levels to zero but leaves the input side in the Gram matrix. The bias becomes $-\Sigma^{-1}(\Sigma_C+\Sigma_D)\beta_W$ in place of $\Sigma^{-1}(h_C+h_D)$. So the ordering $t\le z$ is **not a theorem**: it holds iff the between-data-set slope is "worse than zero" (Prop. 17). The ordering $z\le c$ holds in the population under within-invariance. Both can fail in finite samples.
- **C7 (d).** In-country, **z equals tonnes exactly**: an affine change of the target, the same Ridge penalty, correlation 1.0 in every fold **[computed for this note]**. So "0 of 9 z wins in-country" is a theorem (Prop. 7). The small differences left (for example 0.410 vs 0.407) come only from a per-fold scale inside the pooled Spearman.
- **C8 (f).** For **ranking**, a scalar attenuation of the slope is harmless. Measurement error matters in two ways: (i) on the test side it lowers the ceiling for **every** head equally; (ii) on the training side it bends the slope direction through a non-scalar reliability matrix. "Points vs polygons" is the wrong variable: Lacuna is a point data set and has rank inside 0.33–0.40. The right variable is location accuracy relative to field size (Prop. 21).
- **C9 (g).** The shrinkage weight must use the variances of the **transferred model's errors**, not those of the yields. "Shifted" in `09_use` is the case $\lambda=1$ and "zero-shot" is $\lambda=0$. An exact finite-population result (Prop. 22) gives MSE(shifted) $=S_d^2(1+1/k)$. So MSE(shifted)/MSE(baseline) $=1-R^2_W$, which does not depend on $k$. The k-shot table agrees with this.
- **C10 (h).** The anchor path with cell dummies as the anchor is: $\gamma=0$ gives the c-head slope, $\gamma=1$ gives tonnes OLS, $\gamma\to\infty$ gives the between (IV) estimator, and $\gamma=\psi\in(0,1)$ gives random-effects GLS.
- **C11 (new).** The evaluation metric is itself a within-village metric. Part of the c-advantage is just "fit the metric's risk" ($\gamma=0$ is optimal for within risk anywhere). The claim that is specific to transfer is the **interaction**: the gain is larger across countries than inside one country. §6.5 defines this test and runs it.

---

## 1. Setting and notation

**Definition 1 (Index structure).** Fields $i=1,\dots,N$. Each field has a cell $v(i)$ (village-season), a data set $d(i)$ and a country $c(i)$. The levels nest: $v$ fixes $d$, and $d$ fixes $c$. $n_v,n_d,n_c$ are counts, $G$ is the number of cells and $K$ the number of countries. All sums run over the rows in question: the training rows of one fit, or the pooled test rows of one data set.

**Definition 2 (Level components).** For a variable $u$ (yield $y$, prediction $p$, or one input column), let $\bar u,\bar u_c,\bar u_d,\bar u_v$ be the means over the rows. Define
$$u^C_i=\bar u_{c(i)}-\bar u,\quad u^D_i=\bar u_{d(i)}-\bar u_{c(i)},\quad u^V_i=\bar u_{v(i)}-\bar u_{d(i)},\quad u^W_i=u_i-\bar u_{v(i)}.$$
Write $\tilde u:=u^W$ (centred in the cell) and $u^B:=u^C+u^D+u^V=\bar u_{v(i)}-\bar u$ (between cells). The components telescope: $u_i-\bar u=u^C_i+u^D_i+u^V_i+u^W_i$.

**Lemma 1 (Orthogonality of nested components).** For any $u,w$ and levels $L\ne L'$, $\sum_i u^L_iw^{L'}_i=0$. Hence $\sum_i(u_i-\bar u)(w_i-\bar w)=\sum_{L}\sum_i u^L_iw^L_i$.

*Proof.* Order the levels $C\succ D\succ V\succ W$ (coarse to fine) and let $L\succ L'$. The component $w^{L'}$ sums to zero inside every group of the level just above $L'$:
- $\sum_{i\in c}w^D_i=\sum_{d\subset c}n_d(\bar w_d-\bar w_c)=0$;
- $\sum_{i\in d}w^V_i=\sum_{v\subset d}n_v(\bar w_v-\bar w_d)=0$;
- $\sum_{i\in v}w^W_i=0$.

The component $u^L$ is constant on the groups of level $L$, and so on the groups just above $L'$, which are subsets of them. So $\sum_iu^L_iw^{L'}_i=\sum_g(\text{const}_g)\sum_{i\in g}w^{L'}_i=0$. The second claim follows by expanding the telescoped sums. $\square$

**Definition 3 (Inputs and cross-products).** $x_i\in\mathbb R^p$ is a head's input row after the fixed map $\varphi$ fitted on the training rows (`models.prepare`: median fill, 1–99 % clip, standardise). Each head is linear in $\varphi(x)$. Note that $\varphi$ differs between heads: a c-head's table is centred first, so it is standardised by the within-cell spread. Define
$$S_L=\sum_ix^L_ix^{L\prime}_i,\qquad g_L=\sum_ix^L_iy^L_i,\qquad S=\textstyle\sum_LS_L,\quad g=\sum_Lg_L .$$
Level slopes: $b_L$ is any solution of $S_Lb_L=g_L$. In particular $b_W=S_W^{-1}g_W$ is the within (fixed-effects) estimator, and $b_B=S_B^{-1}g_B$ with $S_B=S_C+S_D+S_V$ is the between-cell estimator, weighted by $n_v$.

**Definition 4 (Scores, as coded in `crop/scores.py`).**
- Sums of squares: $\mathrm{SST}=\sum(y-\bar y)^2$, $\mathrm{SSB}=\sum (y^B)^2$, $\mathrm{SSW}=\sum\tilde y^2$, and $s=\mathrm{SSB}/\mathrm{SST}$.
- Errors: $\mathrm{EB}=\sum_i(\bar y_{v}-\bar p_{v})^2$ and $\mathrm{EW}=\sum_i(\tilde y_i-\tilde p_i)^2$.
- Split scores: $R^2_B=1-\mathrm{EB}/\mathrm{SSB}$ (`r2_between`) and $R^2_W=1-\mathrm{EW}/\mathrm{SSW}$ (`r2_inside`), with parts $\mathrm{part}_B=(\mathrm{SSB}-\mathrm{EB})/\mathrm{SST}$ and $\mathrm{part}_W=(\mathrm{SSW}-\mathrm{EW})/\mathrm{SST}$.
- Within Pearson and within scale: $r_W=\sum\tilde y\tilde p/\sqrt{\sum\tilde y^2\sum\tilde p^2}$ and $\kappa_W=\sqrt{\sum\tilde p^2/\sum\tilde y^2}$.
- Rank inside $R_{in}$ (`rank_inside`): one Spearman correlation between $\tilde y$ and $\tilde p$ over all fields of cells with $n_v\ge3$.

The $R^2$ split uses all cells; $R_{in}$ uses only cells with 3 or more fields.

**Definition 5 (Targets of `06_targets`).** All are computed from training rows only.
- **t** (tonnes): $y_i$.
- **z**: $(y_i-\bar y_d)/\sigma_d$, with $\bar y_d$ and $\sigma_d$ the training mean and sd of data set $d$.
- **c**: $\tilde y_i$ on training cells with $\ge 3$ training fields. A c-head also uses centred inputs $\tilde x$, centred over all fields of the cell, test rows included. That is legitimate: it uses inputs, not labels.

Each head is Ridge with an unpenalised intercept. The penalty $\alpha$ is chosen on inner village folds by the MSE of *that head's* target. Settings: **country** (leave one country out, written LOCO) and **village** (inside one data set, folds 1–4, 2 km gap).

**Definition 6 (Population quantities).** Under A0 (§6), $\Sigma_L:=\mathrm{plim}\,S_L/N$ and $\gamma_L:=\mathrm{plim}\,g_L/N$, with countries and data sets fixed and cells $\to\infty$. So $\Sigma_C$ is a fixed matrix of rank $\le K-1$. Define:
- the within projection slope $\beta_W:=\Sigma_W^{-1}\gamma_W$, and per country $\beta_{W,c}$;
- for the test data set: $\Sigma^*$ (its within covariance over the fields that are scored), $\gamma^*$, $\beta^*=\Sigma^{*-1}\gamma^*$, and the linear within ceiling $R^{*2}:=\beta^{*\prime}\Sigma^*\beta^*/\mathrm{Var}(\tilde y)$;
- the inner product $\langle a,b\rangle_{\Sigma}=a'\Sigma b$ and $\cos_\Sigma(a,b)=\langle a,b\rangle_\Sigma/(\|a\|_\Sigma\|b\|_\Sigma)$.

The residual $\tilde\varepsilon:=\tilde y-\tilde x'\beta$ is uncorrelated with $\tilde x$ by construction. This needs no causal assumption.

---

## 2. The exact $R^2$ split

**Proposition 1 (Exact split).** If $\mathrm{SST}>0$, then $R^2=\mathrm{part}_B+\mathrm{part}_W$ exactly. If also $\mathrm{SSB}>0$ and $\mathrm{SSW}>0$, then $R^2=s\,R^2_B+(1-s)\,R^2_W$.

*Proof.* Write $y_i-p_i=(\bar y_v-\bar p_v)+(\tilde y_i-\tilde p_i)$. In $\sum(y_i-p_i)^2$ the cross term is $2\sum_v(\bar y_v-\bar p_v)\sum_{i\in v}(\tilde y_i-\tilde p_i)=0$, because $\tilde y$ and $\tilde p$ sum to 0 in every cell. So $\mathrm{SSE}=\mathrm{EB}+\mathrm{EW}$. By Lemma 1 (with levels $C,D,V$ merged into $B$), $\mathrm{SST}=\mathrm{SSB}+\mathrm{SSW}$. Then $R^2=1-(\mathrm{EB}+\mathrm{EW})/\mathrm{SST}=(\mathrm{SSB}-\mathrm{EB})/\mathrm{SST}+(\mathrm{SSW}-\mathrm{EW})/\mathrm{SST}$. $\square$

The same orthogonality, applied to the grand mean, gives $\mathrm{EB}=\sum_i(y^B_i-p^B_i)^2+N(\bar y-\bar p)^2$. So a global bias counts against $R^2_B$ only. No cell-level constant changes $R^2_W$.

**Corollary 1.1 (Edge cases).**
- (a) *A one-field cell* has $\tilde y_i=\tilde p_i=0$. It adds 0 to SSW and EW, $(y_i-\bar y)^2$ to SSB and $(y_i-p_i)^2$ to EB. So it counts only in the between part. Zimbabwe 2024 has 475 one-field cells among 788 **[computed for this note]**.
- (b) If $\mathrm{SSB}=0$, then $R^2_B$ is undefined (the code returns NaN), but $\mathrm{part}_B=-\mathrm{EB}/\mathrm{SST}\le0$ still counts. The "$s\cdot R^2_B$" form fails; the "parts" form holds.
- (c) If $\mathrm{SSW}=0$, then $\mathrm{part}_W=-\mathrm{EW}/\mathrm{SST}$. If all cells have one field, also $\mathrm{EW}=0$.
- (d) $R^2_B,R^2_W\in(-\infty,1]$.
- (e) The identity holds for the pooled test rows of the four folds, because each cell lies in one fold.

**Corollary 1.2 ($s$ bounds place-only models).** If $p$ is constant in every cell ($\tilde p\equiv0$), then $\mathrm{EW}=\mathrm{SSW}$, $\mathrm{part}_W=0$ and $R^2=\mathrm{part}_B\le s$. Equality holds iff $\bar p_v=\bar y_v$ for all cells.

*Testable prediction.* In `results/04_ladder/metrics.csv`, place arms that are constant in cells have `part_inside` $\approx0$. It is exactly 0 where cells nest in districts; D in Kenya has 0.0001. Also `r2` $\le$ `s` for these arms (Kenya S0+: 0.188 vs 0.389; Malawi 2023: −0.036 vs 0.381).

**Proposition 2 (Within $R^2$ from correlation and scale).** If $\mathrm{SSW}>0$ and $\sum\tilde p^2>0$:
$$R^2_W=2r_W\kappa_W-\kappa_W^2=r_W^2-(\kappa_W-r_W)^2 .$$
Hence $R^2_W\le r_W^2$, with equality iff $\kappa_W=r_W$. Also $R^2_W<0$ iff $\kappa_W>2r_W$. The between analogue is $R^2_B=2r_B\kappa_B-\kappa_B^2-N(\bar y-\bar p)^2/\mathrm{SSB}$, with field-weighted between quantities.

*Proof.* $\mathrm{EW}/\mathrm{SSW}=(\sum\tilde y^2-2\sum\tilde y\tilde p+\sum\tilde p^2)/\sum\tilde y^2=1-2r_W\kappa_W+\kappa_W^2$. The between version is the same computation on $y^B,p^B$ plus the bias term. $\square$

**Corollary 2.1 (Village-blind model).** Take $p=f(x)$ with no within skill ($r_W=0$). Then $R^2_W=-\kappa_W^2<0$: the within spread of its predictions is pure loss. This explains why tonnes heads have negative `r2_inside` while `rank_inside` is positive (Kenya A1: −0.018 vs 0.092; Tanzania M: −0.086 vs 0.030). If $r_W\approx0.09$, then Kenya A1 has $\kappa_W\approx0.25$, while the optimal value is about $0.09$.

*Testable prediction.* From `results/04_ladder/predictions.parquet`, compute $r_W$ and $\kappa_W$ per arm. Single tonnes heads in Kenya, Tanzania and Rwanda have $\kappa_W>2r_W$. The gap $r_W^2-R^2_W=(\kappa_W-r_W)^2$ measures mis-scaling, not mis-ordering.

**Proposition 3 ($s$ versus the ICC).** Take the one-way random-effects model $y_i=\mu+a_v+e_i$, with $a_v$ i.i.d. $(0,\sigma_a^2)$ and $e_i$ i.i.d. $(0,\sigma_e^2)$, and let $\tau=\sigma_a^2/(\sigma_a^2+\sigma_e^2)$. Then
$$\mathbb E[\mathrm{SSW}]=(N-G)\sigma_e^2,\qquad \mathbb E[\mathrm{SSB}]=(G-1)\sigma_e^2+\Big(N-\tfrac{\sum n_v^2}{N}\Big)\sigma_a^2 .$$
With $n_v\equiv m$ and $G\to\infty$: $\mathbb E[\mathrm{SSB}]/\mathbb E[\mathrm{SST}]\to\tau+(1-\tau)/m$.

*Proof.* $\mathbb E\sum_{i\in v}(y_i-\bar y_v)^2=(n_v-1)\sigma_e^2$. Next, $\mathbb E[\mathrm{SSB}]=\sum_vn_v\mathbb E(\bar y_v-\mu)^2-N\mathbb E(\bar y-\mu)^2=\sum_v n_v(\sigma_a^2+\sigma_e^2/n_v)-N(\sigma_a^2\sum n_v^2/N^2+\sigma_e^2/N)$, which gives the formula. In the balanced case, $N-\sum n_v^2/N=m(G-1)$. Dividing numerator and denominator by $G$ and letting $G\to\infty$ gives $(1-\tau+m\tau)/m$. $\square$

The ANOVA estimator $\hat\tau=(\mathrm{MSB}-\mathrm{MSW})/(\mathrm{MSB}+(n_0-1)\mathrm{MSW})$, with $n_0=(N-\sum n_v^2/N)/(G-1)$, corrects this bias. Values **[computed for this note, all open fields]**:

| data set | fields / cell | $s$ | $\hat\tau$ |
|---|---|---|---|
| Kenya | 8.5 | 0.389 | 0.308 |
| Malawi 2020 | 27.3 | 0.201 | 0.182 |
| Malawi 2022 | 5.4 | 0.631 | 0.552 |
| Malawi 2023 | 4.7 | 0.381 | 0.221 |
| Zimbabwe 2024 | 2.5 | 0.680 | 0.462 |
| Lacuna | 6.6 | 0.562 | 0.487 |
| Tanzania | 9.9 | 0.518 | 0.469 |
| Zambia | 6.8 | 0.390 | 0.290 |
| Rwanda | 4.0 | 0.487 | 0.321 |

The two numbers answer different questions. $s$ is the right weight for the identity: it is the share of *this sample's* SST that a cell-level predictor can reach. $\hat\tau$ is the population quantity. In Malawi 2023, about 78 % of the population yield variance lies inside cells.

*Testable prediction.* $\hat\tau<s$ in every data set, with gap $\approx(1-\hat\tau)/\bar m$. Use `results/01_data/dataset_counts.csv` for the counts and `results/04_ladder/metrics.csv` for $s$.

---

## 3. Nested decomposition and the pooled slope

**Proposition 4 (The pooled OLS slope is a matrix-weighted average of the level slopes; exact).** Let $S\succ0$. For each $L$, $g_L\in\mathrm{range}(S_L)$, so solutions $b_L$ exist. Then
$$\hat b^{(t)}=S^{-1}g=\sum_L W_Lb_L,\qquad W_L:=S^{-1}S_L,\qquad \sum_LW_L=I .$$
Each $W_L$ has real eigenvalues in $[0,1]$. The ranks are bounded: $\mathrm{rank}\,S_C\le K-1$, $\mathrm{rank}\,S_D\le\#\text{data sets}-K$, and $\mathrm{rank}\,S_V\le G-\#\text{data sets}$.

*Proof.* With an intercept, OLS gives $S^{-1}\sum(x-\bar x)(y-\bar y)=S^{-1}\sum_Lg_L$ by Lemma 1. Let $X_L$ be the matrix with rows $x^{L\prime}_i$; then $g_L=X_L'y^L\in\mathrm{range}(X_L')=\mathrm{range}(S_L)$, so $g_L=S_Lb_L$ for some $b_L$. $S^{-1}S_L$ is similar to $S^{-1/2}S_LS^{-1/2}$, which is symmetric and satisfies $0\preceq\cdot\preceq I$ because $0\preceq S_L\preceq S$. For the rank: $x^C$ takes at most $K$ distinct values, and their $n$-weighted sum is 0. The other bounds follow in the same way. $\square$

Maddala (1971) proved the two-level version (within/between) for GLS. OLS is the special case where the between part has weight 1. **Correction C3:** a LOCO pool has 7 countries (5 scored + Burundi + Uganda), so $\mathrm{rank}\,S_C\le6<p$ for $p\in\{10,180,192\}$. Read "$S_Cb_C$" as $g_C$; $b_C$ itself does not exist as a unique vector. **[Computed for this note]** on the full open pool: $\mathrm{rank}\,S_C=7$ (8 countries) and $\mathrm{rank}\,S_D=3$.

**Level shares [computed for this note; all open fields; standardised inputs].** The table gives the share of each level in $\mathrm{SST}(y)$ and in $\mathrm{tr}\,S_L/\mathrm{tr}\,S$ for the inputs.

| | C | D | V | W |
|---|---|---|---|---|
| yield $y$ | 0.081 | 0.057 | 0.367 | 0.495 |
| A1 | 0.281 | 0.015 | 0.248 | 0.457 |
| M (calendar months) | 0.332 | 0.012 | 0.299 | 0.357 |
| GL | 0.224 | 0.013 | 0.289 | 0.475 |

The inputs vary 3 to 4 times more between countries (as a share) than the yields do. A tonnes fit therefore pairs a large block of input variation with little yield variation, and only $K-1$ directions of it.

**Proposition 5 (Ridge).** With penalty $\alpha>0$ on the standardised coefficients:
$$\hat b^{(t)}_\alpha=(S+\alpha I)^{-1}\sum_LS_Lb_L,\qquad \sum_L(S+\alpha I)^{-1}S_L=I-\alpha(S+\alpha I)^{-1}.$$
For a c-head, $\hat b^{(c)}_\alpha=(S_W+\alpha I)^{-1}g_W$ in *within-standardised* coordinates, because $\varphi$ is fitted on the centred table.

*Proof.* Substitute $g=\sum_LS_Lb_L$ into the Ridge normal equations. $\square$

Rank depends only on direction (Prop. 12). So Ridge matters only through direction distortion: it shrinks the low-variance eigen-directions more. The t-head and the c-head are penalised in different metrics (total vs within standardisation), so the same $\alpha$ means different things for them.

**Proposition 6 (What each target does to the levels; exact, OLS, same rows).**
1. Tonnes: $\hat b^{(t)}=S^{-1}(g_C+g_D+g_V+g_W)$.
2. $y-\bar y_d$, raw $x$: $\hat b=S^{-1}(g_V+g_W)$. The yield side of levels $C,D$ is set to 0, but $S_C+S_D$ stays in the Gram matrix.
3. z: $\hat b^{(z)}=S^{-1}\sum_d\sigma_d^{-1}(g_{V,d}+g_{W,d})$, where $g_{L,d}$ is the data-set-$d$ part of $g_L$.
4. Data-set fixed effects ($x$ and $y$ both centred by data set): $\hat b=(S_V+S_W)^{-1}(g_V+g_W)$.
5. $x$ centred in cells, $y$ raw or centred in cells: $\hat b=S_W^{-1}g_W=b_W$. So for the slope, **centring $x$ in cells is enough** (C5). Centring $y$ as well changes only the intercept, the inner-fold choice of $\alpha$ and (in `06`) the rows, because only cells with $\ge3$ training fields train.
6. $y$ centred in cells, raw $x$: $\hat b=S^{-1}g_W=S^{-1}S_Wb_W$.

For Ridge, add $\alpha I$ to each Gram matrix (in its own standardised coordinates).

*Proof.* The normal equations use $\sum(x_i-\bar x)(t_i-\bar t)=\sum_L\sum_ix^L_it^L_i$ (Lemma 1). Any level where the target component is zero drops out of the right side. For item 3: $\bar z_d=0$ for every $d$, so $z^C=z^D=0$, $z^V=y^V/\sigma_d$ and $z^W=y^W/\sigma_d$. When the regressor itself is centred (items 4 and 5), its Gram matrix loses those $S_L$. $\square$

**Proposition 7 (In-country, z is tonnes).** Suppose all training rows of a fit come from one data set (village setting). For every $\alpha$, $\hat b^{(z)}_\alpha=\hat b^{(t)}_\alpha/\sigma_d$ and $p^{(z)}=(p^{(t)}-\bar y_d)/\sigma_d$. The inner-fold errors satisfy $\mathrm{err}_z(\alpha)=\mathrm{err}_t(\alpha)/\sigma_d^2$, so the same $\alpha$ is chosen. Hence each fold's ranking is identical. The pooled $R_{in}$ over four folds can differ, but only through the fold-specific $\sigma_d$ (Prop. 12c).

*Proof.* The Ridge closed form is $V\mathrm{diag}(d/(d^2+\alpha))U'(t-\bar t)$, which is linear in the centred target, and `prepare` depends on $X$ only. With one data set, $t-\bar t=(y-\bar y)/\sigma_d$. In the inner folds, the z target keeps the outer constants $(\bar y_d,\sigma_d)$, so each inner prediction is $(p^{(t)}_{inner}-\bar y_d)/\sigma_d$ and each squared error scales by $\sigma_d^{-2}$. $\square$

*Check [computed for this note].* In `results/06_targets/predictions.parquet`, village setting: $\mathrm{corr}(p_X,p_{Xz})=1.0$ to 10 digits in every fold and data set, for $X\in\{\mathrm{A1,M,GL}\}$. The $\sigma$ differs per fold (Malawi 2023: 1.41–1.61). *Testable prediction:* `families.csv`, village setting, pairs Xz−X: no clear difference. This is a theorem. Report it as such, not as a finding.

**Proposition 8 (Centring at a coarser partition).** Let $\mathcal P$ be a partition that is nested with the levels (cells $\subset$ boxes/regions $\subset$ data sets $\subset$ countries). Centring $x$ at $\mathcal P$ gives
$$\hat b_{\mathcal P}=\Big(\sum_{L\prec\mathcal P}S_L\Big)^{-1}\sum_{L\prec\mathcal P}S_Lb_L ,$$
the matrix-weighted average of the level slopes *below* $\mathcal P$.

*Proof.* The within-$\mathcal P$ deviation is $\sum_{L\prec\mathcal P}x^L$. Apply Lemma 1 to this coarser partition. $\square$

Each coarser centring level adds one bias term $h_L$ (§4) and one $S_L$ to the Gram matrix. So rank inside is **not** monotone in the grouping scale in general. It is monotone only when the $h_L$ of the levels do not cancel each other.

*Testable prediction (the reviewer's scale check).* Fit LOCO heads with $x$ (and $y$) centred at cell, region, data set and country. Expected ordering of rank inside villages: cell ≥ region ≥ data set ≈ country ≥ tonnes. Data set ≈ country is expected because the D-level input share is only 0.012–0.015.

---

## 4. Contextual effects (Mundlak) and the bias of the tonnes slope

**Proposition 9 (Mundlak algebra; exact).** In the OLS regression of $y$ on $[1,x,\bar x_v]$, the coefficient on $x$ is $b_W$ and the coefficient on $\bar x_v$ is $b_B-b_W$.

*Proof.* $[1,x,\bar x_v]$ and $[1,\tilde x,\bar x_v]$ span the same space, and $\tilde x\perp[1,\bar x_v]$ (Lemma 1). So the regression separates: the coefficient on $\tilde x$ is $b_W$ and the coefficient on $\bar x_v$ is $b_B$. Since $x'\pi_1+\bar x_v'\pi_2=\tilde x'\pi_1+\bar x_v'(\pi_1+\pi_2)$, we get $\pi_1=b_W$ and $\pi_1+\pi_2=b_B$. $\square$ (Mundlak 1978. The "within-between" random-effects model of Bell & Jones 2015 is the same parametrisation.)

**Definition 7 (Contextual moments).** For $L\in\{V,D,C\}$, define $\hat h_L:=g_L-S_Lb_W$ (sample) and $h_L:=\gamma_L-\Sigma_L\beta_W$ (population). When $b_L$ exists, $h_L=\Sigma_L\delta_L$ with $\delta_L=b_L-\beta_W$, which is the outline's contextual effect. The vector $h_L$ always exists, even when $\Sigma_L$ is singular (C3).

*Structural reading (optional).* Suppose $y_i=\alpha_c+\alpha_d+\alpha_v+x_i'\beta+\varepsilon_i$ with within exogeneity $\mathbb E[\tilde x\tilde\varepsilon]=0$. Then $\beta_W=\beta$, and $h_V$ is the covariance moment between village inputs $x^V$ and village effects $\alpha_v^V$: soil, management, markets and the sampling design. Prediction never needs this reading.

**Proposition 10 (Bias of each target's slope).** Exactly in the sample, $\hat b^{(t)}-b_W=S^{-1}(\hat h_V+\hat h_D+\hat h_C)$. In the population:
$$\mathrm{plim}\,\hat b^{(t)}=\beta_W+B_t,\qquad B_t=\Sigma^{-1}(h_V+h_D+h_C).$$
The other targets, from Prop. 6:
- $y$ centred by data set: $B=\Sigma^{-1}\big(h_V-(\Sigma_C+\Sigma_D)\beta_W\big)$;
- data-set fixed effects: $B=(\Sigma_V+\Sigma_W)^{-1}h_V$;
- c: $B=0$.

*Proof.* $S^{-1}g=S^{-1}\big(Sb_W+\sum_{L\ne W}(g_L-S_Lb_W)\big)$, since $S_Wb_W=g_W$. The other cases are the same computation with the levels that Prop. 6 keeps. $\square$

**Lemma 2 (Exact angle).** Let $\beta^*\ne0$. For any $b$, decompose $b-\beta^*=t\beta^*+e_\perp$ with $\langle e_\perp,\beta^*\rangle_{\Sigma^*}=0$. Then
$$\cos_{\Sigma^*}(b,\beta^*)=\frac{\mathrm{sgn}(1+t)}{\sqrt{1+r^2}},\qquad r=\frac{\|e_\perp\|_{\Sigma^*}}{|1+t|\,\|\beta^*\|_{\Sigma^*}} .$$

*Proof.* $\langle b,\beta^*\rangle=(1+t)\|\beta^*\|^2$, and by Pythagoras in the $\Sigma^*$ metric $\|b\|^2=(1+t)^2\|\beta^*\|^2+\|e_\perp\|^2$. $\square$

Only the part of the bias that is $\Sigma^*$-orthogonal to $\beta^*$ costs ranking. A bias that is parallel to $\beta^*$ costs nothing, unless $1+t<0$. In that case the head ranks fields **in reverse**: this is Simpson's reversal for ranking.

**Proposition 11 (Bias–variance comparison, Hausman type).** Let $\hat b$ satisfy $\mathbb E\hat b\approx\beta^*+B$ and $\mathrm{Var}\,\hat b\approx V$. Let $P_\perp=I-\beta^*\beta^{*\prime}\Sigma^*/\|\beta^*\|^2_{\Sigma^*}$ and $\|u\|^2_\perp:=u'P_\perp'\Sigma^*P_\perp u$.
- (a) *Within risk:* $\mathbb E(\hat b-\beta^*)'\Sigma^*(\hat b-\beta^*)=B'\Sigma^*B+\mathrm{tr}(\Sigma^*V)$.
- (b) *Direction loss (what $R_{in}$ sees):* to second order in the estimation error, $\mathbb E[1-\cos_{\Sigma^*}]\approx\tfrac12\mathbb E r^2$, with
$$\mathbb E r^2\approx\frac{\|P_\perp B\|^2_{\Sigma^*}+\mathrm{tr}(P_\perp'\Sigma^*P_\perp V)}{(1+t_B)^2\|\beta^*\|^2_{\Sigma^*}} .$$

So, to second order, c (with $B=0$ and $V_c$) beats t (with $B_t$ and $V_t$) iff
$$\frac{\|P_\perp B_t\|^2_{\Sigma^*}+\mathrm{tr}(P_\perp'\Sigma^*P_\perp V_t)}{(1+t_{B_t})^2}>\mathrm{tr}(P_\perp'\Sigma^*P_\perp V_c).$$

*Proof.* (a) is the usual bias–variance split. (b) uses Lemma 2: $1-(1+r^2)^{-1/2}=r^2/2+O(r^4)$. Insert $e_\perp=P_\perp(\hat b-\beta^*)$ and take the expectation at first order in $\hat b-\beta^*$. Then $t\approx t_B$, and the fluctuation of $t$ enters only at higher order. $\square$

This is a direction-only version of the Hausman (1978) contrast, weighted by the test metric. It is *not* Hausman's statistic, which weights by $(V_c-V_t)^{-1}$. It is the decision-relevant version for ranking.

**Corollary 11.1 (Variances; scalar illustration).** Assume homoskedastic field errors with variance $\sigma_e^2$, a residual village effect with variance $\sigma_a^2$, balanced cells of size $m$, and no contextual effect (the RE null). Then $V_c=\sigma_e^2S_W^{-1}$ and $V_t=\sigma_e^2S^{-1}+m\sigma_a^2S^{-1}S_BS^{-1}$. For $p=1$, $V_t\le V_c$ iff $m\sigma_a^2/\sigma_e^2\le S/S_W$.

*Proof.* $\sum_vX_v'\Omega_vX_v=\sigma_e^2S+\sigma_a^2\sum_vn_v^2x^B_vx^{B\prime}_v$, which is $\sigma_e^2S+m\sigma_a^2S_B$ when balanced. The scalar inequality reduces to $m\sigma_a^2S_BS_W\le\sigma_e^2SS_B$. $\square$

With $p=1$, **every slope of the correct sign gives the same rank inside** (Prop. 12). So for ranking the target can matter only through a sign flip when $p=1$, and through direction when $p\ge2$.

**When c wins and when it loses.**
- c wins when $\|P_\perp B_t\|$ is large: strong between-country or between-village associations that do not follow $\beta^*$. LOCO is this case.
- c loses when $\mathrm{tr}(\Sigma^*V_c)\approx\sigma_e^2p_{\rm eff}/(N-G)$ is large: many inputs, few within degrees of freedom, weak within signal.

*Testable prediction.* Village setting, Malawi 2023: about 150 training fields in about 40 cells per fold, so $N-G\approx110<192$. GLc should lose to GL, and A1c should lose less, because $p=10$. Observed (`ranks.csv`, village): GLc 0.182 vs GL 0.277; A1c 0.356 vs A1 0.410.

---

## 5. Ranking inside villages

**Proposition 12 (Invariances of $R_{in}$; exact).**
- (a) Let $p_i=f(x_i)+a_{v(i)}$ for any cell-level $a_v$ (an intercept, a country or data-set offset, a village effect, the cell-mean part of a linear predictor). Then $\tilde p=\tilde f$ and $R_{in}(p)=R_{in}(f)$.
- (b) For $f=b'x$: $\tilde p_i=b'\tilde x_i$. It depends only on $b$ and on the within deviations of the inputs, and it is invariant to $b\mapsto\lambda b$ for $\lambda>0$ (the sign flips if $\lambda<0$).
- (c) $R_{in}$ is **not** invariant to a cell-specific or fold-specific rescaling of $\tilde p$. When the four folds use four slopes $b_k$, the pooled $R_{in}$ depends on $\{b_k\}$ jointly, magnitudes included.

*Proof.* (a) Centring removes $a_v$. (b) $\lambda b$ multiplies every $\tilde p$ by $\lambda$, which is a common strictly increasing map when $\lambda>0$, and Spearman is invariant to such a map. (c) Pooled ranks depend on how centred values from different cells interleave, and a factor that differs per cell changes that interleaving. Prop. 7 shows it in our data: the ranking is identical in every fold, yet the pooled ranks differ (Malawi 2023 A1 0.410 vs A1z 0.407). $\square$

The c-heads centre their *test* inputs, so they predict $a+b'\tilde x$. By (a), this cannot change $R_{in}$. It does make their level scores (r2, bias) meaningless, which `06` already notes.

**Proposition 13 (Best linear within ranker; alignment factorisation).** For any $b$ with $b'\Sigma^*b>0$:
$$\rho_W(b):=\mathrm{Corr}(\tilde y,b'\tilde x)=R^*\cdot\cos_{\Sigma^*}(b,\beta^*),\qquad \max_b\rho_W(b)=R^*,$$
attained exactly on $\{\lambda\beta^*:\lambda>0\}$. Equivalently, $\rho_W(b)=b'\Sigma^*\beta^*/\sqrt{b'\Sigma^*b\,(\beta^{*\prime}\Sigma^*\beta^*+\sigma^{*2})}$, which is the outline's formula.

*Proof.* $\mathrm{Cov}(\tilde y,b'\tilde x)=b'\gamma^*=b'\Sigma^*\beta^*$ by the definition of $\beta^*$. Also $\mathrm{Var}(b'\tilde x)=b'\Sigma^*b$ and $\mathrm{Var}(\tilde y)=\beta^{*\prime}\Sigma^*\beta^*/R^{*2}$. Divide, then apply Cauchy–Schwarz in $\langle\cdot,\cdot\rangle_{\Sigma^*}$. $\square$

No exogeneity is used here. The factor $R^*$ is a property of the **test data** and is common to all heads. The factor $\cos$ is a property of the **head**.

**Proposition 14 (Gaussian link).** If $(\tilde y,\tilde p)$ is bivariate normal with correlation $\rho$, then $\rho_S=\frac6\pi\arcsin\frac\rho2$ and Kendall's $\tau_K=\frac2\pi\arcsin\rho$. Both are strictly increasing in $\rho$, and $|\rho_S-\rho|\le0.018$.

*Caveats (C4).*
- (i) Even if fields are normal, the pooled centred pairs are a **scale mixture**: in a cell of size $n_v$ their covariance is $(1-1/n_v)\Sigma$, with a common correlation. The Kendall formula holds for every elliptical law (Lindskog, McNeil & Schmock 2003), so it holds for this mixture. The Spearman formula is exact only for the normal and approximate here. That $\rho_S$ increases in $\rho$ for a fixed elliptical generator is plausible, but I do not have a reference I am sure of.
- (ii) Centred values inside a cell are dependent (correlation $-1/(n_v-1)$). With many cells this changes the variance of the sample Spearman, not its limit.
- (iii) Heavy yield tails break the formula.

**Corollary 14.1 (Rank ratio; no ceiling needed).** For two linear heads on the same test data with small $\rho$: $R_{in}(b_1)/R_{in}(b_2)\approx\cos_{\Sigma^*}(b_1,\beta^*)/\cos_{\Sigma^*}(b_2,\beta^*)$.

*Check [computed for this note].* A1 with OLS on each LOCO pool. $\beta^*$ is estimated by within OLS on the held-out data set: this uses its labels, so it is a diagnostic, not a score. Predicted cosine ratios t/c against observed Ridge rank ratios A1/A1c over the 9 data sets: correlation 0.94, mean absolute difference 0.05. For z/c: 0.97 and 0.03. The largest miss is Zimbabwe 2024 t/c: predicted 0.50, observed 0.34.

**Proposition 15 (Nonlinear predictors: what carries over).**
- (a) Prop. 12a holds for every $f$.
- (b) Let $b_f:=\Sigma^{*-1}\mathrm{Cov}(\tilde x,\tilde f)$ and $\tilde f=b_f'\tilde x+r_f$, so $r_f\perp\tilde x$. Then $\mathrm{Cov}(\tilde y,\tilde f)=b_f'\Sigma^*\beta^*+\mathrm{Cov}(\tilde\varepsilon,r_f)$. A nonlinear head can beat the linear ceiling $R^*$ only through $\mathrm{Cov}(\tilde\varepsilon,r_f)$, the within structure that is not linear in $\tilde x$.
- (c) For a smooth $f$: $\tilde f_i\approx\nabla f(\bar x_v)'\tilde x_i$ plus second-order terms. The effective within slope in village $v$ is the gradient *at the village mean*. A tree fitted on tonnes learns where yields are high (the level structure), and its gradient field is a by-product of that, so no $b_W$/$b_V$ separation exists.
- (d) Trees are piecewise constant. If all fields of a cell fall in the same leaves, then $\tilde f=0$ for that cell.

*Proof.* (b) $\mathrm{Cov}(\beta^{*\prime}\tilde x,r_f)=0$ and $\tilde y=\beta^{*\prime}\tilde x+\tilde\varepsilon$. (c) Taylor expansion. $\square$

*Limits.* No closed form bounds the within ranking of a tree. The tree heads (G, NPG, NPGc) are empirical only. Props. 10–13 make no claim about them.

---

## 6. The transfer theorem

### 6.1 Assumptions

- **A0 (Sampling).** Within each data set, cells are i.i.d., with bounded size and finite fourth moments. Countries and data sets are fixed, and the cells per data set go to $\infty$. Fields of one cell may be dependent. The map $\varphi$ converges.
- **A1 (Within projection).** For each country, $\Sigma_{W,c}\succ0$, so $\beta_{W,c}=\Sigma_{W,c}^{-1}\gamma_{W,c}$ exists.
- **A2 (Within invariance).** $\beta_{W,c}=\beta_W$ for all training countries and for the held-out country $c^*$, in the units of the target used (t/ha for c).
- **A3 (Free context).** $h_{V,c}$, $h_D$ and $h_C$ are unrestricted. They may vary by country and need not be small.
- **No exogeneity is assumed.** $\beta_W$ is a projection.

### 6.2 Theorem

**Theorem 1 (Transfer).** Assume A0–A3 and OLS, or Ridge with $\alpha/N\to0$.
1. $\mathrm{plim}\,\hat b^{(c)}=\beta_W=\beta^*$. So $\cos_{\Sigma^*}\to1$, and the c-head reaches the linear ceiling $\rho_W=R^*$ on the held-out country, the best that any linear head can reach.
2. $\mathrm{plim}\,\hat b^{(t)}=\beta_W+B_t$ with $B_t=\Sigma^{-1}(h_V+h_D+h_C)$. Its within correlation is $R^*\,\mathrm{sgn}(1+t_t)/\sqrt{1+r_t^2}\le R^*$, with equality iff $P_\perp B_t=0$ and $1+t_t>0$.
3. For $y$ centred by data set, $B=\Sigma^{-1}\big(h_V-(\Sigma_C+\Sigma_D)\beta_W\big)$. For z,
$$\mathrm{plim}\,\hat b^{(z)}=\Sigma^{-1}\sum_d\pi_d\sigma_d^{-1}\big[(\Sigma_{V,d}+\Sigma_{W,d})\beta_W+h_{V,d}\big],$$
which is not parallel to $\beta_W$ in general.
4. In the population, c ≥ t and c ≥ z for every held-out country. The ordering t ≤ z is **not** implied (Prop. 17).

*Proof.* (1) The c-head regresses on $\tilde x$, so its limit is $\Sigma_W^{-1}\gamma_W$. With $\pi_c$ the country shares, $\Sigma_W=\sum_c\pi_c\Sigma_{W,c}$ and, under A2, $\gamma_W=\sum_c\pi_c\Sigma_{W,c}\beta_W$. So the limit is $\beta_W$. Then apply Prop. 13. (2) Prop. 10 with Lemma 2 and Prop. 13. (3) Prop. 6 items 2–3 in the population. Under A2, $\Sigma_{V,d}b_{V,d}=\Sigma_{V,d}\beta_W+h_{V,d}$ and $\Sigma_{W,d}b_{W,d}=\Sigma_{W,d}\beta_W$. (4) (1) attains the maximum of Prop. 13, and the link of Prop. 14 is monotone. $\square$

**Remark (weak invariance A2′).** Suppose only $\beta_{W,c}=\kappa_c\beta_W$ with $\kappa_c>0$. Then $\mathrm{plim}\,\hat b^{(c)}=(\sum\pi_c\Sigma_{W,c})^{-1}(\sum\pi_c\kappa_c\Sigma_{W,c})\beta_W$. This is parallel to $\beta_W$ only if the $\kappa_c$ are equal or the $\Sigma_{W,c}$ are proportional. If $\kappa_c\propto\sigma_d$ (slopes scale with yield spread), a head centred in cells *and* divided by $\sigma_d$ ("cz") restores A2. *Testable prediction:* a cz-head ≥ c-head in LOCO where $\sigma_d$ differ most, for example Zimbabwe 2024 (σ ≈ 1.0) against the others (σ ≈ 1.4–2.3).

**Remark (calendar months: input M breaks A2).** Suppose country $c$'s inputs are a re-indexing of a common phenological input, $x_c=\Pi_cx^\circ$, where $\Pi_c$ shifts month slots by season. Then $\beta_{W,c}=\Pi_c\beta^\circ$, so A2 fails for M across countries but holds inside one data set. Centring cannot repair a within slope that is not invariant. Three predictions:
- (i) In-country, M ≈ A1. Observed village medians: 0.219 vs 0.227.
- (ii) In LOCO, Mc stays below A1c and GLc. Observed medians: 0.20 vs 0.24 and 0.29.
- (iii) M has the largest country-level input share (0.332, against A1 0.281 and GL 0.224), which acts as a season-timing fingerprint. So M has the largest weight on $h_C$: the worst tonnes transfer (0.08) and the largest c gain (0.08 → 0.20).

A1 (season max and mean) and GL (season-month pictures) are aligned by construction.

### 6.3 When z beats tonnes

**Proposition 16 (In-country).** Suppose all training rows come from one data set. Then $h_C=h_D=0$ and $\Sigma_C=\Sigma_D=0$, so $B_t=\Sigma^{-1}h_V$. Also z ≡ t (Prop. 7), and the comparison c vs t is Prop. 11 with this smaller bias.

*Testable predictions (`families.csv`, village setting).*
- (1) z vs t: no clear differences for any input. Observed: 0/0/0, which is exact.
- (2) c vs t: few and mixed. c wins only where $h_V$ is large and within information is large; c loses where $p\gg N-G$. Observed clear c wins: 0 (A1), 1 (M), 2 (GL).

**Proposition 17 (z vs tonnes is not ordered; exact condition).** Take $h_V=0$ and data-set centring without scaling. Let $b_{CD}$ be any solution of $\Sigma_{CD}b=\gamma_{CD}$, with $\Sigma_{CD}=\Sigma_C+\Sigma_D$, and let $A:=\Sigma^{-1}\Sigma_{CD}$. Then
$$e_t=A(b_{CD}-\beta_W),\qquad e_{Dc}=A(0-\beta_W).$$
Data-set centring beats tonnes iff $r(e_{Dc})<r(e_t)$ (Lemma 2, with $1+t>0$): iff **zero is a better between-data-set slope than the actual one**, measured through $A$ and the $\Sigma^*$-orthogonal part.

*Proof.* $h_{CD}=\Sigma_{CD}(b_{CD}-\beta_W)$. Insert this into Prop. 10. $\square$

So z (or data-set centring) loses when the between-country differences follow the same picture–yield relation ($b_{CD}\approx\beta_W$): then centring throws away useful variation and bends the slope toward 0 in the country directions. z wins when the between-country associations are confounded (protocols, varieties, climate, sensor). The scaling in z also reweights the data sets by $\sigma_d^{-1}$. That helps under A2′ with $\kappa_c\propto\sigma_d$ and hurts when A2 holds in t/ha.

### 6.4 Checks in parameter space [computed for this note; A1, OLS, LOCO pools]

Each cell below is the cosine of a pool slope with the held-out data set's own within slope, in that data set's within metric $\Sigma^*$:

| held-out | t | $y-\bar y_d$ | z | data-set FE | $y$ cell-centred only | c |
|---|---|---|---|---|---|---|
| Kenya | 0.65 | 0.90 | 0.89 | 0.84 | 0.96 | 0.89 |
| Malawi 2022 | 0.66 | 0.84 | 0.85 | 0.82 | 0.86 | 0.89 |
| Malawi 2023 | 0.61 | 0.77 | 0.77 | 0.74 | 0.65 | 0.70 |
| Malawi 2020 | 0.76 | 0.86 | 0.87 | 0.85 | 0.93 | 0.95 |
| Zimbabwe 2024 | 0.41 | 0.55 | 0.57 | 0.56 | 0.77 | 0.82 |
| Lacuna | 0.79 | 0.86 | 0.86 | 0.86 | 0.89 | 0.92 |
| Tanzania | 0.50 | 0.50 | 0.51 | 0.51 | 0.50 | 0.54 |
| Zambia | 0.75 | 0.88 | 0.89 | 0.87 | 0.90 | 0.92 |
| Rwanda | 0.54 | 0.63 | 0.63 | 0.62 | 0.58 | 0.60 |
| **median** | **0.65** | **0.84** | **0.85** | **0.82** | **0.86** | **0.89** |

- t ≤ z in 9 of 9. z ≤ c in 7 of 9; the exceptions are Malawi 2023 and Rwanda, and Kenya is a tie. Observed ranks (`ranks.csv`, country, A1 vs A1z vs A1c) break the order z < c in exactly these three: Kenya 0.095/0.093, Malawi 2023 0.423/0.387, Rwanda 0.051/0.049.
- z ≈ data-set centring without scaling (0.85 vs 0.84). So the scaling hardly matters. This answers the reviewer's comparison. Country centring should match data-set centring, because the D-level input share is ~0.013.
- Observed point-estimate orderings over 9 data sets (`ranks.csv`, country): t ≤ z in 9/8/8 and z ≤ c in 6/7/9, for A1/M/GL.

*Invariance check (A2).* Here each data set's own within slope is compared to other data sets, against a split-half noise reference. Own-metric cosine, split-half vs median cross-data-set: Kenya 0.88 vs 0.60, Lacuna 0.91 vs 0.79, Zimbabwe 2024 0.81 vs 0.65, Malawi 2020 0.84 vs 0.85, Malawi 2022 0.84 vs 0.80, Zambia 0.77 vs 0.77. Tanzania (0.31) and Rwanda (0.21) are at the noise floor. Reading: A2 holds **approximately**, and Kenya's within slope differs from the others beyond noise. In every one of 11 data sets, the pooled within slope is closer to the data set's own slope than the pooled tonnes slope is (0.58–0.96 vs 0.50–0.83).

### 6.5 The domestic-vs-international interaction test (reviewer's request)

**Definition 8.** For head $h$ and target $\tau\in\{c,z\}$:
$$I_d(h,\tau)=\big[R^{\rm country}_{in}(h\tau)-R^{\rm country}_{in}(h)\big]-\big[R^{\rm village}_{in}(h\tau)-R^{\rm village}_{in}(h)\big],$$
computed on the same fields (all open fields of data set $d$) with joint village re-draws.

**Corollary 17.1.** Under A2 and A3, with large training pools, $I_d>0$. The LOCO gain contains $h_C$ and $h_D$, while the in-country gain contains only $h_V$, and the in-country z-gain is 0 by Prop. 7. The prediction fails where A2 fails across countries but holds within one (calendar months in Kenya).

*Result [computed for this note; 400 re-draws, so the smallest Holm p is 0.045; Holm over 9; `predictions.parquet`].*
- $I>0$ in 8/9 (A1-c), 7/9 (M-c), 8/9 (GL-c), 9/9 (A1-z), 8/9 (M-z) and 8/9 (GL-z) data sets.
- Clear after Holm: c: A1 2, M 3, GL 2; z: A1 5, M 2, GL 5.
- Median $I$: 0.045, 0.067 and 0.038 (c); 0.036, 0.056 and 0.018 (z).
- One clear negative: Kenya M-c, −0.054. This is the calendar-month case: c helps M inside Kenya (0.061 → 0.102) but not across seasons.

Rerun with 2,000 re-draws before reporting.

---

## 7. Errors in variables under the within transformation

**A4 (Classical field-level errors).** $x_i=x^*_i+u_i$ with $u_i$ i.i.d. $(0,\Sigma_u)$, and $y_i=y^*_i+e_i$ with $e_i$ i.i.d. $(0,\sigma^2_{e,y})$. Both are independent of $(x^*,y^*)$ and of the cells. Cells are balanced, of size $m$.

**Proposition 18 (Griliches–Hausman attenuation).** $\mathrm{plim}\,S_W/N=\Sigma^*_W+(1-\tfrac1m)\Sigma_u$ and $\mathrm{plim}\,g_W/N=\gamma^*_W$. So
$$\mathrm{plim}\,\hat b^{(c)}=K_W\beta^*_W,\quad K_W=\big(\Sigma^*_W+(1-\tfrac1m)\Sigma_u\big)^{-1}\Sigma^*_W ;$$
$$\mathrm{plim}\,b_B=K_B\beta^*_B,\quad K_B=(\Sigma^*_B+\Sigma_u/m)^{-1}\Sigma^*_B .$$

*Proof.* Within a cell, $u_i-\bar u_v$ has covariance $(1-1/m)\Sigma_u$, and the cell mean $\bar u_v$ has covariance $\Sigma_u/m$. The noise is uncorrelated with $y$. $\square$

**Corollary 18.1 (Centring makes the noise-to-signal worse).** Let $x^*=a_v+w_i$ with variances $\sigma_a^2$ and $\sigma_w^2$, and $\sigma_a^2>0$, $m>1$. With $\lambda=$ signal/(signal + noise):
$$\lambda_W=\frac{\sigma_w^2}{\sigma_w^2+\sigma_u^2}<\lambda_{\rm tot}=\frac{\sigma_a^2+\sigma_w^2}{\sigma_a^2+\sigma_w^2+\sigma_u^2}<\lambda_B=\frac{m\sigma_a^2+\sigma_w^2}{m\sigma_a^2+\sigma_w^2+\sigma_u^2}.$$

*Proof.* $\Sigma^*_W=(1-\frac1m)\sigma_w^2$, and the factor cancels in $\lambda_W$. $\Sigma^*_B=\sigma_a^2+\sigma_w^2/m$; multiply through by $m$. The map $t\mapsto t/(t+\sigma_u^2)$ is increasing, and $\sigma_w^2<\sigma_a^2+\sigma_w^2<m\sigma_a^2+\sigma_w^2$. $\square$ (Griliches & Hausman 1986.)

**Correction C8.** For ranking, a scalar $K_W$ only rescales $\beta$, which Prop. 12b says is harmless. Field noise hurts in two other ways:
- **(i) On the test side** it lowers the ceiling of **every** head equally (Prop. 19). So it explains differences *between data sets*, not between heads on one data set.
- **(ii) On the training side** it bends the learned direction through a non-scalar $K_W$.

**Proposition 19 (Ceiling under noise in $x$ and $y$).** Let $R^{*2}_W$ be the within $R^2$ with true $x$ and true $y$, and $\mathrm{rel}^y_W=\mathrm{Var}_W(\tilde y^*)/\mathrm{Var}_W(\tilde y)$. Then
$$\max_b\mathrm{Corr}_W(\tilde y,b'\tilde x)^2=\mathrm{rel}^y_W\frac{\beta^{*\prime}\Sigma^*\bar K\Sigma^*{}^{-1}\!\Sigma^*\beta^*}{\beta^{*\prime}\Sigma^*\beta^*}R^{*2}_W\le \mathrm{rel}^y_W\,\lambda_{\max}(\bar K)\,R^{*2}_W,$$
where $\bar K=\Sigma^{*1/2}(\Sigma^*+\Sigma_{u,W})^{-1}\Sigma^{*1/2}$ has eigenvalues in $(0,1]$. In the scalar case equality holds with $\lambda_{\max}(\bar K)=\lambda_W$. By Prop. 2, $R^2_W\le$ the same bound.

*Proof.* The maximal squared correlation is the population $R^2$ of the linear projection: $\gamma'\Sigma_{\rm obs}^{-1}\gamma/\mathrm{Var}(\tilde y)$ with $\gamma=\Sigma^*\beta^*$ (independent noise). With $v=\Sigma^{*1/2}\beta^*$ this equals $v'\bar Kv/\mathrm{Var}(\tilde y)\le\lambda_{\max}(\bar K)\|v\|^2/\mathrm{Var}(\tilde y)$, and $\|v\|^2/\mathrm{Var}(\tilde y^*)=R^{*2}_W$. $\square$

**Proposition 20 (Mislocated points, e.g. homestead GPS).** Suppose that with probability $q$ the recorded pixel is the field's own, and otherwise it is an independent within-village draw $x'$ from the same within distribution, unrelated to the field's yield. Then $\mathrm{Cov}_W(x,\tilde y)=q\,\mathrm{Cov}_W(x^*,\tilde y)$ and $\mathrm{Var}_W(x)=\mathrm{Var}_W(x^*)$. So **every** within correlation is multiplied by exactly $q$, while the village mean of $x$ (between information) is barely touched.

*Proof.* Mixture: $q\,\mathrm{Cov}(x^*,\tilde y)+(1-q)\cdot0$. The marginal is unchanged. $\square$

*Testable predictions.*
- (1) `rank_inside` (`ranks.csv`, both settings) increases with location quality, not with geometry type. Walked polygons (Malawi 2022, 2023: 0.35–0.45) are high. Kenya is lowest (~0.1); Kenya has repeated exact coordinates (203 rows on 95 points), possible homestead GPS, and points a median 1.75 km from the site. Lacuna points are high (0.33–0.40), so "point vs polygon" is the wrong variable (C8).
- (2) Inside Kenya, rank inside is lower for rows with `near_dup_10m` or `location_source = field_gps_maybe_homestead`. It falls with `site_distance_km` in 2019.
- (3) Between skill survives mislocation (Kenya S1+ `r2_between` 0.51) while inside skill does not (0.003). That is Prop. 20's signature.
- (4) The yield side is not the binding limit. Crop-cut reliability inside villages is 0.87 (Zimbabwe 2024) and 0.89 (Malawi 2023) (`results/08_why/ceiling.csv`, scope inside), far above the observed `r2_inside` of 0.06 and 0.18.

**Why Malawi 2023 has inside skill and Kenya does not.** By Props. 13 and 19, $R_{in}\approx g\big(\cos\cdot\sqrt{\mathrm{rel}^y_W\,\lambda^x_W\,R^{*2}_W}\big)$, where $\lambda^x_W$ is the effective within reliability of the inputs. The heads are not the cause: in Kenya every head is low, in both settings (0.06–0.11), so the factor is on the test side. Factor by factor:
- **Share of within variance:** $\hat\tau$ is 0.22 in Malawi 2023 and 0.31 in Kenya. Both data sets have most of their variance inside cells, so this is not the cause.
- **Yield reliability $\mathrm{rel}^y_W$:** 0.89 in Malawi 2023; not known in Kenya (no two-cut data).
- **Input reliability $\lambda^x_W$ or $q$:** Malawi 2023 has walked polygons with a median of 59 pixels; Kenya has one pixel at a GPS point with documented mislocation. This is the most plausible main factor, but it is **not measured yet**.
- **True within signal $R^{*2}_W$:** the wrong-year test supports a real, year-specific signal. Malawi 2023 M: 0.391 → 0.000; Kenya: 0.062 → 0.027 (`results/08_why/wrong_year.csv`).
- **Sample design:** Malawi 2023 villages were chosen by NDVI strata. That is a between-village selection: it raises the between variation of the inputs, not the within variation. Whether fields inside villages were also stratified is open.

The math therefore puts the gap in $\lambda^x_W R^{*2}_W$, not in the estimator. Prediction: Kenya's rank inside rises on clean-location subsets.

---

## 8. Local calibration from $k$ crop cuts

Setup (`09_use`): in each cell with $n_v\ge k+2$ fields, cut $k$ fields at random; the others are scored. The three predictors are baseline $\bar y_K$, zero-shot $p$, and shifted $p+\mathrm{mean}_K(y-p)$. For a model, define per cell:
- the level error $D_v=\mathrm{mean}_v(y-p)$;
- the within errors $d_i=(y_i-p_i)-D_v$ (so $\sum_vd_i=0$);
- the within error variance $S^2_{d,v}=\sum_{i\in v}d_i^2/(n_v-1)$.

For the null model, $S^2_{y,v}=\sum\tilde y^2/(n_v-1)$.

**Proposition 21 (Exact finite-population MSE).** Take a cell with $n$ fields, a uniformly random $k$-subset $K$, scored set $T$, and $\hat y_i=p_i+\lambda\,\mathrm{mean}_K(y-p)$. Then
$$\mathbb E_K\Big[\tfrac1{n-k}\sum_{i\in T}(y_i-\hat y_i)^2\Big]=(1-\lambda)^2D_v^2+S^2_{d,v}\Big[\tfrac{n-1}n+\tfrac{2\lambda}n+\tfrac{\lambda^2(n-k)}{nk}\Big].$$
Special cases:
- Shifted ($\lambda=1$): $S^2_{d,v}(1+1/k)$. **The level error cancels exactly.**
- Zero-shot ($\lambda=0$): $D_v^2+S^2_{d,v}(n-1)/n$.
- Baseline (the null model with $\lambda=1$): $S^2_{y,v}(1+1/k)$.

*Proof.* The error is $(1-\lambda)D_v+d_i-\lambda\bar d_K$.

*Cross term.* $\sum_T d_i=-k\bar d_K$, so $\sum_T(d_i-\lambda\bar d_K)=-(k+\lambda(n-k))\bar d_K$. Since $\mathbb E_K\bar d_K=0$, the cross term vanishes.

*Square.* $\sum_T(d_i-\lambda\bar d_K)^2=\sum_Td_i^2+(2k\lambda+(n-k)\lambda^2)\bar d_K^2$. Sampling without replacement gives $\mathbb E\sum_Td_i^2=\frac{n-k}n(n-1)S^2$ and $\mathbb E\bar d_K^2=\frac{S^2}k(1-\frac kn)$. Combine and divide by $n-k$. For $\lambda=1$, the bracket is $\frac{n+1}n+\frac1k-\frac1n=1+\frac1k$. $\square$

**Corollary 21.1 (The $k$-law).** Pooling cells with weights $n_v-k$:
$$\frac{\mathrm{MSE}_{\rm shift}(k)}{\mathrm{MSE}_{\rm base}(k)}=\frac{\sum_v(n_v-k)S^2_{d,v}}{\sum_v(n_v-k)S^2_{y,v}}=:1-\bar R^2_W(k).$$
This ratio is free of $k$, except through which cells are eligible and through the weights. At fixed composition, $\mathrm{MSE}_{\rm base}\propto1+1/k$. **Shifted beats baseline iff the model's calibrated within $R^2$ is positive, not iff its rank inside is positive.** A head with rank inside $\rho$ can reach at best $1-\rho^2$ (Prop. 2).

*Check (`results/09_use/kshot.csv`, MSE = mean of rmse² over picks) [computed for this note].*
- Baseline $\mathrm{MSE}(1)/\mathrm{MSE}(k)$ in Kenya: 1.31, 1.63, 1.79, against predicted 1.33, 1.67, 1.82. Similar in most data sets. Malawi 2022 and 2023 drift at $k=5,10$, where few large cells remain.
- GLc shifted/baseline: Kenya 1.006, 1.006, 1.006, 1.004 (flat); Lacuna 0.881–0.888; Malawi 2020 0.915–0.930; Zambia 0.90 → 0.86 (composition).
- Kenya GLc has rank 0.11 but a ratio above 1, so its within part is mis-scaled ($\kappa_W>2r_W$). Kenya A1 (tonnes) sits at 1.07–1.08 for every $k$.

**Proposition 22 (Optimal shrinkage, BLUP / Fay–Herriot form).** Let $D_v$ be random across cells with mean 0 and variance $\sigma_D^2$, and take $n$ large. Then $\mathrm{MSE}(\lambda)=(1-\lambda)^2\sigma_D^2+S_d^2(1+\lambda^2/k)$. It is minimised at
$$\lambda^*_k=\frac{\sigma_D^2}{\sigma_D^2+S_d^2/k},\qquad \mathrm{MSE}^*=S_d^2(1+\lambda^*_k/k)\le\min\{\mathrm{MSE}(0),\mathrm{MSE}(1)\}.$$
Zero-shot beats shifted iff $k<S_d^2/\sigma_D^2$.

*Proof.* Take the large-$n$ limit of Prop. 21. Setting the derivative to zero gives $-2(1-\lambda)\sigma_D^2+2\lambda S_d^2/k=0$. $\square$

**Correction C9.** The outline's $\lambda=s_v^2/(s_v^2+s_e^2/k)$ has the right form, but $s_v^2$ must be $\sigma_D^2$, the variance of the *transferred model's* level error, and $s_e^2$ must be $S_d^2$, the model's within error. If $\mathbb E D_v\ne0$ (a country offset), first shrink toward $p+\hat\mu_D$, with $\hat\mu_D$ pooled over all cuts. The variances can be estimated from the cuts alone: $\mathrm{Var}_v(\mathrm{mean}_K(y-p))\approx\sigma_D^2+S_d^2/k$, and $S_d^2$ comes from the spread within $K$ (needs $k\ge2$).

*Check and predictions.* The zero-shot/shifted MSE ratio shows three regimes:
- Kenya A1: 0.71, 0.92, 1.15, 1.23 across $k=1,2,5,10$, so the crossing is at $k^\times\approx3$, i.e. $\sigma_D^2\approx S_d^2/3$.
- Zimbabwe 2024: 4.2–8.9. The level does not transfer, so always shift.
- Malawi 2023 A1: below 1 up to $k=10$. The transferred level is good.

Predictions: (1) the BLUP RMSE is ≤ min(zero-shot, shifted) at every $k$, up to the error in $\hat\lambda$; (2) the gain over shifted is largest at $k=1$, and largest where $\sigma_D^2$ is small (Malawi 2023, Malawi 2020, Lacuna, Zambia).

---

## 9. Anchor regression, IRM, DRO and related ideas

**Proposition 23 (The anchor path with cell dummies).** Anchor regression (Rothenhäusler, Meinshausen, Bühlmann & Peters 2021, JRSS-B 83(2):215–246) uses
$$b_\gamma=\arg\min_b\ \mathbb E[((I-P_A)(Y-X'b))^2]+\gamma\,\mathbb E[(P_A(Y-X'b))^2].$$
As I recall the paper: $\gamma=1$ gives OLS, $\gamma=0$ gives partialling out of $A$, and $\gamma\to\infty$ gives IV with $A$ as instruments when it is identified. I am confident about the objective and these three cases. I recall the robustness theorem (the objective equals a worst-case risk over shift interventions on $A$ of strength $\le\gamma$ in a linear SEM), but I am unsure of its exact constant convention, and nothing below uses it.

With $A$ = cell indicators, $P_A$ is the cell mean, so the sample objective is $\sum(\tilde y-\tilde x'b)^2+\gamma\sum_i(y^B_i-x^{B\prime}_ib)^2$ and
$$\hat b_\gamma=(S_W+\gamma S_B)^{-1}(g_W+\gamma g_B).$$
- $\gamma=0$: $b_W$, the c-head slope.
- $\gamma=1$: $\hat b^{(t)}$, tonnes.
- $\gamma\to\infty$: $b_B$, which is 2SLS with cell dummies as instruments: $(X'P_AX)^{-1}X'P_Ay$. It needs $G-1\ge p$.
- $\gamma=\psi=\sigma_e^2/(\sigma_e^2+m\sigma_a^2)$: random-effects GLS, because quasi-demeaning by $\theta=1-\sqrt\psi$ gives between weight $(1-\theta)^2=\psi$ (Maddala 1971).

*Proof.* Write out the normal equations, and use Lemma 1 to split the cross terms. $\square$

FE, RE, OLS and the between estimator are therefore one path. **$\gamma=0$ is optimal for our metric for a direct reason:** $R_{in}$ and $R^2_W$ ignore every cell-level term (Prop. 12a), so the deployment risk is exactly the first term of the objective. This uses the algebraic identity only, not the paper's robustness theorem. A new country brings *new* anchor levels, which is outside that theorem's setting.

*Testable prediction.* Heads along the $\gamma$ path in LOCO: $R_{in}$ falls from $\gamma=0$ to $\gamma=1$, and $R^2_B$ rises.

**IRM** (Arjovsky, Bottou, Gulrajani & Lopez-Paz 2019) looks for a representation $\Phi$ on which one predictor is optimal in every environment. With countries as environments and centred inputs, A2 says the identity representation already has an invariant optimal linear predictor. So pooled ERM on the within data (the c-head) attains the IRM solution, and no penalty is needed. IRM would matter where A2 fails for some coordinates, such as M's calendar slots. Its linear guarantees need many environments relative to the dimension (see also Rosenfeld, Ravikumar & Risteski 2021). With about 7 training countries and $p$ up to 192, invariance cannot be identified one coordinate at a time.

**DRO.** Group DRO (Sagawa et al. 2020) minimises the worst-country risk. Under A2 the within-risk minimiser $\beta_W$ is the same in all countries, so the average and the worst case agree in the population. When A2 fails they differ. We have not tested this.

**Ecological fallacy, Simpson's paradox, shortcuts.**
- $b_V\ne\beta_W$ is Robinson's (1950) ecological-correlation problem in regression form.
- $1+t<0$ in Lemma 2 is Simpson's reversal for ranking.
- A tonnes head can lower its training loss through level correlates that do not transfer (climate fingerprints, season timing): these are the $h_C$ and $h_D$ terms. That is shortcut learning (Geirhos et al. 2020). Centring removes the incentive.

---

## 10. What the math does not show

1. **Causality.** $\beta_W$ is a projection. Treating it as an effect of greenness needs within exogeneity, and that fails if management, planting date or intercropping inside a village is correlated with $\tilde x$. This does not matter for prediction, but it does for agronomy.
2. **Nonlinearity.** Props. 4–13 hold for linear heads on a fixed, head-specific $\varphi$ (fill, clip, standardise). Trees and the stack have no theorem (Prop. 15).
3. **Few countries.** $\Sigma_C$ has rank ≤ 6 in a LOCO pool. "plim" means cells → ∞ with countries fixed. The contextual moments differ per held-out pool, and the 9 Holm-corrected tests are the only evidence across countries.
4. **The link.** Spearman ↔ Pearson is exact only for Gaussian data. Pooled centred values form a scale mixture, and folds with different slopes break the scale invariance (Prop. 12c).
5. **A2 is an assumption.** The checks suggest it holds only partly (Kenya differs beyond noise), and M breaks it by construction. "t ≤ z" is not a theorem anywhere (Prop. 17).
6. **The error model.** Real errors are spatially correlated (for example the shared ~34 m Malawi 2022 datum shift) and non-classical (mixed pixels, field smaller than the footprint). Prop. 20 is one stylised case.
7. **k-shot.** Prop. 21 assumes random cuts and exchangeable fields within a cell. The pooled ratio moves with cell composition as $k$ grows.
8. **Implementation details.** The c-head centres $x$ over all fields of a cell and $y$ over the training fields of cells with ≥ 3 of them. Where the 2 km gap removes part of a training cell, the c-head is not exactly the within estimator; the effect is small. `prepare` fills and clips centred and raw tables differently, so the heads are linear in different maps.
9. **Fold 0.** Nothing here touches the locked fold. The predictions above (orderings, the interaction sign, the $k$-law, the BLUP gain, location-quality gradients) can be confirmed on it once.
10. **The diagnostics in §§3, 6.4, 6.5 and 8 are exploratory and not pre-registered.** §6.4 uses the held-out data set's labels to estimate its own within slope; it describes the data and is not a model score. Do not report it as a result without that label.
11. **Sample frame.** Malawi 2023 villages were chosen by NDVI strata, so its scores describe that sample.

---

## 11. Where the new numbers come from

These scripts were run from `C:\Dev\DSC291DSSD` with the project venv, open rows only, nothing written to `results/`. Their outputs are quoted in §§2–8.
- `C:\Users\flori\AppData\Local\Temp\claude\44c598d555ba2a3f\3e76c3ad-3b34-4de9-9e74-8305e2bb576c\scratchpad\s3.py`: Prop. 7 identity and the k-shot ratios.
- `...\scratchpad\s4.py`: level shares, $s$ vs $\hat\tau$, level-slope cosines, the LOCO cosine table and split-half references.
- `...\scratchpad\s5.py`: M shares and the rank-ratio check.
- `...\scratchpad\s6.py`: the interaction test, with 400 re-draws.

The scratchpad is temporary. Rerun the interaction test with 2,000 re-draws before you report it.

**References.** Maddala 1971 (Econometrica 39:341); Mundlak 1978 (Econometrica 46:69); Hausman 1978 (Econometrica 46:1251); Griliches & Hausman 1986 (J. Econometrics 31:93); Fay & Herriot 1979 (JASA 74:269); Robinson 1950 (ASR 15:351); Bell & Jones 2015 (PSRM 3:133); Kruskal 1958 (JASA 53:814); Lindskog, McNeil & Schmock 2003 (Kendall's tau for elliptical distributions); Rothenhäusler et al. 2021 (JRSS-B 83:215); Arjovsky et al. 2019 (arXiv:1907.02893); Rosenfeld et al. 2021 (ICLR); Sagawa et al. 2020 (ICLR); Geirhos et al. 2020 (Nat. Mach. Intell. 2:665).
