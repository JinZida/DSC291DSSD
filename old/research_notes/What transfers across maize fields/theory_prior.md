# Mathematical claims and publication novelty

## Which relationships follow from mathematics?

### Takeaway

An additive offset for a village or country cannot change the centred rank score. The improvement on held-out countries is empirical. The equations explain why the training target can matter and leave the magnitude, direction and cross-country stability to the data. [Score implementation](../../crop/scores.py#L88) · [Transfer assumptions](../../THEORY.md#L168)

### Cited findings

- Let each field prediction be a village mean plus a deviation. The overall squared error is exactly the field-count-weighted squared error in those means plus the squared error in the deviations, since the cross-term sums to zero in each village-season. This gives the stated decomposition of out-of-sample R². The between component of earned R² is a different quantity from the between share of observed yield variance. [Identity](../../THEORY.md#L76) · [Implementation](../../crop/scores.py#L49)
- In ordinary unweighted least squares using the same rows and the same feature transformation, the feature–yield cross-products split additively into within-cell, between-cell within-dataset and between-dataset pieces. For multiple features, the slope contributions are matrix-weighted, so there is no general percentage of a multivariate slope attributable to place. The low-rank between-dataset contribution can be computed, even though a unique, unrestricted between-dataset slope cannot be estimated in these data. The analogous fixed-penalty Ridge expression is valid conditional on the prepared feature matrix. [Theory §§3.2–3.3](../../THEORY.md#L110)
- With both variables centred before fitting, the ordinary least-squares data term measures squared errors in within-village yield differences. It still cares how large a yield gap is. Calling it a pure ordinal or pairwise classification loss would change the interpretation. Subtracting the same yield offset from every field in a source cell cancels exactly, with or without Ridge. Adding a constant to every predicted yield in a target cell cancels exactly in the score. The direction of the fitted rule determines rank for a single linear fit with a fixed feature map. [Pairwise identity](../../THEORY.md#L156) · [Rank definition](../../crop/scores.py#L88)
- There are two points where the theorem needs attention. (1) At §4.4/§5.3 the raw slope could be a negative multiple of the optimum. Its perpendicular component is zero but it reverses all ranks. Replace the stated strict Pearson ordering with the condition that the raw prediction has signed cosine less than +1 (nondegenerate case). Squared sine assigns zero error to both directions. An exact Pearson–Spearman transfer ordering needs additional distributional assumptions. (2) §7.1 assumes exchangeability for the calibration MSE. With variance σ² and pair covariance c between distinct fields, the variance of one uncut residual minus the mean of k cuts is (1+1/k)(σ²−c), not (1+1/k)σ² for arbitrary exchangeable fields. Specify conditionally uncorrelated deviations or define the dispersion as a pairwise semivariance and rederive the shrinkage expression for the chosen field population. [Alignment](../../THEORY.md#L151) · [Ordering](../../THEORY.md#L192) · [Calibration](../../THEORY.md#L265) · [Risk table](../../TRANSFER_PRINCIPLE.md#L71)

### Inferences

- The capstone transfer risk table is a schematic model. Under heterogeneous slopes, the pooled within estimator generally has feature-covariance matrix weights. A simple arithmetic mean of independent slope offsets and an additive risk sum require extra assumptions. The table also drops cross terms and angle normalisation. Treat the foreign-to-local sample-size ratio as an interpolation of the observed learning curves, not as a mathematically established agricultural constant. [Within-slope limit](../../THEORY.md#L183) · [Heuristic model](../../TRANSFER_PRINCIPLE.md#L55) · [Interpolation code](../../experiments/15_size_matched.py#L607)
- In §3.9 and §5.2, “tonnes by none” should be narrowed to “a raw slope can change under group-specific offsets correlated with predictors.” A global shift of all training labels leaves the raw slope unchanged because the model includes an intercept, and some group-specific offsets can also leave that slope unchanged. [Ridge implementation](../../crop/models.py#L102) · [Offset statements](../../THEORY.md#L186)

### Gaps

- The algebra identifies what is removed by a specified transformation. These data cannot distinguish a physiological mechanism from differences in survey protocols, crop calendars, sensors or source composition simply by fitting that transformation. Target feature distributions, label definitions and within-group coefficients may all change between sources. The positive transfer response does not prove a stable, shared underlying plant response. [Assumptions and limitations](../../THEORY.md#L168) · [Within-slope evidence](../../THEORY.md#L235)

## How can the team explain the estimator?

### Takeaway

Imagine that all training labels from one source are shifted upward by 2 t/ha. This changes an absolute-yield model's incentive to recognise that source. Every within-village yield difference from that source stays the same. RQ4 asks which training rule carries better information about field deviations to an unseen country. [Training objective](../../experiments/06_targets.py#L159)

### Cited findings

- An invented example illustrates a possible slope reversal. In source village A the three image feature readings are 1, 2, 3 and harvests are 6, 7, 8 t/ha. In B the readings are 7, 8, 9 and harvests 1, 2, 3. Within each place an extra feature unit goes with an extra tonne. Pooled ordinary least squares estimates −41/58 from the six raw observations (within cross-product +4, between −45, predictor sum of squares 58). Subtract each village’s means from features and yields and both sequences become −1, 0, +1 within both villages. The new slope is +1. Any intercept adjustment preserves the respective orders. The actual study uses many inputs and its finding is generally more modest than sign reversal. [Algebra underlying the example](../../THEORY.md#L110)
- The implemented `c` head, a regularised linear model, transforms source yields and satellite inputs, drops cells with fewer than three training fields and reselects its penalty. Imputation and quantile clipping occur after input centring. Changes in clipping mean the raw and centred pipelines can have different feature maps even if the nominal satellite representation is the same. At prediction time the published implementation uses features and group membership of other target fields to obtain the village-season mean of each satellite input. Target yields are needed only to score. This group-wise use of unlabelled target covariates is an inference assumption. [Inputs](../../experiments/06_targets.py#L71) · [Training](../../experiments/06_targets.py#L159) · [Preprocessing](../../crop/models.py#L83)
- Particularly informative ablation: for Galileo on the country split the mean pooled-centred rank is 0.185 raw, 0.252 with just yields centred at the village on the common `c`-eligible training rows, and 0.253 with both sides centred. For Galileo the sequence by centring group is 0.211 dataset, 0.234 region, 0.243 region-season, 0.253 village-season. The increment village over region-season is about 0.010 (p≈0.061), whereas the roughly 0.019 increment is village over region *without season*. [Centring ladder](../../THEORY.md#L199) · [Underlying table](../../results/13_centring_scale/pooled.csv)
- The score is one Spearman correlation across all eligible fields within a dataset after subtracting each cell’s observed and predicted means separately. Larger cells contribute more fields. A change in one cell’s prediction spread can change its pooled ranks while leaving every local pair in the same order. Agreement of the holdout result with a literal within-cell pair-order score would therefore substantiate the intuitive interpretation. [Score code](../../crop/scores.py#L88) · [Invariance](../../THEORY.md#L143)

### Inferences

- The between-dataset-only mechanism is stronger than the numerical evidence. For Galileo, dataset-level centring supplies about +0.026 of the +0.068 total. Coarser-than-village levels collectively supply much of the lift, and source-level heterogeneity clearly matters, but regional and seasonal variation remain relevant. The result is compatible with learning an inappropriate pooled mapping. [Centring ladder](../../THEORY.md#L199) · [Cross-source results and caveats](../../TRANSFER_PRINCIPLE.md#L98)

### Gaps

- Ordinary linear algebra does not establish that poor absolute-yield ranking in the new country arose solely from changes in the coefficients, since the actual pipelines differ in row selection, target feature preprocessing and fitted penalties. The ablations narrow the plausible explanations. The metric itself excludes a mere additive offset. [Pipeline scope](../../THEORY.md#L158) · [Common preparation and same rows](../../TRANSFER_PRINCIPLE.md#L20)

## What can the publication claim as a contribution?

### Takeaway

Focus on the crop-cut evidence connecting spatial evaluation, the training target and cross-country transfer of field-scale contrasts. Within-group demeaning, separate evaluation at different scales and training satellite models on grouped deviations under country holdout all have precedents. This is a targeted prior-art search, not a systematic novelty test. [Bell and Jones](https://doi.org/10.1017/PSRM.2014.7) · [Sherman et al.](https://www.nature.com/articles/s41467-026-68805-6)

### Cited findings

- Sherman et al. (2026) trained a satellite Ridge model on provincial HDI deviations from national means, found it predicted within-country variation better than training on levels (Results §2), and evaluated on disjoint countries, setting aside 35 countries for the final test (Methods §8). The authors explain that anchoring to the observed mean does not affect their within-country score (Methods §9). These facts directly correct the repository prior-art note saying their aim/design lacked unseen-country evaluation. Their targets are administrative socioeconomic outcomes and their metrics are R² and squared correlation, whereas this project concerns crop-cut fields and rank after village-season centring. [Sherman et al., Nature Communications](https://www.nature.com/articles/s41467-026-68805-6) · [Local summary needing correction](../../results/advisor_reports/part0.md#L53)
- Adjei’s 2026 preprint compares satellite representations for cross-country African maize yield estimation. It uses 6,404 observations over five countries, including administrative-centroid proxies for Nigeria. It reports negative leave-one-country-out R² for the feature/regressor combinations under its single-frame protocol. It poses a close benchmark for absolute yield and embeddings. Its paper does not report the village-season centring/rank comparison. [Adjei, full preprint §§III–V](https://arxiv.org/html/2605.08113v1)
- Jin et al. (2017) evaluated satellite maize yields in western Kenya at field, division and district scales and found red-edge inputs informative. Guo and Yang’s paper is now verifiable at the publisher, updating the local research note. It uses One Acre Fund data from 6,016 Kenyan field-years, compares remote-sensing predictors and embeddings and contrasts random, year and spatial holdouts. Same provider as part of the project. Exact farm overlaps would require record-level reconciliation. [Jin et al.](https://www.mdpi.com/2072-4292/9/9/931) · [Guo and Yang (2026)](https://www.mdpi.com/2624-7402/8/11/496)

### Inferences

- A credible sentence describes what was tested and measured, e.g. “We compared absolute and group-centred training for satellite-based ranking of measured smallholder maize yields in held-out countries and quantified how the result depended on the source pool and centring scale.” This remains a useful contribution with the precedents above. Its novelty is an empirical comparison at field scale in a specific cross-country application. [Target comparisons](../../experiments/06_targets.py#L1) · [Sherman et al.](https://www.nature.com/articles/s41467-026-68805-6) · [Adjei](https://arxiv.org/html/2605.08113v1)

### Gaps

- This review offers no universal priority claim or journal acceptance prediction. Independent survey programmes and countries could test practical generality; the existing village holdout in the same set of countries supplies a different kind of evidence. [Validation plan](../../TRANSFER_PRINCIPLE.md#L120)
