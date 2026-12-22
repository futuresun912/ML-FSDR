# Multi-Label Feature Space Dimension Reduction

Train eight linear projections or select original columns using READER and MLSF with a shared binary relevance ridge classifier in MATLAB or GNU Octave. The bundled Enron example, all eight projection algorithms and the tests run without external toolboxes. The original four-argument `FSDR` call and the column-per-example label layout are preserved.

## Quick start

Run these commands from the project root. Use only this project's paths to avoid collisions with other MATLAB projects that define `BR` or `Evaluation`.

~~~matlab
load('data/enron.mat','data','target')
opts = struct('alg','opls','dim',50,'gamma',1,'lambda',0.1);
tr = 1:1300;
te = 1301:size(data,1);
[Yt,scores,model] = FSDR(data(tr,:),target(:,tr),data(te,:),opts);

% Reuse the fitted projection, centering and ridge coefficients.
same = FSDR_predict(model,data(te,:));
assert(isequal(Yt,same))
addpath('eval')
[exact,hamming,macroF1,microF1] = Evaluation(Yt,target(:,te));
~~~

For a separate training step use `model = FSDR_fit(X,Y,opts)`. X has N rows and D columns, Y contains L binary rows and N columns, and Xt has Nt rows and D columns. Both returned arrays have shape L × Nt. Scores are linear predictions and can lie outside [0,1]. Features may be sparse. All centering, projections and decision thresholds are fitted using training examples only.

Run `demo` for five-fold PCA on Enron. The supplied `demo.m` shares its name with a built-in example launcher, so Octave may print a shadowing warning. Its summary reports means and standard errors. The variable `stdResults` retains the previous standard-error convention.

## Select original columns

~~~matlab
load('data/enron.mat','data','target')
X = data(1:1200,:);
Y = double(target(:,1:1200)>0);
U = data(1201:1300,:);           % optional unlabeled training rows
T = data(1301:end,:);            % held out
order = FSDR_select(X,Y,'reader_stable',U);
opts = struct('alg','reader_stable','dim',50,'unlabeled',U,'threshold','holdout');
[H,S,m] = FSDR(X,Y,T,opts);
assert(isequal(m.columns,order(1:50)))
[ranked,groups] = FSDR_select(X,Y,'mlsf');
disp(nnz(groups.coefficients))
~~~

[FSDR_select](FSDR_select.m) returns all D column indices. Reuse one order across budgets within the **same training fold**. The classifier receives only the first `dim` columns when 0 < dim < D. `model.columns` records these indices and `model.U` is a sparse selection matrix. Passing held-out rows as unlabeled training data would change the protocol.

- `reader` uses the READER Algorithm 2 ridge initialization with two updates and seed 2017. `reader_stable` combines two ridge scales with dispersion ranks and shares the graph computation. Comparable feature units matter for the dispersion term.
- `mlsf` runs MLSF grouping and Lasso with one group per ten labels, rounded up. The global ranking by coefficient row norm is an adaptation for a common column budget. Zero scores can fill the budget. The group assignments and the original sparse coefficients are returned separately. Use [MLC_Matlab](https://github.com/futuresun912/MLC_Matlab) for full group-specific prediction.

The bundled MATLAB routines use [READER 3e5be64](https://github.com/futuresun912/READER/tree/3e5be64f8da5b03a658b6249e83c44c233819feb) and [MLSF 5f360d0](https://github.com/futuresun912/MLSF/tree/5f360d03d634f8e65d69be00be1d998a7fb346f8). READER's path setup was removed to isolate these functions in `private/`. No external checkout is needed. See the BibTeX entries below.

### Fit a sequence of feature budgets

~~~matlab
[models,order] = FSDR_path(X,Y,[50 100 200 400],'reader_stable',U);
[H,S,Z] = FSDR_predict(models{2},T);
assert(isequal(Z,T(:,order(1:100))))
~~~

[FSDR_path](FSDR_path.m) shares one ranking for the same labeled and optional unlabeled training rows. It also shares the leading Cholesky blocks of nested ridge systems when the number of coefficients fits in sample space. Wide systems and the full input use the regular ridge solver. The cell array follows the requested order, including repeated budgets. The default penalty is 0.1 (optional sixth argument) and the cutoff is fixed at 0.5. For learned cutoffs, use `FSDR_fit` so that selection is repeated inside each calibration split. An optional third output from `FSDR_predict` gives the design before the intercept.

On the five fixed Enron folds, [benchmark_path](tests/benchmark_path.m) compared four separate fits with a shared fit for each of `reader`, `reader_stable` and `mlsf`. All 1,082,472 binary decisions agreed. [Summed times](tests/path_timings.csv) for training and prediction were 213.68 s and 45.17 s (4.73×) on a shared machine. This comparison is specific to the four budgets above. It does not measure one-model latency.

For multiple classifiers using the same outer-fold columns, see the companion [MLC_Matlab example](https://github.com/futuresun912/MLC_Matlab/blob/master/tests/benchmark_selection.m). Both repositories ship identical Enron input matrices.

## Options

| Field | Default | Meaning |
|---|---|---|
| `alg` | `'pca'` | `pca`, `lpp`, `mlsi`, `mlda`, `mddm`, `hsl`, `cca`, `opls`, `reader`, `reader_stable` or `mlsf` |
| `dim` | 50 | Requested dimension. Values below 1 or at least D bypass reduction and train ridge BR directly. |
| `gamma` | 1 | Nonnegative shift of the generalized eigenproblem. A positive value is recommended. |
| `beta` | 0.5 | MLSI label weight in [0,1] |
| `lambda` | 0.1 | Positive ridge parameter. The intercept is penalized as in the original code. |
| `threshold` | 0.5 | Scalar, per-label vector, or `'cv'`, `'holdout'`, `'balanced'` or `'jointcv'` |
| `unlabeled` | `[]` | Optional extra training rows of width D for READER only |
| `optw` | KNN, k = 10, cosine | Graph options for LPP and HSL. The top-level default follows the original demo. When a custom struct omits k or WeightMode, the graph helper uses 5 or HeatKernel respectively. |

**Optional calibration.** Setting `opts.threshold = 'cv'` triggers three inner folds with seed 17. Each inner fit recomputes the feature projection and ridge weights. The threshold maximizing pooled inner micro-F1 on the grid 0.50 to 0.05 by −0.025 is used after retraining on all training rows. Ties favor the higher threshold. Calibration adds training cost and can reduce exact match or Hamming accuracy. Constant training labels are always predicted at their observed value.

**Joint holdout tuning.** Set `opts.threshold='holdout'` to reserve the first of the same three inner folds. The inner projection or column ranking is fitted once, without the reserved rows. Compare the supplied ridge penalty with 0.01, 0.1, 1 and 10 times the mean squared column norm of the training representation, omitting nonpositive or nonfinite candidates. Each candidate uses the same threshold grid as CV. Maximize the equally weighted mean of exact match, Hamming score, Macro-F1 and Micro-F1. Ties favor the earlier penalty and then the larger cutoff. Refit on all training rows. The model exposes `lambda` and `threshold`. Numeric thresholds and `'cv'` keep the supplied penalty.

**Label-specific cutoffs.** `'balanced'` starts with the holdout grid. For each label, it scores changing just that cutoff under the same four metrics. It shrinks each change by m/(m+5), where m is the smaller validation class count. A half or full joint step is accepted only if it improves validation utility. Constant training labels retain their observed values.

**Joint cross-validation.** `'jointcv'` repeats the holdout search on all three inner partitions. It averages the four-metric utility equally across folds at each scale and cutoff. Scales with invalid penalties in any fold are excluded. The final fit uses the arithmetic mean of the three penalties for the chosen scale. The original `'cv'` remains a fixed-penalty, Micro-F1-only option.

## Numerical choices

- OPLS, CCA, MDDM and MLDA use a thin SVD on a label-sized factor. CCA projects onto the centered label column space, including when the label covariance is singular. MLDA computes label cosine similarities directly and gives zero row weight to examples with no positive label.
- Generalized problems use symmetric whitening. With zero regularization a rank-revealing solve restricts the metric to its positive subspace. Largest-magnitude eigenvalues retain the original convention, including for graph objectives. The projection contains only numerically nonzero directions, so `model.dimension` can be smaller than requested. A zero-rank projection yields an intercept-only fit.
- Duplicate binary neighborhood queries can share a distance search. Candidate rows stay in their original order. Short, dense graphs use a whitened data matrix to avoid a second large solve.
- Sparse Gram objectives can use a dense training copy at 5% density or above if the copy fits in 32 MiB. Other sparse designs use algebraic centering. Very wide designs use a row-space solve unless a direct label factor is cheaper. BR factors the smaller primal or dual ridge system. The implementation still needs dense covariance or row Gram storage for several objectives.
- For ordinary KNN, the graph uses blocked exact distances, reuses dot products and retains sparse edges. As in the original implementation, cosine weighting uses Euclidean neighbors unless `bNormalized` is set. By default k+1 candidates are selected before removing self edges. For duplicate inputs set `opts.optw.strictK = true` to exclude the self index first. Neighborhood sizes are capped by available examples. k = 0 constructs a complete graph and requires quadratic storage. Negative affinities are clipped at zero to keep degrees nonnegative. Directed `bTrueKNN` is rejected. Supervised and semi-supervised graphs use the supplied `constructW` helper. For supervised KNN, choose k below the size of the smallest training group in every fold.
- Each F1 metric counts positive labels. Empty denominators contribute zero. Hamming score is label-wise accuracy. Exact match requires all labels correct for an example.

## Reproducible checks

~~~matlab
addpath('tests')
test_fsdr()
[fixed,predictions] = benchmark_fsdr('fixed');
calibrated = benchmark_fsdr('cv');
~~~

The tests independently construct all eight full eigenproblems, compare ridge scores on dense and sparse inputs, exercise wide and singular systems and verify calibration, graph ties and metrics. The benchmark accepts a second argument naming a new CSV file. Its output columns are algorithm index, fold, seconds, exact match, Hamming score, Macro-F1, Micro-F1 and median threshold. The third and fourth outputs contain per-label thresholds and ridge penalties. Prediction tensor axes are labels, examples and algorithms in the order below.

### Choosing a calibration method

~~~matlab
[rows,H,cutoffs,penalties] = benchmark_fsdr('jointcv');
balanced = benchmark_fsdr('selection_balanced');
[elapsed,pred,orders] = benchmark_path();
% Optional companion checkout, used only to read the six extra datasets
results = benchmark_transfer('../MLC_Matlab');
~~~

The [Enron results](tests/calibration_results.csv) use the same five folds at dimension 50. The [additional results](tests/transfer_results.csv) cover Flags, Emotions, Image, CAL500, Yeast and Scene. Each uses min(50, floor(D/2)) dimensions and all available rows. Seed 73 determines the five outer folds, except for Image's predefined split. Each row averages the eight projections and folds within each dataset and then weights datasets equally. The `selection_` modes in the Enron CSV use the three selectors separately.

| Panel | Calibration | Exact match | Hamming score | Macro-F1 | Micro-F1 |
|---|---|---:|---:|---:|---:|
| Enron | holdout | 0.10517 | 0.94030 | 0.15373 | 0.53776 |
| Enron | balanced | 0.11017 | 0.94017 | 0.16112 | 0.53630 |
| Enron | jointcv | 0.10913 | 0.94146 | 0.15165 | 0.53683 |
| Six additional datasets | holdout | 0.22512 | 0.79687 | 0.52077 | 0.63467 |
| Six additional datasets | balanced | 0.21838 | 0.78930 | 0.51734 | 0.62452 |
| Six additional datasets | jointcv | 0.22847 | 0.79667 | 0.52273 | 0.63559 |

The faster `holdout` uses one inner split. On the six additional datasets, `jointcv` improved three mean metrics and slightly reduced Hamming score. `balanced` improved Enron exact match and Macro-F1 relative to `holdout`, with lower averages on the six additional datasets. These are exploratory toolbox comparisons. Choose a mode using only training data for a new task. The original default cutoff of 0.5 is unchanged.

### Earlier Enron benchmarks

Run `benchmark_fsdr(mode)` for any of the five modes in [feature_results.csv](tests/feature_results.csv). Each mode uses all five fixed folds, dimension 50, and a fresh training fit. The first three rows average the same eight projections. The final three show individual selectors with `selection_holdout`. Use `selection` for the fixed-threshold selector controls.

| Method | Exact match | Hamming score | Macro-F1 | Micro-F1 |
|---|---:|---:|---:|---:|
| fixed | 0.09944 | 0.93950 | 0.13997 | 0.48633 |
| cv | 0.09995 | 0.93559 | 0.16508 | 0.51977 |
| holdout | 0.10517 | 0.94030 | 0.15373 | 0.53776 |
| reader + holdout | 0.05052 | 0.93995 | 0.12365 | 0.54391 |
| reader_stable + holdout | 0.11513 | 0.94969 | 0.12513 | 0.58730 |
| mlsf + holdout | 0.00470 | 0.92877 | 0.08634 | 0.49485 |

The joint holdout setting improved three means over CV, while CV retained the higher Macro-F1. On GNU Octave 9.4.0 the fixed and CV modes reproduced all 1,443,296 binary decisions from [the preceding release](https://github.com/futuresun912/ML-FSDR/tree/5191d8981a16c96134984b68b4facf74ff8cbb27). Two additional timed passes over all 40 projection fits alternated the order. Holdout took 19.79 and 18.92 seconds versus 33.24 and 34.81 for CV. These time comparisons include the change of objective and the reduction in inner fits. They are separate from the shared-load CSV timings. These selector experiments use no extra unlabeled examples. They measure common-budget ridge prediction, not the original papers' protocols.

### Historical Enron results

The comparison uses all 1,702 examples, 1,001 features and 53 labels, [five fixed folds](tests/enron_folds.csv), dimension 50 and the defaults above. [All fold records](tests/enron_results.csv) include separate calibration timings and scores. Reference predictions and timings come from [the original e2f43d0 revision](https://github.com/futuresun912/ML-FSDR/tree/e2f43d0b5bbcc62a067177783848a36f9d95224e). The original MLDA required toolbox routines for cosine distance and squareform, reproduced in the Octave comparison using normalized dot products and symmetric matrix indexing. No accuracy results from the cited research papers enter this comparison.

The default path matched all **721,648** reference binary decisions. The table reports seconds per fold and unweighted fold means. The last two columns show the separate optional calibration run.

| Method | Old s | New s | Exact | Hamming | Macro-F1 | Micro-F1 | CV macro | CV micro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PCA | 0.182 | 0.185 | 0.08166 | 0.95255 | 0.09313 | 0.51535 | 0.14317 | 0.59617 |
| OPLS | 0.815 | 0.120 | 0.10988 | 0.93044 | 0.19868 | 0.47572 | 0.20028 | 0.47574 |
| MLSI | 1.129 | 0.309 | 0.12221 | 0.95260 | 0.11211 | 0.54678 | 0.15533 | 0.59385 |
| HSL | 1.050 | 0.540 | 0.11223 | 0.93867 | 0.11910 | 0.47043 | 0.12759 | 0.48048 |
| LPP | 1.759 | 0.652 | 0.06228 | 0.94428 | 0.09332 | 0.44221 | 0.12637 | 0.51012 |
| CCA | 0.566 | 0.134 | 0.10871 | 0.93106 | 0.19860 | 0.47993 | 0.19787 | 0.47987 |
| MLDA | 0.724 | 0.167 | 0.08872 | 0.91325 | 0.16616 | 0.41168 | 0.16616 | 0.41168 |
| MDDM | 0.165 | 0.040 | 0.10987 | 0.95317 | 0.13866 | 0.54851 | 0.20385 | 0.61024 |

Across the eight methods, calibration changed mean exact match from 0.09944 to 0.09995, Hamming accuracy from 0.93950 to 0.93559, Macro-F1 from 0.13997 to 0.16508 and Micro-F1 from 0.48633 to 0.51977. These are descriptive averages over the eight algorithms on one dataset. For example, LPP trades exact match for F1, and CCA has slightly lower F1.

In the previous release the 40 training and prediction calls totaled 31.95 s in the baseline, 10.73 s with fixed thresholds and 65.62 s with calibration. Times exclude loading and evaluation. Measurements used GNU Octave 9.4.0 with one OpenBLAS thread on shared Linux hardware, so individual timings vary. PCA was slightly slower in this run. A second run reversed the order of the two fixed-threshold versions. With additional guards for constant inputs and degenerate projection norms, the repeat gave the same decisions and thresholds for all three configurations. Total times in that repeat were 40.53 s, 18.60 s and 38.97 s respectively. The supplied outer split IDs are shared across platforms. Inner calibration splits can differ because MATLAB and Octave use different random streams.

## Algorithm references

[1] Principal Component Analysis (PCA)
Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. Philosophical Magazine, 2(11), 559-572.

[2] Locality Preserving Projections (LPP)
He, X., & Niyogi, P. (2003, December). Locality preserving projections. In NIPS (Vol. 16, No. 2003).

[3] Multi-label informed Latent Semantic Indexing (MLSI)
Yu, K., Yu, S., & Tresp, V. (2005, August). Multi-label informed latent semantic indexing. In Proceedings of the 28th annual international ACM SIGIR conference on Research and development in
information retrieval (pp. 258-265). ACM.

[4] Multi-label Linear Discriminant Analysis (MLDA)
Wang, H., Ding, C., & Huang, H. (2010, September). Multi-label linear discriminant analysis. In European Conference on Computer Vision (pp. 126-139). Springer Berlin Heidelberg.

[5] Multilabel Dimensionality reduction via Dependence Maximization (MDDM)
Zhang, Y., & Zhou, Z. H. (2010). Multilabel dimensionality reduction via dependence maximization. ACM Transactions on Knowledge Discovery from Data (TKDD), 4(3), 14.

[6] Hypergraph Spectral Learning (HSL)
Sun, L., Ji, S., & Ye, J. (2008, August). Hypergraph spectral learning for multi-label classification. In Proceedings of the 14th ACM SIGKDD international conference on Knowledge discovery and data mining (pp. 668-676). ACM.

[7] Canonical Correlation Analysis (CCA)
Hotelling, H. (1936). Relations between two sets of variates. Biometrika, 28(3/4), 321-377.

[8] Orthonormalized Partial Least Squares (OPLS)
Worsley, K. J., Poline, J. B., Friston, K. J., & Evans, A. C. (1997). Characterizing the response of PET and fMRI data using multivariate linear models. NeuroImage, 6(4), 305-319.

## Citing these methods

Please cite the corresponding papers when using a method.

~~~bibtex
@article{sun2017reader,
  author  = {Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title   = {{READER}: Robust Semi-Supervised Multi-Label Dimension Reduction},
  journal = {IEICE Transactions on Information and Systems},
  year    = {2017},
  volume  = {E100-D},
  number  = {10},
  pages   = {2597--2604},
  doi     = {10.1587/transinf.2017EDP7184},
  url     = {https://doi.org/10.1587/transinf.2017EDP7184}
}

@inproceedings{sun2016mlsf,
  author    = {Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title     = {Multi-Label Classification with Meta-Label-Specific Features},
  booktitle = {2016 23rd International Conference on Pattern Recognition ({ICPR})},
  year      = {2016},
  pages     = {1612--1617},
  publisher = {IEEE},
  address   = {Cancun, Mexico},
  doi       = {10.1109/ICPR.2016.7899867},
  url       = {https://doi.org/10.1109/ICPR.2016.7899867}
}
~~~
