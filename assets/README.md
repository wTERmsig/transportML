# 2101-565 Data Analytics & Machine Learning in Transportation Engineering

Coursework from Chulalongkorn University, AY2025, reorganised as a reference library.
This README covers two things:

1. **What I learned**: a knowledge map I can come back to when consolidating everything I know about AI/ML.
2. **How to run it**: R labs and homework, plus the Python term project.

> Lab and exam R Markdown files started as the instructor's templates; my answers and code are filled in.
> The instructor's original handouts are not my work and are kept here only for study.

---

## Contents

| Folder | What it is | Language | Dataset |
|---|---|---|---|
| [`labs/01-hypothesis-testing`](labs/01-hypothesis-testing) | Parametric, non-parametric and nominal-data tests | R | course Excel files |
| [`labs/02-knn`](labs/02-knn) | k-nearest neighbours, bias-variance, CV, tuning k, nested CV | R / mlr | `mclust::diabetes` |
| [`labs/03-naive-bayes`](labs/03-naive-bayes) | Naive Bayes classifier | R / mlr | `mlbench::HouseVotes84` |
| [`labs/04-discriminant-analysis`](labs/04-discriminant-analysis) | LDA and QDA | R / mlr | `HDclassif::wine` |
| [`labs/05-svm`](labs/05-svm) | Support vector machines + hyperparameter search | R / mlr | `kernlab::spam` |
| [`labs/06-random-forest-xgboost`](labs/06-random-forest-xgboost) | Bagging, random forest, XGBoost, benchmarking | R / mlr | `mlbench::Zoo` |
| [`homework/hw1-statistical-tests`](homework/hw1-statistical-tests) | Kruskal-Wallis, nominal tests | R | InsectSpray, survey |
| [`homework/hw2-regularization`](homework/hw2-regularization) | Ridge, LASSO, elastic net | R / glmnet | Iowa crop yield |
| [`exams/midterm-loan-eligibility`](exams/midterm-loan-eligibility) | End-to-end classification: impute → features → tests → 5 models → benchmark | R / mlr | Dream Housing Finance loans |
| [`exams/final-pca-clustering`](exams/final-pca-clustering) | PCA, k-means, Gaussian mixture models | R / h2o / mlr | `my_basket` groceries |
| [`term-project-nyc-taxi`](term-project-nyc-taxi) | **NYC taxi fare regression: the portfolio piece** | Python | 418k NYC taxi trips |
| [`notes`](notes) | My Thai-language exam notes and cheat sheets | Markdown / R | — |

Each lab folder holds the `.Rmd` source, its data, and a `rendered/` HTML you can open without installing R.

---

## What I learned

### 1. Statistics before models
*`labs/01`, `homework/hw1`, `notes/01`*

- **Choose the test from the data type and the assumptions, not by habit.** Interval data that is normal with equal variances → t-test / ANOVA. Ordinal data, or a failed normality check → sign test, Wilcoxon, Mann-Whitney, Kruskal-Wallis. Counts in categories → chi-square goodness-of-fit or independence, or Fisher's exact test when expected counts are small.
- Check assumptions first: Shapiro-Wilk plus a Q-Q plot for normality, Levene's test for equal variance. A non-significant Shapiro-Wilk does not prove normality; it only fails to reject it.
- After a significant omnibus test, run a post-hoc test (Tukey, Dunn) to find *which* groups differ, and report an effect size, not just p.

### 2. The ML workflow (mlr in R → scikit-learn in Python)
*`labs/02`, `exams/midterm`*

- Same mental model in both libraries: **task** (data + target) → **learner** (algorithm) → **resampling** (CV) → **performance measure**.
- **Bias-variance trade-off.** Small k in kNN or a deep tree overfits; large k or a shallow tree underfits. CV error shows which side you are on; training error does not.
- **Hyperparameters are chosen by CV, never on the test set.** When the tuning itself must be evaluated, use **nested CV**: the inner loop tunes, the outer loop estimates performance (`labs/02-knn`).
- Any preprocessing step that learns from data (scaling, imputation, feature selection) is part of the model and must run **inside** each fold. In mlr that means a wrapper; in sklearn, a `Pipeline`. Fitting a scaler on all data before CV leaks the validation folds into training.

### 3. Classification algorithms
*`labs/02-05`, `notes/03-10`*

| Algorithm | Core idea | Use when | Watch out for |
|---|---|---|---|
| kNN | majority vote of the k closest points | small, low-dimensional, numeric data | needs scaling; slow at predict time; curse of dimensionality; categorical features are awkward |
| Naive Bayes | Bayes' rule assuming features are independent given the class | categorical/text data, very fast baseline | probabilities are poorly calibrated when features are correlated |
| LDA / QDA | Gaussian class densities: shared covariance (LDA, linear boundary) vs per-class (QDA, quadratic) | continuous predictors, roughly normal | QDA needs many rows per class; LDA doubles as dimensionality reduction |
| SVM | maximum-margin hyperplane; kernels for non-linear boundaries | medium data, clear margins | tune C and the kernel parameter together; scaling matters; slow on large n |
| Decision tree | recursive splits that maximise purity | interpretability | high variance; prune with the complexity parameter `cp` |
| Random forest | bagging + random feature subsets, averaged | strong default on tabular data | OOB error is a free validation estimate; less interpretable |
| XGBoost | gradient boosting: each tree fits the previous trees' errors | best accuracy on tabular data | many hyperparameters; learning rate and number of rounds trade off against each other |

- **Metrics follow the business cost, not accuracy by default.** Midterm insight: for loan approval, sensitivity (not rejecting good borrowers) matters more for revenue. Specificity still has to stay acceptable, because it controls bad-loan (NPL) risk.
- Benchmark several learners on the **same** resampling splits (repeated CV) before claiming one is better.

### 4. Regression and regularisation
*`homework/hw2`, `term-project`*

- Ridge (L2) shrinks all coefficients and handles collinearity. LASSO (L1) can set coefficients to exactly zero, so it also selects features. Elastic net mixes the two with α.
- λ (and α for elastic net) are tuned by CV over a parameter set, then the three are benchmarked on the same folds. Inspect the coefficient path plot to see which variables survive as λ grows.
- Polynomial features let a linear model fit curvature. They grow as O(p²), so expand only the numeric columns.

### 5. Unsupervised learning
*`exams/final`*

- **PCA**: standardise first. Choose the number of components by eigenvalue ≥ 1, cumulative variance explained, or the scree-plot elbow, and say which rule you used.
- **k-means**: choose k with internal indices (pseudo-F / Calinski-Harabasz, Davies-Bouldin) under CV. **GMM** gives soft cluster memberships and handles elliptical clusters, and BIC chooses the number of components.

### 6. Applied to transport: the term project
*`term-project-nyc-taxi`*

- **Domain knowledge beats algorithm choice.** Haversine distance alone explains most of the fare. Airport flags, local-time rush/night windows and the 2012 TLC fare increase each add signal that no hyperparameter search can find.
- **Real data is dirty.** Coordinates at (0, 0), lat/lon entered in swapped order, negative fares. Training rows can be dropped, but test rows cannot: every key still needs a prediction, so repair what you can and impute the rest.
- **Engineering discipline.** The v2 rework moved one-off scripts into a tested package: preprocessing inside pipelines, a holdout set the tuning never sees, and a selection rule that keeps the defaults when tuning makes things worse. See its [README](term-project-nyc-taxi/README.md) and [CHANGELOG](term-project-nyc-taxi/CHANGELOG.md).

---

## How to run

### R labs, homework and exams

Requirements: **R ≥ 4.3** and RStudio (or Quarto / `rmarkdown` from the command line).

```r
install.packages(c(
  "tidyverse", "readxl", "knitr", "kableExtra", "formatR", "scales",
  "mlr", "parallelMap", "caret", "class", "kernlab", "randomForest", "xgboost",
  "glmnet", "plotmo", "rpart.plot", "mclust", "mlbench", "HDclassif", "FSelectorRcpp",
  "h2o", "factoextra", "fpc", "clusterSim",
  "BSDA", "coin", "DescTools", "FSA", "rcompanion", "rstatix", "nonpar", "Kendall",
  "Hmisc", "moments", "corrplot", "ggpubr", "ggbeeswarm", "ggmosaic", "DiagrammeR", "tidytext"
))
```

Render a document **from its own folder**, because data paths are relative (`./Data/...`, `iowa.csv`):

```bash
cd assets/labs/01-hypothesis-testing
Rscript -e 'rmarkdown::render("parametric-tests.Rmd", output_dir = "rendered")'
```

`mlr` is in maintenance mode (its successor is `mlr3`). It still installs from CRAN, but expect deprecation warnings.

### Python term project

```bash
cd assets/term-project-nyc-taxi
pip install -e ".[dev,map]"
pytest                 # unit tests + end-to-end smoke test on the sample CSVs
taxifare run           # full pipeline on data/raw
```

The full instructions are in [`term-project-nyc-taxi/README.md`](term-project-nyc-taxi/README.md).

---

## Known gaps

- `labs/02-knn/knn.Rmd` references 14 figures in `images/`, but only 4 were saved with the lab. The rendered HTML still shows all of them.
- `exams/final-pca-clustering/final-exam.Rmd` references 9 screenshots that were never committed, and only parts of the template are answered.
- `homework/hw1-statistical-tests/rendered/hw1-returned.html` is the copy returned after grading. `hw1.html` is my own render.
