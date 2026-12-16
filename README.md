# Gym Members Workout Frequency: Optimizer Comparison

Comparative computational study of **Gradient Descent**, **Newton-Raphson**, and **BFGS** for L2-regularized logistic regression predicting whether a gym member works out **4+ days per week**.

## Overview
- **Dataset:** 973 gym member records, 15 columns (13 predictors, 41.9% positive class: 4+ days/week)
- **Split & Preprocessing:** 80/20 stratified split (779 train, 194 test) with standardized features and L2 regularization (`lambda = 0.0001`)
- **Fair Comparison Setup:** Zero initialization and identical stopping rule (`gradient norm < 1e-6`)

## Key Results
| Optimizer | Iterations | Time (ms) | Final Loss | Test Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gradient Descent | 1,000 | 126.35 | 0.284392 | 75.77% | 0.7179 | 0.6914 | 0.7044 |
| BFGS | 90 | 32.02 | 0.281795 | 76.29% | 0.7273 | 0.6914 | 0.7089 |
| Newton-Raphson | 14 | 3.70 | 0.281795 | 76.29% | 0.7273 | 0.6914 | 0.7089 |

- **Speed & Convergence:** Newton-Raphson converged in 14 iterations (3.70 ms)—roughly 34× faster than Gradient Descent—reaching the same minimum loss (0.281795) and 76.29% test accuracy as BFGS (90 iterations, 32.02 ms).
- **Top Predictor:** Experience level was the strongest positive driver of working out 4+ days per week.

## Limitations & Future Work
- Single dataset (973 rows) and single 80/20 split without cross-validation, plus single-run CPU timings.
- Future steps include k-fold cross-validation, testing higher-dimensional datasets with BFGS/L-BFGS, exploring stochastic/adaptive methods, and tuning classification thresholds.

## Author
Amina Tahir — [LinkedIn](https://www.linkedin.com/in/amina-tahir-profile) | [GitHub](https://github.com/aminatahir-0)

