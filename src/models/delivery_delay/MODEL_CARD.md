# NEXUS 2.0 — Delivery Delay Prediction

## 1. Project Overview

The Delivery Delay Prediction module is an ML research component of NEXUS 2.0, an AI-powered Commerce Intelligence and Predictive Analytics Platform.

The objective is to predict whether an e-commerce order will be delivered later than its estimated delivery date.

## 2. Business Problem

Late deliveries negatively affect customer satisfaction and operational efficiency.

This module explores whether historical order, customer, seller, product and delivery-estimate information can help identify potentially delayed orders.

## 3. Dataset

Source: Brazilian E-Commerce Public Dataset by Olist.

Dataset characteristics:
- Extracted eligible orders: 96,456
- On-time orders: 88,630
- Late orders: 7,826
- Overall late-delivery rate: 8.11%

Target definition:
- 1 = Actual delivery timestamp is later than estimated delivery timestamp.
- 0 = Actual delivery timestamp is earlier than or equal to estimated delivery timestamp.

Undelivered orders and records without required timestamps were excluded.

## 4. Prediction Point

The proposed prediction point is immediately after order approval.

All features must be verified as available at that point before operational deployment.

Actual delivery timestamps and other post-delivery information are excluded from model features.

## 5. Feature Engineering

The model uses 24 engineered input features before preprocessing.

Feature groups:

### Order and Product Features
- Item count
- Seller count
- Total product value
- Total freight value
- Average item price
- Product category count
- Average product weight

### Customer and Seller Features
- Customer state
- Customer city
- Seller state
- Seller city

### Time Features
- Purchase hour
- Purchase day of week
- Purchase month
- Purchase week
- Estimated delivery days
- Approval delay

Additional engineered features:
- Multi-item order indicator
- Multi-seller order indicator
- Cyclical time encodings
- Log-transformed skewed numerical variables

Preprocessing:
- Numerical median imputation
- Standard scaling
- Categorical most-frequent imputation
- One-hot encoding
- Minimum category frequency of 20

## 6. Train, Validation and Test Strategy

Chronological splitting was used to reduce temporal leakage.

| Dataset | Records | Late Rate |
|---|---:|---:|
| Train | 67,519 | 9.03% |
| Validation | 14,468 | 5.34% |
| Test | 14,469 | 6.61% |

The preprocessing pipeline was fitted on training data only.

## 7. Models Evaluated

Three classification algorithms were compared:

1. Logistic Regression
2. Random Forest
3. XGBoost

Validation PR-AUC:

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.152269 | 0.754938 |
| XGBoost | 0.126349 | 0.701865 |
| Random Forest | 0.114907 | 0.680504 |

Logistic Regression was selected based on the highest validation PR-AUC.

## 8. Threshold Optimization

The default classification threshold of 0.50 was compared with alternative thresholds using validation data.

Selected threshold: 0.57

Validation results at selected threshold:

- Precision: 16.82%
- Recall: 40.62%
- F1 Score: 0.2379

Threshold selection used validation data only.

## 9. Final Test Evaluation

Final test results at threshold 0.57:

| Metric | Result |
|---|---:|
| PR-AUC | 0.106982 |
| ROC-AUC | 0.639203 |
| Precision | 12.53% |
| Recall | 19.02% |
| F1 Score | 0.1511 |
| Accuracy | 85.87% |

Confusion matrix:

| Actual / Predicted | On-time | Late |
|---|---:|---:|
| On-time | 12,242 | 1,270 |
| Late | 775 | 182 |

The model identified 182 of 957 actual late deliveries and missed 775.

The results indicate limited generalization on the later test period.

## 10. Error Analysis

### Monthly Analysis

The August 2018 test period had the highest observed late-delivery rate.

| Month | Actual Late Rate | False Negatives |
|---|---:|---:|
| June 2018 | 1.07% | 14 |
| July 2018 | 4.48% | 212 |
| August 2018 | 10.39% | 549 |

August accounted for approximately 71% of all test false negatives.

### Geographic Analysis

Customer-state analysis:
- São Paulo (SP) contributed 599 false negatives.
- Rio de Janeiro (RJ) contributed 379 false positives.

Seller-state analysis:
- São Paulo (SP) contributed 628 false negatives.
- São Paulo also contributed 862 false positives.

These are diagnostic observations, not causal conclusions.

## 11. Permutation Feature Importance

Permutation importance was calculated on a reproducible sample of 3,000 test observations.

Top features:

1. Estimated delivery days
2. Average item price
3. Total product value
4. Customer state MG
5. Seller count
6. Purchase week
7. Customer state PR
8. Multi-seller order
9. Customer state RS
10. Seller state SP

Importance values represent changes in PR-AUC after feature permutation.

This analysis is diagnostic and was not used for model selection.

## 12. Limitations

1. Test PR-AUC and ROC-AUC are lower than validation results.
2. The model misses a substantial proportion of actual late deliveries.
3. Late-delivery prevalence changes considerably across test months.
4. State-level analysis contains groups with small sample sizes.
5. Historical data ends in 2018 and does not represent current logistics conditions.
6. Prediction-time availability of all order and seller features requires further verification.
7. Feature importance does not establish causal relationships.

## 13. Future Improvements

- Investigate temporal distribution shift.
- Validate features against the actual prediction timestamp.
- Explore richer historical seller and route-level features.
- Evaluate alternative models using a new training and validation design.
- Test calibration and operational thresholds on future validation periods.
- Conduct fresh external or time-based validation before deployment.

The existing test dataset must not be reused for model tuning.

## 14. Model Status

Status: Research Candidate — Not Production Approved

This model is an experimental portfolio component. It should not be represented as a reliable operational delivery prediction system.

## 15. Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SciPy
- Joblib
- PostgreSQL
- CSV-based analytical artifacts

## 16. Project Artifacts

Important files:

- `src/models/delivery_delay/data_loader.py`
- `src/models/delivery_delay/eda.py`
- `src/models/delivery_delay/feature_engineering.py`
- `src/models/delivery_delay/prepare_data.py`
- `src/models/delivery_delay/train_models.py`
- `src/models/delivery_delay/optimize_threshold.py`
- `src/models/delivery_delay/evaluate_final_model.py`
- `src/models/delivery_delay/error_analysis.py`
- `src/models/delivery_delay/feature_importance.py`

Evaluation outputs:

- `artifacts/delivery_delay/models/final_test_evaluation.json`
- `artifacts/delivery_delay/models/optimal_threshold.json`
- `artifacts/delivery_delay/error_analysis/monthly_errors.csv`
- `artifacts/delivery_delay/error_analysis/customer_state_errors.csv`
- `artifacts/delivery_delay/error_analysis/seller_state_errors.csv`
- `artifacts/delivery_delay/error_analysis/permutation_feature_importance.csv`
