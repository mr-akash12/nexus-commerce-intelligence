
# NEXUS 2.0 - Repeat Purchase Model Card

## Model Information
- Model: Original Logistic Regression
- Task: 90-day repeat purchase prediction
- Status: Research candidate - not production approved
- Feature count: 6
- Selection criterion: Validation PR-AUC

## Validation Performance
- PR-AUC: 0.022949
- Validation F1: 0.070103

## Test Performance
- PR_AUC: 0.008096
- ROC_AUC: 0.566591
- Precision: 0.038095
- Recall: 0.022599
- F1: 0.028369
- Accuracy: 0.993174

## Limitations
- Severe class imbalance
- Low repeat-purchase recall
- Limited historical observation period
- Single validation and test snapshot dates
- Model requires further validation before deployment

## Intended Use
Research and portfolio evaluation only. Not approved for automated customer targeting.
