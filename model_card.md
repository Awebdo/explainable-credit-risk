# Model card (version 1.0)

**Model:** logistic regression (C=0.1) with preprocessing, threshold 0.18 on the score for bad risk.

**Intended use:** course demonstration of a tool that helps a loan officer. Not for real lending or automatic decisions.

**Users:** loan officers and course assessors.

**Data:** UCI German Credit, 1000 rows, 30% bad risk, 800 development and 200 test. Old data, amounts in DM. Age and personal status/sex are not model inputs.

**Threshold:** chosen on out-of-fold predictions using the dataset cost matrix (missed bad loan = 5, rejected good applicant = 1).

| Metric | Cross-validation | Test |
|---|---|---|
| Precision (bad) | 0.421 | 0.388 |
| Recall (bad) | 0.904 | 0.867 |
| F1 | 0.575 | 0.536 |
| Balanced accuracy | 0.686 | 0.640 |
| ROC-AUC | 0.777 | 0.807 |

Test confusion matrix: 58 true good, 82 false bad, 8 false good, 52 true bad. Average cost 0.61 (flagging everyone would cost 0.70).

**Fairness (test):** approval gap 0.027 by sex and 0.132 by age (25 or younger vs over 25). Gap in approval of truly good applicants: 0.000 by sex, 0.098 by age. The groups are small, so these are uncertain and do not prove the model is fair.

**Limitations:** 67% of test applicants are flagged; other features can act as proxies for age and sex; foreign worker status is still an input; cross-validation figures are optimistic because the same folds were used for tuning and threshold choice; scores are not checked for calibration; counterfactuals can need several difficult changes; explanations are not causal.

**Monitoring:** monthly PSI and flagged rate, group gaps every 3 months, recall and cost when outcomes arrive, human review before retraining.
