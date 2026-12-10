# Adult Income prediction (NTI/ITIDA Machine Learning training)

- Dataset: UCI Adult / Census Income. Task: predict whether income is above a threshold (binary classification).
- Cleaning: missing-value imputation and label encoding for categorical columns.
- Class imbalance: handled with SMOTE (applied on the training set only).
- Scaling: standardized the numerical features.
- Models compared (six): Logistic Regression, Naive Bayes, KNN, Decision Tree, Random Forest, SVM.
- Metrics: accuracy, precision, recall, F1-score.
- Result: Random Forest and SVM gave the strongest performance.

Lesson: accuracy alone is misleading on imbalanced data, so I looked at precision, recall and F1 too.
