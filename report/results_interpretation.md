# Results Interpretation

The final selected model, **Logistic Regression**, achieved test accuracy of 0.965 and macro F1-score of 0.965. This indicates strong internal predictive performance on the provided dataset.

These results should be presented as evidence for a preliminary accreditation-risk screening and decision-support system. They should not be described as replacing NUC accreditation experts, site visits, documentary review, or professional judgement.

The class distribution is DENIED: 3505, FULL: 10413, INTERIM: 8232. Because the DENIED class is smaller than the other classes, macro F1, balanced accuracy, recall, and per-class confusion-matrix results are more informative than accuracy alone.

Explainability outputs help identify variables that influenced predictions in the fitted model. They do not establish causation and should be validated with domain experts before being used for institutional policy decisions.
