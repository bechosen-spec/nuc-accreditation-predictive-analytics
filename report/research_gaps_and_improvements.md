# Research Gaps and Improvements

| Weakness | Publication risk | Practical recommendation |
|---|---|---|
| Small or non-representative dataset | Limits statistical power and generalisability. | Add more programmes, institutions, disciplines, ownership types, and accreditation cycles. |
| Synthetic or simulated records | May inflate performance if labels follow the same rules used to create features. | Clearly disclose provenance and validate on real independent NUC accreditation records. |
| Class imbalance | Accuracy may hide poor minority-class performance. | Emphasise macro F1, balanced accuracy, per-class recall, and collect more DENIED examples. |
| Data leakage | Composite scores can encode the target. | Keep score-derived columns excluded and use pipelines for all preprocessing. |
| Overfitting | High internal performance may not transfer. | Use nested/repeated CV, external validation, and simpler baseline comparisons. |
| Weak external validity | Nigerian university diversity may not be captured. | Test across federal, state, and private universities and multiple geopolitical zones. |
| Lack of independent validation | Conference reviewers may question deployment readiness. | Hold out institutions or years not seen during model development. |
| Missing institutional diversity | Model may learn institution/programme artefacts. | Audit fairness and calibration by discipline, institution type, and year. |
| Missing explainability | Users may not trust recommendations. | Include SHAP, feature importance, and domain-expert review of explanations. |
| Inappropriate metrics | Accuracy alone is insufficient. | Report macro metrics, confusion matrices, calibration, ROC-AUC/PR-AUC, and uncertainty intervals. |
| Unsupported claims | Risk of overstating automation. | Present the tool as preliminary decision support, not a replacement for accreditation panels. |
