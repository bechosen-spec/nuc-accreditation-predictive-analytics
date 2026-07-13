# Conference Paper Results

## Study objective
This analysis audits and reproduces the notebook for **Predictive Analytics for NUC Programme Accreditation Using Machine Learning: An AI-Based Decision Support System for Nigerian Universities**. The objective is to predict programme accreditation status as a preliminary decision-support signal, not as a replacement for expert NUC review.

## Dataset description
The dataset source is the local CSV bundled with the original project notebook: `nuc_dataset_22150_questionnaire_full.csv`. It contains 22,150 programme records, 62 raw columns, and 51 model-input features before encoding. The target is `actual_accreditation_status` with classes DENIED: 3505, FULL: 10413, INTERIM: 8232. No missing values and no duplicate records were detected.

## Proposed methodology
The pipeline excludes identifiers and leakage-risk composite score columns, stratifies the train-test split, fits all preprocessing inside scikit-learn pipelines, compares Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, class-weighted variants, and a soft Voting Ensemble, and selects the final model by cross-validated macro F1 and balanced accuracy.

## Preprocessing
Categorical predictors are one-hot encoded inside the model pipeline. Logistic Regression receives StandardScaler-transformed numeric predictors inside the pipeline. Tree-based methods receive raw numeric questionnaire features. The split is 80/20 with stratification and random seed 42.

## Model-development process
The original notebook trains Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and a soft Voting Ensemble. This refactor preserves those models, adds class-weighted checks, and uses three-fold stratified cross-validation on the training data.

## Evaluation strategy
Reported metrics include accuracy, balanced accuracy, macro precision, macro recall/sensitivity, macro specificity, macro F1, ROC-AUC, precision-recall AUC, Cohen's kappa, MCC, log loss, CV mean/standard deviation, and bootstrap 95% confidence intervals for macro F1.

## Results
The selected final model is **Logistic Regression** with test accuracy 0.965, macro F1 0.965, cross-validation macro F1 0.967 +/- 0.000, and ROC-AUC 0.997 where probability estimates are available.

## Explainability findings
Feature-importance and SHAP outputs identify the strongest questionnaire or contextual variables associated with accreditation-risk predictions. These should be interpreted as model explanations, not as proof of causal determinants.

## Decision-support system design
The system architecture begins with institutional self-study data, proceeds through validation, preprocessing, feature engineering, model evaluation, and explainability, and ends with accreditation-risk prediction, dashboard presentation, and recommended institutional interventions.

## Leakage audit
The notebook drops self_study_score and the component score columns before modelling. Those columns are plausible leakage variables because they encode the same accreditation scoring domains used to determine the target. The refactored pipeline keeps them excluded and applies one-hot encoding/scaling inside scikit-learn pipelines after the train-test split.

Notebook audit flags: `{
  "cell_count": 39,
  "uses_get_dummies_before_split": true,
  "uses_score_drop": true,
  "uses_stratified_split": true,
  "uses_cross_validation": false,
  "uses_openai_advisory": true
}`.

## Discussion
The high scores suggest that the questionnaire signals are strongly predictive within this dataset. However, if the records are synthetic or generated from deterministic scoring rules, performance may overstate real-world generalisation.

## Limitations
Key limitations include uncertain dataset provenance, possible synthetic data generation, lack of independent institutional validation, and the absence of true post-deployment evidence.

## Reproducibility information
Run `python paper_analysis/scripts/run_full_analysis.py` from the repository root after installing `paper_analysis/requirements.txt`.

## Recommended figures and tables for the paper
- Figure 01: Distribution of NUC accreditation outcomes in the study dataset.
- Figure 02: Missing-value profile for all variables.
- Figure 05: Pearson correlation heatmap for model input features.
- Figure 08: Held-out test macro F1-score comparison across candidate models.
- Figure 16: Normalised confusion matrix for the selected final model.
- Figure 17: One-vs-rest ROC curves for the selected final model.
- Figure 23: Feature-importance ranking for the selected final model.
- Figures 24-28: SHAP global and dependence explanations for influential predictors.
- Table 01: Dataset characteristics and audit summary.
- Table 08: Test-set performance metrics.
- Table 13: Final-model summary.
