# Methodology and Equations

The study models NUC accreditation outcome prediction as a supervised multiclass classification task. Each programme record is represented by questionnaire and contextual predictors, while `actual_accreditation_status` is the target label. Identifiers and composite scoring columns are removed before training to reduce memorisation and leakage risk.

Candidate algorithms used in the project are Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and a soft Voting Ensemble. Mathematical definitions for only these methods and the reported metrics are saved in `paper_analysis/equations/` as plain text and LaTeX.

The final model is selected using three-fold stratified cross-validation on the training partition and confirmed on a held-out test set. Macro-averaged metrics are emphasised because the classes are not perfectly balanced.

## Leakage control
All one-hot encoding, scaling, and model fitting are wrapped in scikit-learn pipelines. The held-out test set is not used to fit preprocessing transformations, feature encoders, model parameters, or class weighting.

See `../equations/all_equations_latex.tex` and `../equations/all_equations_plain_text.txt`.
