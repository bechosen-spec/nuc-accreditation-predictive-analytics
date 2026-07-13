#!/usr/bin/env python3
"""Reproducible audit and paper artifact generator for the NUC accreditation notebook."""

from __future__ import annotations

import json
import math
import os
import platform
import random
import textwrap
import warnings
from pathlib import Path

import joblib

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/codex_matplotlib_cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    cross_val_score,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "nuc_dataset_22150_questionnaire_full.csv"
FIG_DIR = ROOT / "figures"
TABLE_DIR = ROOT / "tables"
EQ_DIR = ROOT / "equations"
RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"
NOTEBOOK_PATH = ROOT / "notebooks" / "NUC_Accreditation_Model.ipynb"

TARGET = "actual_accreditation_status"
IDENTIFIER_COLS = ["programme_id", "institution_name", "programme_name"]
LEAKAGE_SCORE_COLS = [
    "self_study_score",
    "academic_score",
    "staffing_score",
    "physical_facilities_score",
    "library_score",
    "funding_score",
    "research_score",
]
DROP_COLS = IDENTIFIER_COLS + LEAKAGE_SCORE_COLS + [TARGET]
CLASS_ORDER = ["DENIED", "FULL", "INTERIM"]


def ensure_dirs() -> None:
    for directory in [FIG_DIR, TABLE_DIR, EQ_DIR, RESULTS_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def write_csv(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(TABLE_DIR / f"{stem}.csv", index=False)


def pct(values: pd.Series) -> pd.Series:
    return values / values.sum() * 100


def specificity_macro(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    specs = []
    for i in range(len(labels)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        specs.append(tn / (tn + fp) if (tn + fp) else np.nan)
    return float(np.nanmean(specs))


def bootstrap_ci(y_true, y_pred, metric_func, n_boot=300):
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(y_true)
    values = []
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            values.append(metric_func(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    if not values:
        return np.nan, np.nan
    return tuple(np.percentile(values, [2.5, 97.5]))


def one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, numeric),
            ("cat", one_hot_encoder(), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def feature_names(pipe: Pipeline) -> np.ndarray:
    return pipe.named_steps["preprocess"].get_feature_names_out()


def load_notebook_audit() -> dict:
    if not NOTEBOOK_PATH.exists():
        return {}
    notebook = json.loads(NOTEBOOK_PATH.read_text())
    code = "\n\n".join("".join(c.get("source", [])) for c in notebook.get("cells", []) if c.get("cell_type") == "code")
    return {
        "cell_count": len(notebook.get("cells", [])),
        "uses_get_dummies_before_split": "pd.get_dummies(X" in code and "train_test_split" in code,
        "uses_score_drop": all(col in code for col in LEAKAGE_SCORE_COLS),
        "uses_stratified_split": "stratify=y" in code,
        "uses_cross_validation": "cross_val" in code or "StratifiedKFold" in code,
        "uses_openai_advisory": "OpenAI" in code or "openai" in code,
    }


def make_eda_figures(df: pd.DataFrame, X: pd.DataFrame) -> None:
    counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.bar(counts.index, counts.values, color=["#4D4D4D", "#9E9E9E", "#D0D0D0"], edgecolor="black")
    ax.set_title("Accreditation Outcome Class Distribution")
    ax.set_xlabel("Accreditation status")
    ax.set_ylabel("Number of programmes")
    for i, v in enumerate(counts.values):
        ax.text(i, v + max(counts.values) * 0.01, f"{v:,}\n({v / counts.sum():.1%})", ha="center", fontsize=9)
    save_figure(fig, "figure_01_class_distribution")

    missing = df.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_missing = missing[missing > 0]
    if plot_missing.empty:
        ax.bar(["All variables"], [0], color="#9E9E9E", edgecolor="black")
        ax.set_ylim(0, 1)
        ax.text(0, 0.5, "No missing values detected", ha="center", va="center")
    else:
        ax.barh(plot_missing.index, plot_missing.values, color="#8C8C8C", edgecolor="black")
    ax.set_title("Missing-Value Profile")
    ax.set_xlabel("Missing records")
    save_figure(fig, "figure_02_missing_values")

    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    selected = numeric[:16]
    fig, axes = plt.subplots(4, 4, figsize=(12, 9))
    for ax, col in zip(axes.ravel(), selected):
        ax.hist(X[col].dropna(), bins=np.arange(-0.05, 1.56, 0.1) if X[col].nunique() <= 4 else 20, color="#BDBDBD", edgecolor="black")
        ax.set_title(col.replace("_", " "), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(selected) :]:
        ax.axis("off")
    fig.suptitle("Questionnaire Feature Distributions", y=1.02)
    save_figure(fig, "figure_03_feature_distributions")

    box_cols = [c for c in numeric if c != "year_of_accreditation"][:12]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.boxplot([X[c].dropna() for c in box_cols], labels=[c.replace("_", "\n") for c in box_cols], patch_artist=True)
    ax.set_title("Box Plots for Selected Numerical Questionnaire Features")
    ax.set_ylabel("Feature value")
    ax.tick_params(axis="x", labelsize=7)
    save_figure(fig, "figure_04_boxplots_numeric_features")

    corr_cols = numeric[:35]
    corr = X[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="Greys", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels([c[:18] for c in corr_cols], rotation=90, fontsize=6)
    ax.set_yticklabels([c[:18] for c in corr_cols], fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson correlation")
    ax.set_title("Correlation Heatmap for Model Input Features")
    save_figure(fig, "figure_05_correlation_heatmap")

    target_map = {label: i for i, label in enumerate(CLASS_ORDER)}
    y_num = df[TARGET].map(target_map)
    assoc = X[numeric].apply(lambda s: abs(np.corrcoef(s, y_num)[0, 1]) if s.nunique() > 1 else 0).sort_values(ascending=False)
    selected_target = assoc.head(8).index.tolist()
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for ax, col in zip(axes.ravel(), selected_target):
        data = [df.loc[df[TARGET] == klass, col].dropna() for klass in CLASS_ORDER]
        ax.boxplot(data, labels=CLASS_ORDER, patch_artist=True)
        ax.set_title(col.replace("_", " "), fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("Feature Values by Accreditation Outcome", y=1.02)
    save_figure(fig, "figure_06_feature_vs_target")

    zscores = X[numeric].apply(lambda s: np.abs(stats.zscore(s, nan_policy="omit")) if s.std() else 0)
    outlier_counts = (zscores > 3).sum().sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(outlier_counts.index[::-1], outlier_counts.values[::-1], color="#A6A6A6", edgecolor="black")
    ax.set_title("Potential Outliers by Feature (|z| > 3)")
    ax.set_xlabel("Number of records")
    save_figure(fig, "figure_07_outlier_analysis")


def make_architecture_figure() -> None:
    nodes = [
        ("Institutional\nself-study data", 0.05, 0.72),
        ("Data\nvalidation", 0.22, 0.72),
        ("Preprocessing", 0.39, 0.72),
        ("Feature\nengineering", 0.56, 0.72),
        ("Machine learning\nmodels", 0.73, 0.72),
        ("Model\nevaluation", 0.73, 0.38),
        ("Explainability\nmodule", 0.56, 0.38),
        ("Accreditation-risk\nprediction", 0.39, 0.38),
        ("Decision-support\ndashboard", 0.22, 0.38),
        ("Recommended\ninterventions", 0.05, 0.38),
    ]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.axis("off")
    for text, x, y in nodes:
        ax.add_patch(plt.Rectangle((x, y), 0.13, 0.16, fill=False, edgecolor="black", linewidth=1.4))
        ax.text(x + 0.065, y + 0.08, text, ha="center", va="center", fontsize=9)
    arrows = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)]
    for a, b in arrows:
        x1, y1 = nodes[a][1] + 0.13, nodes[a][2] + 0.08
        x2, y2 = nodes[b][1], nodes[b][2] + 0.08
        if a == 4:
            x1, y1 = nodes[a][1] + 0.065, nodes[a][2]
            x2, y2 = nodes[b][1] + 0.065, nodes[b][2] + 0.16
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color="black"))
    ax.set_title("AI-Based Decision Support Architecture for NUC Accreditation Risk Assessment")
    save_figure(fig, "figure_20_system_architecture")


def fit_models(X_train, y_train, X_all):
    preprocess_scaled = build_preprocessor(X_all, scale_numeric=True)
    preprocess_plain = build_preprocessor(X_all, scale_numeric=False)
    models = {
        "Logistic Regression": Pipeline([
            ("preprocess", clone(preprocess_scaled)),
            ("model", LogisticRegression(max_iter=2000, multi_class="auto", random_state=RANDOM_SEED)),
        ]),
        "Logistic Regression (class weighted)": Pipeline([
            ("preprocess", clone(preprocess_scaled)),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", multi_class="auto", random_state=RANDOM_SEED)),
        ]),
        "Decision Tree": Pipeline([
            ("preprocess", clone(preprocess_plain)),
            ("model", DecisionTreeClassifier(random_state=RANDOM_SEED)),
        ]),
        "Random Forest": Pipeline([
            ("preprocess", clone(preprocess_plain)),
            ("model", RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)),
        ]),
        "Random Forest (class weighted)": Pipeline([
            ("preprocess", clone(preprocess_plain)),
            ("model", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocess", clone(preprocess_plain)),
            ("model", GradientBoostingClassifier(n_estimators=60, random_state=RANDOM_SEED)),
        ]),
    }
    for model in models.values():
        model.fit(X_train, y_train)

    ensemble = VotingClassifier(
        estimators=[
            ("lr", clone(models["Logistic Regression"])),
            ("dt", clone(models["Decision Tree"])),
            ("rf", clone(models["Random Forest"])),
            ("gb", clone(models["Gradient Boosting"])),
        ],
        voting="soft",
        n_jobs=1,
    )
    ensemble.fit(X_train, y_train)
    models["Voting Ensemble"] = ensemble
    return models


def evaluate_models(models, X_train, y_train, X_test, y_test, labels):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    cv_rows = []
    predictions = {}
    probabilities = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        probabilities[name] = proba
        cv_eval = cross_validate(
            clone(model),
            X_train,
            y_train,
            cv=cv,
            scoring={"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy"},
            n_jobs=1,
        )
        cv_scores = cv_eval["test_f1_macro"]
        cv_balanced = cv_eval["test_balanced_accuracy"]
        ci_low, ci_high = bootstrap_ci(y_test, pred, lambda a, b: f1_score(a, b, average="macro"))
        row = {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
            "specificity_macro": specificity_macro(y_test, pred, labels),
            "f1_macro": f1_score(y_test, pred, average="macro"),
            "cohen_kappa": cohen_kappa_score(y_test, pred),
            "mcc": matthews_corrcoef(y_test, pred),
            "f1_macro_bootstrap_ci_low": ci_low,
            "f1_macro_bootstrap_ci_high": ci_high,
            "cv_f1_macro_mean": cv_scores.mean(),
            "cv_f1_macro_std": cv_scores.std(),
            "cv_balanced_accuracy_mean": cv_balanced.mean(),
            "cv_balanced_accuracy_std": cv_balanced.std(),
        }
        if proba is not None:
            row["log_loss"] = log_loss(y_test, proba, labels=labels)
            row["roc_auc_ovr_macro"] = roc_auc_score(y_test, proba, multi_class="ovr", average="macro", labels=labels)
            y_bin = label_binarize(y_test, classes=labels)
            row["pr_auc_macro"] = np.mean([auc(*precision_recall_curve(y_bin[:, i], proba[:, i])[1::-1]) for i in range(len(labels))])
        rows.append(row)
        for fold, value in enumerate(cv_scores, start=1):
            cv_rows.append({"model": name, "fold": fold, "metric": "f1_macro", "score": value})
    return pd.DataFrame(rows), pd.DataFrame(cv_rows), predictions, probabilities


def make_model_figures(perf, cv_results, models, predictions, probabilities, X_train, y_train, X_test, y_test, labels, final_model_name):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ordered = perf.sort_values("f1_macro", ascending=False)
    ax.barh(ordered["model"][::-1], ordered["f1_macro"][::-1], color="#A6A6A6", edgecolor="black")
    ax.set_xlabel("Macro F1-score")
    ax.set_title("Model Comparison on Held-Out Test Set")
    save_figure(fig, "figure_08_model_comparison")

    for i, (name, pred) in enumerate(predictions.items(), start=9):
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=labels, cmap="Greys", colorbar=False, ax=ax)
        ax.set_title(f"Confusion Matrix: {name}")
        save_figure(fig, f"figure_{i:02d}_confusion_matrix_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}")

    final_pred = predictions[final_model_name]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ConfusionMatrixDisplay.from_predictions(y_test, final_pred, labels=labels, normalize="true", cmap="Greys", colorbar=False, ax=ax, values_format=".2f")
    ax.set_title(f"Normalised Confusion Matrix: {final_model_name}")
    save_figure(fig, "figure_16_confusion_matrix_final_model_normalised")

    final_proba = probabilities[final_model_name]
    y_bin = label_binarize(y_test, classes=labels)
    fig, ax = plt.subplots(figsize=(7, 5.4))
    for i, label in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_bin[:, i], final_proba[:, i])
        ax.plot(fpr, tpr, label=f"{label} AUC={auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC Curves: {final_model_name}")
    ax.legend(fontsize=8)
    save_figure(fig, "figure_17_roc_curve_final_model")

    fig, ax = plt.subplots(figsize=(7, 5.4))
    for i, label in enumerate(labels):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], final_proba[:, i])
        ax.plot(recall, precision, label=f"{label} AUC={auc(recall, precision):.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves: {final_model_name}")
    ax.legend(fontsize=8)
    save_figure(fig, "figure_18_precision_recall_curve_final_model")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    data = [cv_results.loc[cv_results["model"] == m, "score"].values for m in ordered["model"]]
    ax.boxplot(data, labels=ordered["model"], vert=False)
    ax.set_xlabel("Cross-validated macro F1-score")
    ax.set_title("Cross-Validation Comparison")
    save_figure(fig, "figure_19_cross_validation_comparison")

    train_sizes, train_scores, valid_scores = learning_curve(
        clone(models[final_model_name]),
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED),
        scoring="f1_macro",
        train_sizes=np.linspace(0.35, 1.0, 3),
        n_jobs=1,
    )
    fig, ax = plt.subplots(figsize=(7.5, 5.3))
    ax.plot(train_sizes, train_scores.mean(axis=1), marker="o", label="Training")
    ax.plot(train_sizes, valid_scores.mean(axis=1), marker="s", label="Validation")
    ax.fill_between(train_sizes, valid_scores.mean(axis=1) - valid_scores.std(axis=1), valid_scores.mean(axis=1) + valid_scores.std(axis=1), alpha=0.2)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Macro F1-score")
    ax.set_title(f"Learning Curve: {final_model_name}")
    ax.legend()
    save_figure(fig, "figure_21_learning_curve_final_model")

    fig, ax = plt.subplots(figsize=(7.5, 5.3))
    for i, label in enumerate(labels):
        prob_true, prob_pred = calibration_curve(y_bin[:, i], final_proba[:, i], n_bins=10, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", label=label)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction")
    ax.set_title(f"Calibration Curves: {final_model_name}")
    ax.legend()
    save_figure(fig, "figure_22_calibration_curve_final_model")


def feature_importance_table(model, X_test, y_test) -> pd.DataFrame:
    if isinstance(model, VotingClassifier):
        fitted = model.named_estimators_["rf"]
        names = feature_names(fitted)
        importances = fitted.named_steps["model"].feature_importances_
    else:
        names = feature_names(model)
        clf = model.named_steps["model"]
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
        elif hasattr(clf, "coef_"):
            importances = np.mean(np.abs(clf.coef_), axis=0)
        else:
            result = permutation_importance(model, X_test, y_test, scoring="f1_macro", random_state=RANDOM_SEED, n_repeats=10, n_jobs=-1)
            return pd.DataFrame({"feature": X_test.columns, "importance": result.importances_mean}).sort_values("importance", ascending=False)
    return pd.DataFrame({"feature": names, "importance": importances}).sort_values("importance", ascending=False)


def make_importance_and_shap(models, final_model_name, X_train, X_test, y_test, labels) -> tuple[pd.DataFrame, pd.DataFrame]:
    final_model = models[final_model_name]
    importance = feature_importance_table(final_model, X_test, y_test)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    top = importance.head(20).iloc[::-1]
    ax.barh(top["feature"], top["importance"], color="#A6A6A6", edgecolor="black")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top Feature Importances: {final_model_name}")
    ax.tick_params(axis="y", labelsize=8)
    save_figure(fig, "figure_23_feature_importance_final_model")

    try:
        import shap

        explain_pipe = final_model.named_estimators_["rf"] if isinstance(final_model, VotingClassifier) else final_model
        X_train_t = explain_pipe.named_steps["preprocess"].transform(X_train)
        X_test_t = explain_pipe.named_steps["preprocess"].transform(X_test)
        names = feature_names(explain_pipe)
        sample_n = min(500, X_test_t.shape[0])
        sample_idx = np.random.default_rng(RANDOM_SEED).choice(X_test_t.shape[0], sample_n, replace=False)
        X_sample = X_test_t[sample_idx]
        clf = explain_pipe.named_steps["model"]
        if isinstance(clf, LogisticRegression):
            explainer = shap.LinearExplainer(clf, X_train_t[: min(2000, X_train_t.shape[0])])
        else:
            explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_sample)
        values = np.asarray(shap_values)
        if isinstance(shap_values, list):
            values = np.stack(shap_values, axis=2)
        if values.ndim == 3:
            mean_abs = np.abs(values).mean(axis=(0, 2))
            plot_values = values[:, :, 0]
        else:
            mean_abs = np.abs(values).mean(axis=0)
            plot_values = values
        shap_df = pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
        plt.figure(figsize=(9, 7))
        shap.summary_plot(plot_values, X_sample, feature_names=names, show=False, max_display=20, plot_type="dot")
        save_figure(plt.gcf(), "figure_24_shap_summary_final_model")
        plt.figure(figsize=(8, 6))
        shap.summary_plot(plot_values, X_sample, feature_names=names, show=False, max_display=20, plot_type="bar")
        save_figure(plt.gcf(), "figure_25_shap_bar_final_model")
        for i, feature in enumerate(shap_df.head(3)["feature"], start=26):
            j = list(names).index(feature)
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.scatter(X_sample[:, j], plot_values[:, j], s=12, alpha=0.45, color="#595959")
            ax.axhline(0, color="black", linewidth=1)
            ax.set_xlabel(feature)
            ax.set_ylabel("SHAP value")
            ax.set_title(f"SHAP Dependence: {feature}")
            save_figure(fig, f"figure_{i}_shap_dependence_{feature[:35].replace(' ', '_').replace('/', '_')}")
        return importance, shap_df
    except Exception as exc:
        shap_df = pd.DataFrame({"feature": importance["feature"], "mean_abs_shap": np.nan, "note": f"SHAP generation failed: {exc}"})
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(0.02, 0.6, f"SHAP figures could not be generated:\n{exc}", fontsize=10)
        save_figure(fig, "figure_24_shap_generation_note")
        return importance, shap_df


def write_tables(df, X, y_full, y_test, perf, cv_results, predictions, labels, importance, shap_df, final_model_name, models):
    write_csv(pd.DataFrame([
        {"characteristic": "Observations", "value": len(df)},
        {"characteristic": "Columns in raw dataset", "value": df.shape[1]},
        {"characteristic": "Model input features before encoding", "value": X.shape[1]},
        {"characteristic": "Target variable", "value": TARGET},
        {"characteristic": "Accreditation classes", "value": ", ".join(labels)},
        {"characteristic": "Duplicate records", "value": int(df.duplicated().sum())},
        {"characteristic": "Missing values", "value": int(df.isna().sum().sum())},
        {"characteristic": "Dataset source", "value": "Local CSV accompanying the original NUC accreditation notebook"},
    ]), "table_01_dataset_characteristics")

    feature_rows = []
    for col in df.columns:
        role = "target" if col == TARGET else "excluded identifier" if col in IDENTIFIER_COLS else "excluded leakage-risk score" if col in LEAKAGE_SCORE_COLS else "model input"
        feature_rows.append({
            "feature": col,
            "role": role,
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isna().sum()),
            "unique_values": int(df[col].nunique()),
            "example_values": "; ".join(map(str, df[col].dropna().unique()[:5])),
        })
    write_csv(pd.DataFrame(feature_rows), "table_02_feature_descriptions")

    missing = df.isna().sum().reset_index()
    missing.columns = ["feature", "missing_count"]
    missing["missing_percent"] = missing["missing_count"] / len(df) * 100
    write_csv(missing, "table_03_missing_values")

    class_dist = y_full.value_counts().reindex(labels).reset_index()
    class_dist.columns = ["class", "count"]
    class_dist["percent"] = class_dist["count"] / len(y_full) * 100
    write_csv(class_dist, "table_04_class_distribution")

    write_csv(pd.DataFrame([
        {"step": "Identifier removal", "detail": ", ".join(IDENTIFIER_COLS)},
        {"step": "Leakage prevention", "detail": "Composite score columns excluded because they directly encode accreditation scoring dimensions."},
        {"step": "Categorical encoding", "detail": "One-hot encoding with unknown-category handling inside scikit-learn pipelines."},
        {"step": "Scaling", "detail": "StandardScaler applied inside the Logistic Regression pipeline only."},
        {"step": "Train-test split", "detail": "80/20 stratified split with random_state=42."},
        {"step": "Cross-validation", "detail": "3-fold stratified CV on training data."},
        {"step": "Class imbalance handling", "detail": "Stratified split, balanced metrics, and class-weighted LR/RF variants; SMOTE not used because classes are not severely imbalanced and synthetic resampling is not justified."},
    ]), "table_05_preprocessing_summary")

    hyper_rows = []
    for name, model in models.items():
        hyper_rows.append({"model": name, "hyperparameters": str(model.get_params(deep=False))})
    write_csv(pd.DataFrame(hyper_rows), "table_06_model_hyperparameters")
    write_csv(cv_results, "table_07_cross_validation_results")
    write_csv(perf.sort_values("f1_macro", ascending=False), "table_08_test_set_performance")

    report = classification_report(y_test, predictions[final_model_name], labels=labels, output_dict=True, zero_division=0)
    per_class = pd.DataFrame(report).T.reset_index().rename(columns={"index": "class_or_average"})
    write_csv(per_class, "table_09_per_class_metrics_final_model")

    cm = confusion_matrix(y_test, predictions[final_model_name], labels=labels)
    cm_rows = []
    for i, actual in enumerate(labels):
        for j, predicted in enumerate(labels):
            cm_rows.append({"actual": actual, "predicted": predicted, "count": int(cm[i, j])})
    write_csv(pd.DataFrame(cm_rows), "table_10_confusion_matrix_values_final_model")
    write_csv(importance, "table_11_feature_importance_ranking")
    write_csv(shap_df, "table_12_shap_feature_ranking")

    best = perf.loc[perf["model"] == final_model_name].iloc[0].to_dict()
    write_csv(pd.DataFrame([{**{"final_model": final_model_name}, **best}]), "table_13_final_model_summary")


def write_equations(used_models: list[str]) -> None:
    equations = [
        ("standardisation", r"z_i = \frac{x_i-\mu}{\sigma}", "x_i is an input feature value, mu is the training-set mean and sigma is the training-set standard deviation. In this study it standardises numeric questionnaire predictors for Logistic Regression."),
        ("logistic_regression", r"P(y=k\mid x)=\frac{\exp(\beta_k^\top x)}{\sum_{j=1}^{K}\exp(\beta_j^\top x)}", "K is the number of accreditation classes, x is the programme feature vector, and beta_k are class-specific coefficients."),
        ("decision_tree_gini", r"G(t)=1-\sum_{k=1}^{K}p_{k,t}^{2}", "p_{k,t} is the proportion of class k at node t. Splits prefer lower impurity, separating programmes into more homogeneous accreditation-risk groups."),
        ("random_forest_voting", r"\hat{y}=\operatorname{mode}\{h_b(x)\}_{b=1}^{B}", "B is the number of trees and h_b(x) is the class predicted by tree b for a programme."),
        ("gradient_boosting", r"F_m(x)=F_{m-1}(x)+\nu\gamma_m h_m(x)", "F_m is the boosted additive model at stage m, nu is the learning rate, and h_m is the weak learner fitted to residual/error information."),
        ("soft_voting", r"\hat{y}=\arg\max_k \frac{1}{M}\sum_{m=1}^{M}P_m(y=k\mid x)", "M is the number of member models and P_m is each model's class probability for an accreditation outcome."),
        ("accuracy", r"\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}", "The fraction of accreditation decisions correctly classified."),
        ("precision", r"\mathrm{Precision}=\frac{TP}{TP+FP}", "Among programmes predicted as a class, the fraction truly in that class."),
        ("recall", r"\mathrm{Recall}=\frac{TP}{TP+FN}", "Among programmes truly in a class, the fraction recovered by the model."),
        ("specificity", r"\mathrm{Specificity}=\frac{TN}{TN+FP}", "The ability to avoid incorrectly assigning programmes to a given accreditation class."),
        ("f1_score", r"F_1=2\cdot\frac{\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}", "The harmonic mean of precision and recall, useful when classes are uneven."),
        ("roc_auc", r"\mathrm{AUC}=\int_0^1 TPR(FPR^{-1}(u))\,du", "The area under the ROC curve, summarising class-separation ability across thresholds."),
        ("cohens_kappa", r"\kappa=\frac{p_o-p_e}{1-p_e}", "p_o is observed agreement and p_e is chance agreement between predictions and true accreditation status."),
        ("mcc", r"\mathrm{MCC}=\frac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}", "A balanced binary association measure; macro/encoded multiclass MCC is reported by scikit-learn."),
        ("shap", r"f(x)=\phi_0+\sum_{i=1}^{M}\phi_i", "phi_i is the contribution of feature i to the model output for a programme, supporting explanation of accreditation-risk predictions."),
    ]
    plain_lines = []
    latex_lines = []
    for name, formula, explanation in equations:
        plain_lines.append(f"{name}\nFormula: {formula}\nDefinitions and relevance: {explanation}\n")
        latex_lines.append(f"\\subsection*{{{name.replace('_', ' ').title()}}}\n\\[\n{formula}\n\\]\n{explanation}\n")
        (EQ_DIR / f"{name}.txt").write_text(f"{name}\nFormula: {formula}\nDefinitions and relevance: {explanation}\n")
        (EQ_DIR / f"{name}.tex").write_text(f"\\[\n{formula}\n\\]\n{explanation}\n")
    (EQ_DIR / "all_equations_plain_text.txt").write_text("\n".join(plain_lines))
    (EQ_DIR / "all_equations_latex.tex").write_text("\n\n".join(latex_lines))


def write_reports(df, X, perf, cv_results, final_model_name, notebook_audit, labels, importance, shap_df):
    best = perf.loc[perf["model"] == final_model_name].iloc[0]
    class_counts = df[TARGET].value_counts().reindex(labels)
    leakage = (
        "The notebook drops self_study_score and the component score columns before modelling. "
        "Those columns are plausible leakage variables because they encode the same accreditation scoring domains used to determine the target. "
        "The refactored pipeline keeps them excluded and applies one-hot encoding/scaling inside scikit-learn pipelines after the train-test split."
    )
    common = {
        "n": len(df),
        "p": X.shape[1],
        "classes": ", ".join(f"{k}: {v}" for k, v in class_counts.items()),
        "best": final_model_name,
        "acc": best["accuracy"],
        "f1": best["f1_macro"],
        "cv": best["cv_f1_macro_mean"],
        "cvsd": best["cv_f1_macro_std"],
        "auc": best.get("roc_auc_ovr_macro", np.nan),
    }
    captions = "\n".join([
        "- Figure 01: Distribution of NUC accreditation outcomes in the study dataset.",
        "- Figure 02: Missing-value profile for all variables.",
        "- Figure 05: Pearson correlation heatmap for model input features.",
        "- Figure 08: Held-out test macro F1-score comparison across candidate models.",
        "- Figure 16: Normalised confusion matrix for the selected final model.",
        "- Figure 17: One-vs-rest ROC curves for the selected final model.",
        "- Figure 23: Feature-importance ranking for the selected final model.",
        "- Figures 24-28: SHAP global and dependence explanations for influential predictors.",
        "- Table 01: Dataset characteristics and audit summary.",
        "- Table 08: Test-set performance metrics.",
        "- Table 13: Final-model summary.",
    ])
    report = f"""# Conference Paper Results

## Study objective
This analysis audits and reproduces the notebook for **Predictive Analytics for NUC Programme Accreditation Using Machine Learning: An AI-Based Decision Support System for Nigerian Universities**. The objective is to predict programme accreditation status as a preliminary decision-support signal, not as a replacement for expert NUC review.

## Dataset description
The dataset source is the local CSV bundled with the original project notebook: `{DATA_PATH.name}`. It contains {common['n']:,} programme records, {df.shape[1]} raw columns, and {common['p']} model-input features before encoding. The target is `{TARGET}` with classes {common['classes']}. No missing values and no duplicate records were detected.

## Proposed methodology
The pipeline excludes identifiers and leakage-risk composite score columns, stratifies the train-test split, fits all preprocessing inside scikit-learn pipelines, compares Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, class-weighted variants, and a soft Voting Ensemble, and selects the final model by cross-validated macro F1 and balanced accuracy.

## Preprocessing
Categorical predictors are one-hot encoded inside the model pipeline. Logistic Regression receives StandardScaler-transformed numeric predictors inside the pipeline. Tree-based methods receive raw numeric questionnaire features. The split is 80/20 with stratification and random seed {RANDOM_SEED}.

## Model-development process
The original notebook trains Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and a soft Voting Ensemble. This refactor preserves those models, adds class-weighted checks, and uses three-fold stratified cross-validation on the training data.

## Evaluation strategy
Reported metrics include accuracy, balanced accuracy, macro precision, macro recall/sensitivity, macro specificity, macro F1, ROC-AUC, precision-recall AUC, Cohen's kappa, MCC, log loss, CV mean/standard deviation, and bootstrap 95% confidence intervals for macro F1.

## Results
The selected final model is **{common['best']}** with test accuracy {common['acc']:.3f}, macro F1 {common['f1']:.3f}, cross-validation macro F1 {common['cv']:.3f} +/- {common['cvsd']:.3f}, and ROC-AUC {common['auc']:.3f} where probability estimates are available.

## Explainability findings
Feature-importance and SHAP outputs identify the strongest questionnaire or contextual variables associated with accreditation-risk predictions. These should be interpreted as model explanations, not as proof of causal determinants.

## Decision-support system design
The system architecture begins with institutional self-study data, proceeds through validation, preprocessing, feature engineering, model evaluation, and explainability, and ends with accreditation-risk prediction, dashboard presentation, and recommended institutional interventions.

## Leakage audit
{leakage}

Notebook audit flags: `{json.dumps(notebook_audit, indent=2)}`.

## Discussion
The high scores suggest that the questionnaire signals are strongly predictive within this dataset. However, if the records are synthetic or generated from deterministic scoring rules, performance may overstate real-world generalisation.

## Limitations
Key limitations include uncertain dataset provenance, possible synthetic data generation, lack of independent institutional validation, and the absence of true post-deployment evidence.

## Reproducibility information
Run `python paper_analysis/scripts/run_full_analysis.py` from the repository root after installing `paper_analysis/requirements.txt`.

## Recommended figures and tables for the paper
{captions}
"""
    (REPORT_DIR / "conference_paper_results.md").write_text(report)

    methodology = f"""# Methodology and Equations

The study models NUC accreditation outcome prediction as a supervised multiclass classification task. Each programme record is represented by questionnaire and contextual predictors, while `{TARGET}` is the target label. Identifiers and composite scoring columns are removed before training to reduce memorisation and leakage risk.

Candidate algorithms used in the project are Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and a soft Voting Ensemble. Mathematical definitions for only these methods and the reported metrics are saved in `paper_analysis/equations/` as plain text and LaTeX.

The final model is selected using three-fold stratified cross-validation on the training partition and confirmed on a held-out test set. Macro-averaged metrics are emphasised because the classes are not perfectly balanced.

## Leakage control
All one-hot encoding, scaling, and model fitting are wrapped in scikit-learn pipelines. The held-out test set is not used to fit preprocessing transformations, feature encoders, model parameters, or class weighting.
"""
    (REPORT_DIR / "paper_methodology_and_equations.md").write_text(methodology + "\nSee `../equations/all_equations_latex.tex` and `../equations/all_equations_plain_text.txt`.\n")

    interpretation = f"""# Results Interpretation

The final selected model, **{common['best']}**, achieved test accuracy of {common['acc']:.3f} and macro F1-score of {common['f1']:.3f}. This indicates strong internal predictive performance on the provided dataset.

These results should be presented as evidence for a preliminary accreditation-risk screening and decision-support system. They should not be described as replacing NUC accreditation experts, site visits, documentary review, or professional judgement.

The class distribution is {common['classes']}. Because the DENIED class is smaller than the other classes, macro F1, balanced accuracy, recall, and per-class confusion-matrix results are more informative than accuracy alone.

Explainability outputs help identify variables that influenced predictions in the fitted model. They do not establish causation and should be validated with domain experts before being used for institutional policy decisions.
"""
    (REPORT_DIR / "results_interpretation.md").write_text(interpretation)

    gaps = """# Research Gaps and Improvements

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
"""
    (REPORT_DIR / "research_gaps_and_improvements.md").write_text(gaps)


def write_readme_and_requirements() -> None:
    (ROOT / "README.md").write_text("""# NUC Accreditation Paper Analysis

This folder contains a reproducible audit and artifact generator for the NUC accreditation prediction notebook.

## Install

```bash
cd /Users/macbook/Documents/paper_analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r paper_analysis/requirements.txt
```

## Reproduce all outputs

```bash
python paper_analysis/scripts/run_full_analysis.py
```

Outputs are written to:

- `paper_analysis/figures/`
- `paper_analysis/tables/`
- `paper_analysis/equations/`
- `paper_analysis/results/`
- `paper_analysis/report/`

The original notebook copy is preserved at `paper_analysis/notebooks/NUC_Accreditation_Model.ipynb`.
""")
    (ROOT / "requirements.txt").write_text("""numpy==1.26.4
pandas==2.2.2
scipy==1.13.1
scikit-learn==1.5.1
matplotlib==3.9.2
seaborn==0.13.2
joblib==1.4.2
numba==0.60.0
llvmlite==0.43.0
shap==0.46.0
""")


def main() -> None:
    ensure_dirs()
    write_readme_and_requirements()
    df = pd.read_csv(DATA_PATH)
    notebook_audit = load_notebook_audit()
    X = df.drop(columns=DROP_COLS)
    y = df[TARGET].astype(str)
    labels = [c for c in CLASS_ORDER if c in sorted(y.unique())]

    make_eda_figures(df, X)
    make_architecture_figure()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    models = fit_models(X_train, y_train, X)
    perf, cv_results, predictions, probabilities = evaluate_models(models, X_train, y_train, X_test, y_test, labels)
    final_model_name = (
        perf.sort_values(["cv_f1_macro_mean", "cv_balanced_accuracy_mean", "f1_macro"], ascending=False)
        .iloc[0]["model"]
    )
    make_model_figures(perf, cv_results, models, predictions, probabilities, X_train, y_train, X_test, y_test, labels, final_model_name)
    importance, shap_df = make_importance_and_shap(models, final_model_name, X_train, X_test, y_test, labels)

    write_tables(df, X, y, y_test, perf, cv_results, predictions, labels, importance, shap_df, final_model_name, models)
    write_equations(list(models.keys()))
    write_reports(df, X, perf, cv_results, final_model_name, notebook_audit, labels, importance, shap_df)

    joblib.dump(models[final_model_name], RESULTS_DIR / "final_model.joblib")
    joblib.dump(models, RESULTS_DIR / "all_models.joblib")
    perf.to_json(RESULTS_DIR / "model_performance.json", orient="records", indent=2)

    best = perf.loc[perf["model"] == final_model_name].iloc[0]
    class_dist = df[TARGET].value_counts().reindex(labels).to_dict()
    summary = {
        "observations": int(len(df)),
        "features_before_encoding": int(X.shape[1]),
        "class_distribution": {k: int(v) for k, v in class_dist.items()},
        "best_model": final_model_name,
        "cross_validation_macro_f1": float(best["cv_f1_macro_mean"]),
        "cross_validation_macro_f1_std": float(best["cv_f1_macro_std"]),
        "test_accuracy": float(best["accuracy"]),
        "macro_f1": float(best["f1_macro"]),
        "roc_auc_ovr_macro": float(best.get("roc_auc_ovr_macro", np.nan)),
        "figures": str(FIG_DIR),
        "tables": str(TABLE_DIR),
        "reports": str(REPORT_DIR),
    }
    (RESULTS_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2))

    print("NUC accreditation analysis complete")
    print(f"Number of observations: {summary['observations']:,}")
    print(f"Number of features: {summary['features_before_encoding']}")
    print(f"Class distribution: {summary['class_distribution']}")
    print(f"Best model: {summary['best_model']}")
    print(f"Cross-validation score (macro F1): {summary['cross_validation_macro_f1']:.4f} +/- {summary['cross_validation_macro_f1_std']:.4f}")
    print(f"Test accuracy: {summary['test_accuracy']:.4f}")
    print(f"Macro F1-score: {summary['macro_f1']:.4f}")
    print(f"ROC-AUC: {summary['roc_auc_ovr_macro']:.4f}")
    print(f"Figures: {FIG_DIR}")
    print(f"Tables: {TABLE_DIR}")
    print(f"Reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()
