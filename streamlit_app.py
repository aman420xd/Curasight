"""Streamlit app for the Breast Cancer Detection project."""

import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib import pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC


st.set_page_config(page_title="Breast Cancer Detection", layout="wide")
st.set_option("deprecation.showPyplotGlobalUse", False)


@st.cache_data(show_spinner=False)
def load_dataset() -> tuple:
    """Load the breast cancer dataset and return metadata and dataframe."""
    cancer = load_breast_cancer()
    df = pd.DataFrame(
        np.c_[cancer["data"], cancer["target"]],
        columns=np.append(cancer["feature_names"], ["target"]),
    )
    return cancer, df


@st.cache_resource(show_spinner=True)
def train_models(X: pd.DataFrame, y: pd.Series):
    """Fit baseline and tuned SVM models and return both."""
    baseline_pipeline = Pipeline(
        [
            ("scaler", MinMaxScaler()),
            ("svc", SVC()),
        ]
    )

    baseline_pipeline.fit(X, y)

    param_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__gamma": [1, 0.1, 0.01, 0.001],
        "svc__kernel": ["rbf"],
    }

    grid = GridSearchCV(
        baseline_pipeline,
        param_grid=param_grid,
        cv=3,
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X, y)

    return baseline_pipeline, grid


def render_dataset_section(df: pd.DataFrame):
    st.subheader("Dataset Overview")
    st.write(
        "The dataset contains 569 examples with 30 predictive features and a binary target."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Rows", df.shape[0])
        st.metric("Columns", df.shape[1] - 1)
    with col2:
        st.metric("Benign cases", int((df["target"] == 1).sum()))
        st.metric("Malignant cases", int((df["target"] == 0).sum()))

    st.write("Preview of the dataset:")
    st.dataframe(df.head(), use_container_width=True)

    if st.checkbox("Show feature correlation heatmap", value=False):
        plt.figure(figsize=(12, 8))
        sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
        plt.title("Feature Correlation Heatmap")
        st.pyplot(plt.gcf())


def evaluate_model(model, X_test, y_test, note: str):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        target_names=["malignant", "benign"],
        output_dict=True,
    )

    st.markdown(f"**{note} accuracy:** {accuracy:.3f}")

    cm_display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["malignant", "benign"],
        colorbar=False,
    )
    cm_display.ax_.set_title(f"Confusion Matrix ({note})")
    st.pyplot(cm_display.figure_)

    report_df = pd.DataFrame(report).transpose()
    if "support" in report_df.columns:
        report_df["support"] = report_df["support"].fillna(0).astype(int)

    format_dict = {
        col: "{:.2f}"
        for col in ["precision", "recall", "f1-score", "accuracy"]
        if col in report_df.columns
    }
    st.dataframe(report_df.style.format(format_dict))


def render_prediction_interface(model, X: pd.DataFrame, y: pd.Series):
    st.subheader("Try a Prediction")
    st.write(
        "Select a sample from the test set to compare the model prediction with the ground truth."
    )

    sample_index = st.slider("Test sample index", 0, len(X) - 1, 0)
    sample_features = X.iloc[[sample_index]]
    true_value = y.iloc[sample_index]

    prediction = model.predict(sample_features)[0]

    pred_label = "benign" if prediction == 1 else "malignant"
    true_label = "benign" if true_value == 1 else "malignant"

    col_pred, col_true = st.columns(2)
    with col_pred:
        st.metric("Model prediction", pred_label)
    with col_true:
        st.metric("Ground truth", true_label)

    st.write("Feature values for the selected sample:")
    st.dataframe(sample_features.transpose().rename(columns={sample_index: "value"}))


def main():
    st.title("Breast Cancer Detection with SVM")
    st.caption(
        "Interactive app that mirrors the analysis performed in the Jupyter notebook, "
        "built with Streamlit."
    )

    cancer, df = load_dataset()

    render_dataset_section(df)

    X = df.drop(columns=["target"])
    y = df["target"]

    test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, step=0.05)
    random_state = st.sidebar.number_input("Random state", value=5, min_value=0, step=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    with st.spinner("Training models..."):
        baseline_model, tuned_model = train_models(X_train, y_train)

    st.subheader("Model Performance")
    col_a, col_b = st.columns(2)

    with col_a:
        evaluate_model(baseline_model, X_test, y_test, "Baseline SVC")

    with col_b:
        st.markdown(
            "**Best parameters:** "
            f"C = {tuned_model.best_params_['svc__C']}, gamma = {tuned_model.best_params_['svc__gamma']}"
        )
        evaluate_model(tuned_model.best_estimator_, X_test, y_test, "Tuned SVC")

    render_prediction_interface(tuned_model.best_estimator_, X_test.reset_index(drop=True), y_test.reset_index(drop=True))


if __name__ == "__main__":
    main()

