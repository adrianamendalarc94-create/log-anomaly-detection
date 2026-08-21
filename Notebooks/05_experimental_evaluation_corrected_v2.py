# -*- coding: utf-8 -*-

"""
==========================================================
05 - EXPERIMENTAL EVALUATION
==========================================================

MSc Data Science Dissertation

Purpose
-------
Evaluate the models trained in 04_model_development.py
using the SAME experimental test set.

Models evaluated
----------------
Classical ML:
    - logistic_regression
    - decision_tree
    - random_forest
    - xgboost

Deep Learning:
    - cnn
    - lstm
    - transformer

Primary evaluation focus
-----------------------
Because HDFS anomaly detection is highly imbalanced,
F1-Score, Recall and Precision are interpreted with
FAIL/ANOMALY as the positive class.

Pipeline
--------
03_feature_engineering
        ↓
Processed/feature_engineered_dataset.csv
        ↓
04_model_development
        ↓
Processed/test_dataset.csv
        ↓
05_experimental_evaluation
        ↓
Model comparison + visualisation

==========================================================
"""

# ==========================================================
# Imports
# ==========================================================

import warnings

warnings.filterwarnings("ignore")

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

# ==========================================================
# Project Root
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================================
# Project Modules
# ==========================================================

from Src.project_config import ProjectConfig
from Src.data_loader import DataLoader

from Src.model_repository import ModelRepository

from Src.evaluator import Evaluator
from Src.results_visualizer import ResultsVisualizer


# ==========================================================
# Display Helper
# ==========================================================

def display_table(obj):

    if hasattr(obj, "to_string"):

        print(obj.to_string())

    else:

        print(obj)


# ==========================================================
# Project Configuration
# ==========================================================

print("=" * 70)
print("05 - EXPERIMENTAL EVALUATION")
print("=" * 70)

config = ProjectConfig()

# Use the dissertation project root directly.
# This avoids opening a folder-selection dialog again.
config.project_root = PROJECT_ROOT

config.scan_project()

config.generate_metadata()

config.summary()


# ==========================================================
# Output Directory
# ==========================================================
#
# ProjectConfig does not provide processed_dir in the
# current project structure.
#
# All processed artefacts are stored in:
#
# Dissertation Project/
#     Processed/
# ==========================================================

PROCESSED_DIR = PROJECT_ROOT / "Processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# Locate Saved Experimental Test Set
# ==========================================================

test_path = (
    PROCESSED_DIR /
    "test_dataset.csv"
)


label_mapping_path = (
    PROCESSED_DIR /
    "label_mapping.csv"
)


print()
print("=" * 70)
print("LOADING EXPERIMENTAL TEST SET")
print("=" * 70)

print(
    f"Test Dataset Path : {test_path}"
)


if not test_path.exists():

    raise FileNotFoundError(

        "The saved experimental test dataset was not found.\n\n"
        f"Expected location:\n{test_path}\n\n"
        "Run 04_model_development.py first."

    )


# ==========================================================
# Load Test Dataset
# ==========================================================

test_dataset = pd.read_csv(
    test_path
)


print()
print("Test dataset loaded successfully.")

print(
    f"Testing samples : {len(test_dataset):,}"
)

print(
    f"Columns         : {test_dataset.shape[1]}"
)


# ==========================================================
# Identify Target
# ==========================================================
#
# DataLoader in the current project does not expose a
# detect_target() method. The feature-engineered HDFS
# dataset produced by 03 uses `Label` as its target column.
# We therefore identify it explicitly and validate that it
# is present, avoiding a dependency on an unavailable
# DataLoader method.
# ==========================================================

TARGET_CANDIDATES = [
    "Label",
    "label",
    "Target",
    "target"
]


matching_targets = [
    column
    for column in TARGET_CANDIDATES
    if column in test_dataset.columns
]


if len(matching_targets) == 0:

    raise ValueError(
        "Target column could not be identified.\n"
        f"Available columns: {list(test_dataset.columns)}"
    )


target = matching_targets[0]


print(
    f"Target          : {target}"
)


# ==========================================================
# Separate Features and Target
# ==========================================================

X_test = test_dataset.drop(
    columns=[target]
).copy()


y_test = test_dataset[target].copy()


# ==========================================================
# Validate Test Features
# ==========================================================

print()
print("=" * 70)
print("TEST SET VALIDATION")
print("=" * 70)


if X_test.isna().sum().sum() > 0:

    raise ValueError(
        "Missing values were detected in the test features."
    )


non_numeric_columns = [

    column

    for column in X_test.columns

    if not pd.api.types.is_numeric_dtype(
        X_test[column]
    )

]


if len(non_numeric_columns) > 0:

    raise TypeError(

        "Non-numeric test feature columns detected:\n"
        f"{non_numeric_columns}"

    )


print(
    f"Features         : {X_test.shape[1]}"
)

print(
    f"Testing samples  : {X_test.shape[0]:,}"
)

print(
    f"Missing features : {int(X_test.isna().sum().sum())}"
)


# ==========================================================
# Load Label Mapping
# ==========================================================

print()
print("=" * 70)
print("TARGET LABEL MAPPING")
print("=" * 70)


if not label_mapping_path.exists():

    raise FileNotFoundError(

        "label_mapping.csv was not found.\n\n"
        f"Expected location:\n{label_mapping_path}\n\n"
        "Run 04_model_development.py first."

    )


label_mapping = pd.read_csv(
    label_mapping_path
)


print(
    label_mapping.to_string(index=False)
)


# ----------------------------------------------------------
# Determine encoded value of anomaly class
# ----------------------------------------------------------

mapping_columns = set(
    label_mapping.columns
)


if not {
    "Encoded Value",
    "Original Label"
}.issubset(mapping_columns):

    raise ValueError(
        "label_mapping.csv does not contain the expected "
        "'Encoded Value' and 'Original Label' columns."
    )


encoded_to_original = dict(
    zip(
        label_mapping["Encoded Value"],
        label_mapping["Original Label"]
    )
)


original_to_encoded = {
    label: encoded
    for encoded, label in encoded_to_original.items()
}


# ----------------------------------------------------------
# HDFS anomaly = Fail
#
# If Fail is unavailable, use the minority class as a
# conservative fallback for anomaly detection.
# ----------------------------------------------------------

available_labels = list(
    y_test.dropna().unique()
)


fail_labels = [

    label

    for label in available_labels

    if str(label).strip().lower() in {
        "fail",
        "failure",
        "anomaly",
        "anomalous"
    }

]


if len(fail_labels) > 0:

    anomaly_label = fail_labels[0]

else:

    class_counts = y_test.value_counts()

    anomaly_label = class_counts.idxmin()


if anomaly_label not in original_to_encoded:

    raise ValueError(

        f"Anomaly label '{anomaly_label}' was not found "
        "in label_mapping.csv."

    )


anomaly_encoded = original_to_encoded[
    anomaly_label
]


print()
print(
    f"Positive class (anomaly) : {anomaly_label}"
)

print(
    f"Anomaly encoded value    : {anomaly_encoded}"
)


# ==========================================================
# Convert Ground Truth to Binary Anomaly Labels
# ==========================================================
#
# 1 = anomaly / Fail
# 0 = normal / Success
#
# This is important because the dataset is highly
# imbalanced and the dissertation focuses on anomaly
# detection rather than normal-event classification.
# ==========================================================

y_test_binary = (
    y_test == anomaly_label
).astype(int).to_numpy()


print()
print("Evaluation target distribution:")

target_summary = pd.DataFrame({

    "Class": [
        "Normal",
        "Anomaly"
    ],

    "Count": [
        int((y_test_binary == 0).sum()),
        int((y_test_binary == 1).sum())
    ]

})


target_summary["Percentage"] = (

    target_summary["Count"]

    / len(y_test_binary)

    * 100

).round(2)


print(target_summary)


# ==========================================================
# Prepare Deep Learning Input
# ==========================================================
#
# 04_model_development.py trained the deep models using:
#
#     (samples, number_of_features, 1)
#
# ==========================================================

X_test_dl = np.asarray(
    X_test,
    dtype=np.float32
)


X_test_dl = X_test_dl.reshape(

    X_test_dl.shape[0],

    X_test_dl.shape[1],

    1

)


print()
print("=" * 70)
print("DEEP LEARNING TEST INPUT")
print("=" * 70)

print(
    f"Original feature shape : {X_test.shape}"
)

print(
    f"Deep Learning shape    : {X_test_dl.shape}"
)


# ==========================================================
# Locate Trained Model Directory Automatically
# ==========================================================

MODEL_ROOT = None

for candidate in PROJECT_ROOT.rglob("models"):

    classical_dir = candidate / "classical"
    deep_dir = candidate / "deep_learning"

    if classical_dir.exists() and deep_dir.exists():

        classical_files = list(classical_dir.glob("*"))
        deep_files = list(deep_dir.glob("*"))

        if len(classical_files) >= 4 and len(deep_files) >= 3:

            MODEL_ROOT = candidate
            break


if MODEL_ROOT is None:

    raise FileNotFoundError(
        "Could not automatically locate the trained models directory.\n"
        "Expected folders:\n"
        "models/classical/\n"
        "models/deep_learning/\n\n"
        "Run 04_model_development.py first."
    )


# ModelRepository expects project_root to be
# the parent directory of the models folder.
config.project_root = MODEL_ROOT.parent


print()
print(
    f"Model directory detected : {MODEL_ROOT}"
)


repository = ModelRepository(config)


all_classical_models = repository.load_all(
    "classical"
)


all_deep_models = repository.load_all(
    "deep_learning"
)


# ==========================================================
# Select Exactly the Models Used in 04
# ==========================================================

EXPECTED_CLASSICAL = [

    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost"

]


EXPECTED_DEEP = [

    "cnn",
    "lstm",
    "transformer"

]


classical_models = {

    name: all_classical_models[name]

    for name in EXPECTED_CLASSICAL

    if name in all_classical_models

}


deep_models = {

    name: all_deep_models[name]

    for name in EXPECTED_DEEP

    if name in all_deep_models

}


print()
print("Selected Classical ML Models:")

for name in classical_models:

    print(
        f" - {name}"
    )


print()
print("Selected Deep Learning Models:")

for name in deep_models:

    print(
        f" - {name}"
    )


if len(classical_models) != 4:

    raise RuntimeError(

        "The expected four Classical ML models "
        "could not all be loaded.\n"
        f"Available models: {list(all_classical_models.keys())}"

    )


if len(deep_models) != 3:

    raise RuntimeError(

        "The expected three Deep Learning models "
        "could not all be loaded.\n"
        f"Available models: {list(all_deep_models.keys())}"

    )


print()
print(
    f"Classical Models Loaded : {len(classical_models)}"
)

print(
    f"Deep Models Loaded      : {len(deep_models)}"
)

print(
    f"Total Models            : "
    f"{len(classical_models) + len(deep_models)}"
)


# ==========================================================
# Model Repository
# ==========================================================

print(repository.list_models())


# ==========================================================
# Evaluator
# ==========================================================

evaluator = Evaluator()

evaluator.summary()


# ==========================================================
# Helper: Convert Classical Predictions to Anomaly Labels
# ==========================================================

def classical_predictions_to_anomaly(
    predictions,
    model
):

    predictions = np.asarray(
        predictions
    )


    # ------------------------------------------------------
    # String predictions
    # ------------------------------------------------------

    if predictions.dtype.kind in {"U", "S", "O"}:

        return (

            predictions == anomaly_label

        ).astype(int)


    # ------------------------------------------------------
    # Numeric predictions
    #
    # XGBoost was trained using:
    # Fail    -> 0
    # Success -> 1
    # ------------------------------------------------------

    return (

        predictions.astype(int)

        == anomaly_encoded

    ).astype(int)


# ==========================================================
# Helper: Extract Anomaly Probability from Classical Model
# ==========================================================

def classical_anomaly_probability(
    model,
    X
):

    if not hasattr(
        model,
        "predict_proba"
    ):

        return None


    probabilities = model.predict_proba(X)


    if probabilities.ndim != 2:

        return None


    if probabilities.shape[1] != 2:

        return probabilities


    # ------------------------------------------------------
    # Prefer the class corresponding to anomaly.
    #
    # For string classes:
    #     ['Fail', 'Success']
    #
    # For XGBoost:
    #     [0, 1]
    # ------------------------------------------------------

    if hasattr(
        model,
        "classes_"
    ):

        classes = list(
            model.classes_
        )


        for index, class_value in enumerate(classes):

            if class_value == anomaly_label:

                return probabilities[:, index]


            if class_value == anomaly_encoded:

                return probabilities[:, index]


    # ------------------------------------------------------
    # Fallback for binary models
    # ------------------------------------------------------

    return probabilities[:, 0]


# ==========================================================
# Evaluate Classical Machine Learning Models
# ==========================================================

print()
print("=" * 70)
print("EVALUATING CLASSICAL MACHINE LEARNING MODELS")
print("=" * 70)


for model_name, model in classical_models.items():

    print()
    print(
        f"Evaluating -> {model_name}"
    )


    predictions = model.predict(
        X_test
    )


    y_pred_binary = classical_predictions_to_anomaly(

        predictions,

        model

    )


    y_prob = classical_anomaly_probability(

        model,

        X_test

    )


    evaluator.evaluate(

        model_name=model_name,

        category="Classical ML",

        y_true=y_test_binary,

        y_pred=y_pred_binary,

        y_prob=y_prob

    )


    print(
        f"Completed -> {model_name}"
    )


# ==========================================================
# Classical ML Results
# ==========================================================

classical_results = evaluator.comparison_table()


print()
print("=" * 70)
print("CLASSICAL ML RESULTS")
print("=" * 70)

print(classical_results)

# ==========================================================
# Evaluate Deep Learning Models
# ==========================================================

print()
print("=" * 70)
print("EVALUATING DEEP LEARNING MODELS")
print("=" * 70)


for model_name, model in deep_models.items():

    print()
    print(
        f"Evaluating -> {model_name}"
    )


    probabilities = model.predict(

        X_test_dl,

        verbose=0

    )


    probabilities = np.asarray(
        probabilities
    )


    # ------------------------------------------------------
    # Binary sigmoid output
    #
    # 04 uses LabelEncoder:
    #     Fail    -> 0
    #     Success -> 1
    #
    # Therefore sigmoid probability represents Success.
    # Anomaly probability = 1 - Success probability.
    # ------------------------------------------------------

    if probabilities.ndim == 2 and probabilities.shape[1] == 1:

        success_probability = probabilities.ravel()

        y_prob = (
            1.0 - success_probability
        )

        y_pred_binary = (

            y_prob >= 0.5

        ).astype(int)


    # ------------------------------------------------------
    # Two-class softmax output
    # ------------------------------------------------------

    elif probabilities.ndim == 2 and probabilities.shape[1] == 2:

        anomaly_probability = probabilities[:, anomaly_encoded]

        y_prob = anomaly_probability

        encoded_prediction = np.argmax(

            probabilities,

            axis=1

        )

        y_pred_binary = (

            encoded_prediction == anomaly_encoded

        ).astype(int)


    else:

        raise ValueError(

            f"Unexpected output shape for "
            f"{model_name}: {probabilities.shape}"

        )


    evaluator.evaluate(

        model_name=model_name,

        category="Deep Learning",

        y_true=y_test_binary,

        y_pred=y_pred_binary,

        y_prob=y_prob

    )


    print(
        f"Completed -> {model_name}"
    )


# ==========================================================
# All Experimental Results
# ==========================================================

results = evaluator.comparison_table()


print()
print("=" * 70)
print("ALL EXPERIMENTAL RESULTS")
print("=" * 70)

print(results)


# ==========================================================
# Final Model Ranking
# ==========================================================

ranking = evaluator.comparison_table(

    sort_by="F1-Score",

    ascending=False

)


print()
print("=" * 70)
print("FINAL MODEL RANKING")
print("=" * 70)

print(ranking)


# ==========================================================
# Best Performing Model
# ==========================================================

if ranking.empty:

    raise RuntimeError(
        "No evaluation results were generated."
    )


best_model = ranking.iloc[0]


print()
print("=" * 70)
print("BEST PERFORMING MODEL")
print("=" * 70)

print(
    f"Model      : {best_model['Model']}"
)

print(
    f"Category   : {best_model['Category']}"
)

print(
    f"Accuracy   : {best_model['Accuracy']:.4f}"
)

print(
    f"Precision  : {best_model['Precision']:.4f}"
)

print(
    f"Recall     : {best_model['Recall']:.4f}"
)

print(
    f"F1-Score   : {best_model['F1-Score']:.4f}"
)

print(
    f"ROC-AUC    : {best_model['ROC-AUC']:.4f}"
)


# ==========================================================
# Classical ML vs Deep Learning
# ==========================================================

category_summary = (

    ranking

    .groupby("Category")[
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC"
        ]
    ]

    .mean()

    .round(4)

)


print()
print("=" * 70)
print("CATEGORY COMPARISON")
print("=" * 70)

print(category_summary)


# ==========================================================
# Experimental Conclusion
# ==========================================================

print()
print("=" * 70)
print("EXPERIMENTAL CONCLUSION")
print("=" * 70)

print(

    f"""
The experimental evaluation compared
{len(ranking)} machine learning models
using the same held-out test set generated
during model development.

The evaluation included four Classical
Machine Learning models and three Deep
Learning models.

Because the HDFS dataset is highly
imbalanced, FAIL/ANOMALY was treated as
the positive class and F1-Score was used
as the primary ranking metric.

The best performing model was:

{best_model['Model']}

(Category: {best_model['Category']}).

This model achieved an F1-Score of
{best_model['F1-Score']:.4f}
under the current experimental conditions.
"""
)


# ==========================================================
# Experimental Visualizations
# ==========================================================

print()
print("=" * 70)
print("GENERATING EXPERIMENTAL VISUALIZATIONS")
print("=" * 70)


visualizer = ResultsVisualizer(config)

visualizer.summary()


figures = visualizer.run(

    ranking,

    category_summary

)


visualizer.save_figure(

    figures["ranking"],

    "model_ranking.png"

)


visualizer.save_figure(

    figures["category"],

    "category_comparison.png"

)


# ==========================================================
# Final Message
# ==========================================================

print()
print("=" * 70)
print("05 - EXPERIMENTAL EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 70)

print()
print("Evaluation outputs generated:")
print(
    f"1. {PROCESSED_DIR / 'model_ranking.png'}"
)
print(
    f"2. {PROCESSED_DIR / 'category_comparison.png'}"
)

print()
print("Ready for model analysis and final interpretation.")
print("=" * 70)
