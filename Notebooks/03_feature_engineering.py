# -*- coding: utf-8 -*-

"""
==========================================================
03 - FEATURE ENGINEERING
==========================================================

MSc Data Science Dissertation

Research:
Machine Learning for Log Anomaly Detection in Cloud Infrastructure

Purpose
-------
Prepare the profiled dataset for machine learning by:

1. Loading the automatically selected dataset
2. Detecting the target variable
3. Removing identifier fields
4. Transforming log-event sequence information
5. Handling numerical missing values
6. Creating numerical features
7. Removing low-variance features
8. Removing highly correlated features
9. Selecting informative features
10. Saving the final feature-engineered dataset

Output
------
Processed/feature_engineered_dataset.csv

The output is consumed by:

04_model_development.py
==========================================================
"""


# ==========================================================
# Imports
# ==========================================================

import sys
import warnings
import re
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import mutual_info_classif


warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)


# ==========================================================
# Display Helper
# ==========================================================

def display(obj):

    if hasattr(obj, "to_string"):

        print(obj.to_string())

    else:

        print(obj)


# ==========================================================
# Locate Project Root
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================================
# Project Imports
# ==========================================================

from Src.project_config import ProjectConfig
from Src.data_loader import DataLoader


# ==========================================================
# Project Configuration
# ==========================================================

print()
print("=" * 70)
print("03 - FEATURE ENGINEERING")
print("=" * 70)


config = ProjectConfig()

config.select_root_directory()

config.scan_project()

# ProjectConfig requires metadata before summary()
config.generate_metadata()

config.summary()


# ==========================================================
# Dataset Selection
# ==========================================================

print()
print("=" * 70)
print("AUTOMATIC DATASET SELECTION")
print("=" * 70)


loader = DataLoader(config)

DATASET_FILE = loader.suggest_dataset()

print(
    f"Selected dataset : {DATASET_FILE}"
)


# ==========================================================
# Load Dataset
# ==========================================================

dataset = loader.load_dataframe(
    DATASET_FILE
)

print()
print("Dataset loaded successfully.")

print(
    f"Rows    : {dataset.shape[0]:,}"
)

print(
    f"Columns : {dataset.shape[1]}"
)


print()
print("Original columns:")

print(
    list(dataset.columns)
)


# ==========================================================
# Dataset Preview
# ==========================================================

print()
print("=" * 70)
print("DATASET PREVIEW")
print("=" * 70)

display(
    dataset.head()
)


# ==========================================================
# Target Detection
# ==========================================================

print()
print("=" * 70)
print("TARGET DETECTION")
print("=" * 70)


target_candidates = [

    column

    for column in dataset.columns

    if any(
        keyword in column.lower()
        for keyword in [
            "label",
            "target",
            "class",
            "anomaly",
            "status",
            "fault",
            "result"
        ]
    )

]


if len(target_candidates) == 0:

    raise ValueError(
        "Target variable could not be detected."
    )


target = target_candidates[0]


print(
    f"Detected target : {target}"
)


print()
print("Target distribution:")


target_distribution = (

    dataset[target]

    .value_counts(dropna=False)

    .rename_axis("Class")

    .reset_index(name="Count")

)


target_distribution["Percentage"] = (

    target_distribution["Count"]

    / len(dataset)

    * 100

).round(2)


display(
    target_distribution
)


# ==========================================================
# Separate Target
# ==========================================================

y = dataset[target].copy()

X = dataset.drop(
    columns=[target]
).copy()


# ==========================================================
# Remove Identifier Columns
# ==========================================================

print()
print("=" * 70)
print("IDENTIFIER HANDLING")
print("=" * 70)


identifier_candidates = [

    "BlockId",
    "block_id",
    "blockid",
    "ID",
    "Id",
    "id"

]


identifier_columns = [

    column

    for column in X.columns

    if column in identifier_candidates

]


if identifier_columns:

    X = X.drop(
        columns=identifier_columns
    )

    print(
        "Removed identifier columns:"
    )

    for column in identifier_columns:

        print(
            f" - {column}"
        )

else:

    print(
        "No identifier columns detected."
    )


# ==========================================================
# Feature Sequence Utilities
# ==========================================================

def parse_event_sequence(value):

    """
    Extract event identifiers such as:

        E1
        E5
        E22

    from the Features column.
    """

    if pd.isna(value):

        return []

    text = str(value)

    events = re.findall(
        r"E\d+",
        text
    )

    return events


# ==========================================================
# Feature Sequence Engineering
# ==========================================================

if "Features" in X.columns:

    print()
    print("=" * 70)
    print("EVENT SEQUENCE FEATURE ENGINEERING")
    print("=" * 70)

    print(
        "Transforming the Features sequence into numerical features..."
    )


    parsed_sequences = X["Features"].apply(
        parse_event_sequence
    )


    # ------------------------------------------------------
    # Sequence Length
    # ------------------------------------------------------

    X["SequenceLength"] = (

        parsed_sequences

        .apply(len)

        .astype(float)

    )


    # ------------------------------------------------------
    # Number of Unique Events
    # ------------------------------------------------------

    X["UniqueEventCount"] = (

        parsed_sequences

        .apply(lambda events: len(set(events)))

        .astype(float)

    )


    # ------------------------------------------------------
    # Event Diversity
    # ------------------------------------------------------

    X["EventDiversity"] = np.where(

        X["SequenceLength"] > 0,

        X["UniqueEventCount"]

        / X["SequenceLength"],

        0.0

    )


    # ------------------------------------------------------
    # Most Common Event Frequency
    # ------------------------------------------------------

    def most_common_frequency(events):

        if not events:

            return 0.0

        counts = pd.Series(
            events
        ).value_counts()

        return float(
            counts.iloc[0]
        )


    X["MostCommonEventFrequency"] = (

        parsed_sequences

        .apply(
            most_common_frequency
        )

    )


    # ------------------------------------------------------
    # Number of Event Types
    # ------------------------------------------------------

    X["EventTypeCount"] = (

        parsed_sequences

        .apply(
            lambda events: len(set(events))
        )

        .astype(float)

    )


    # Remove original sequence column

    X = X.drop(
        columns=["Features"]
    )


    print(
        "Created sequence-based numerical features:"
    )

    print(
        " - SequenceLength"
    )

    print(
        " - UniqueEventCount"
    )

    print(
        " - EventDiversity"
    )

    print(
        " - MostCommonEventFrequency"
    )

    print(
        " - EventTypeCount"
    )

else:

    print()
    print(
        "No Features sequence column detected."
    )


# ==========================================================
# Time Interval Engineering
# ==========================================================

if "TimeInterval" in X.columns:

    print()
    print("=" * 70)
    print("TIME INTERVAL ENGINEERING")
    print("=" * 70)


    X["TimeIntervalNumeric"] = pd.to_numeric(

        X["TimeInterval"],

        errors="coerce"

    )


    X = X.drop(
        columns=["TimeInterval"]
    )


    print(
        "TimeInterval converted to numerical representation."
    )


# ==========================================================
# Type Feature
# ==========================================================

if "Type" in X.columns:

    print()
    print("=" * 70)
    print("TYPE FEATURE")
    print("=" * 70)


    X["Type"] = pd.to_numeric(

        X["Type"],

        errors="coerce"

    )


    print(
        "Type converted to numerical representation."
    )


# ==========================================================
# Convert Remaining Features to Numeric
# ==========================================================

print()
print("=" * 70)
print("NUMERICAL CONVERSION")
print("=" * 70)


for column in X.columns:

    if not pd.api.types.is_numeric_dtype(
        X[column]
    ):

        X[column] = pd.to_numeric(

            X[column],

            errors="coerce"

        )


# ==========================================================
# Missing Value Handling
# ==========================================================

print()
print("=" * 70)
print("MISSING VALUE HANDLING")
print("=" * 70)


missing_before = int(
    X.isna().sum().sum()
)


print(
    f"Missing values before handling : {missing_before:,}"
)


for column in X.columns:

    if X[column].isna().any():

        median_value = X[column].median()

        if pd.isna(median_value):

            median_value = 0.0

        X[column] = X[column].fillna(
            median_value
        )


missing_after = int(
    X.isna().sum().sum()
)


print(
    f"Missing values after handling  : {missing_after:,}"
)


# ==========================================================
# Infinite Values
# ==========================================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


for column in X.columns:

    if X[column].isna().any():

        median_value = X[column].median()

        if pd.isna(median_value):

            median_value = 0.0

        X[column] = X[column].fillna(
            median_value
        )


# ==========================================================
# Ensure Numeric Data
# ==========================================================

non_numeric = [

    column

    for column in X.columns

    if not pd.api.types.is_numeric_dtype(
        X[column]
    )

]


if non_numeric:

    raise TypeError(
        "Non-numeric features remain:\n"
        f"{non_numeric}"
    )


# ==========================================================
# Feature Engineering Summary
# ==========================================================

print()
print("=" * 70)
print("FEATURE MATRIX")
print("=" * 70)


print(
    f"Rows    : {X.shape[0]:,}"
)

print(
    f"Features: {X.shape[1]}"
)


display(
    X.head()
)


# ==========================================================
# Remove Low Variance Features
# ==========================================================

print()
print("=" * 70)
print("LOW VARIANCE FILTER")
print("=" * 70)


original_feature_count = X.shape[1]


variance_selector = VarianceThreshold(
    threshold=0.0
)


X_variance = variance_selector.fit_transform(
    X
)


selected_variance_columns = X.columns[
    variance_selector.get_support()
]


X = pd.DataFrame(

    X_variance,

    columns=selected_variance_columns,

    index=X.index

)


print(
    f"Original features       : {original_feature_count}"
)

print(
    f"Removed low-variance    : "
    f"{original_feature_count - X.shape[1]}"
)

print(
    f"Remaining features      : {X.shape[1]}"
)


# ==========================================================
# Correlation Filtering
# ==========================================================

print()
print("=" * 70)
print("CORRELATION FILTER")
print("=" * 70)


correlation_threshold = 0.95


correlation_matrix = X.corr().abs()


upper_triangle = correlation_matrix.where(

    np.triu(

        np.ones(
            correlation_matrix.shape
        ),

        k=1

    ).astype(bool)

)


correlated_columns = [

    column

    for column in upper_triangle.columns

    if any(
        upper_triangle[column]
        > correlation_threshold
    )

]


if correlated_columns:

    X = X.drop(
        columns=correlated_columns
    )


print(
    f"Highly correlated features removed : "
    f"{len(correlated_columns)}"
)

print(
    f"Remaining features                  : "
    f"{X.shape[1]}"
)


# ==========================================================
# Feature Selection
# ==========================================================

print()
print("=" * 70)
print("FEATURE SELECTION")
print("=" * 70)


k_features = min(
    20,
    X.shape[1]
)


if X.shape[1] > k_features:

    selector = SelectKBest(

        score_func=mutual_info_classif,

        k=k_features

    )


    X_selected = selector.fit_transform(

        X,

        y

    )


    selected_columns = X.columns[
        selector.get_support()
    ]


    X = pd.DataFrame(

        X_selected,

        columns=selected_columns,

        index=X.index

    )


    print(
        f"Selected features : {X.shape[1]}"
    )

else:

    print(
        f"Feature count already <= {k_features}."
    )

    print(
        "Feature selection not required."
    )


# ==========================================================
# Final Feature Matrix Validation
# ==========================================================

print()
print("=" * 70)
print("FINAL VALIDATION")
print("=" * 70)


if X.shape[1] == 0:

    raise ValueError(
        "Feature engineering produced zero features."
    )


if X.isna().sum().sum() > 0:

    raise ValueError(
        "Missing values remain after feature engineering."
    )


if not np.isfinite(
    X.to_numpy()
).all():

    raise ValueError(
        "Infinite values remain after feature engineering."
    )


print(
    "Feature matrix validation passed."
)


# ==========================================================
# Comparison
# ==========================================================

comparison = pd.DataFrame({

    "Stage": [

        "Original",

        "After Engineering",

        "Final"

    ],

    "Rows": [

        len(dataset),

        len(dataset),

        len(dataset)

    ],

    "Features": [

        dataset.shape[1] - 1,

        original_feature_count,

        X.shape[1]

    ]

})


print()
print("=" * 70)
print("FEATURE ENGINEERING COMPARISON")
print("=" * 70)


display(
    comparison
)


# ==========================================================
# Combine Features and Target
# ==========================================================

X_final = X.copy()

X_final[target] = y.values


# ==========================================================
# Output Directory
# ==========================================================

output_path = (
    PROJECT_ROOT /
    "Processed" /
    "feature_engineered_dataset.csv"
)

output_path.parent.mkdir(

    parents=True,

    exist_ok=True

)

# Save Dataset

X_final.to_csv(

    output_path,

    index=False

)

# ==========================================================
# Final Output
# ==========================================================

print()
print("=" * 70)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 70)


print(
    f"Final Dataset Shape : {X_final.shape}"
)

print(
    f"Final Features      : {X.shape[1]}"
)

print(
    f"Target              : {target}"
)

print(
    f"Saved File          : {output_path}"
)

print(
    f"File Exists         : {output_path.exists()}"
)


print()
print("=" * 70)
print("03 - FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
print("=" * 70)

print()
print(
    "Ready for 04 - Model Development."
)

print("=" * 70)