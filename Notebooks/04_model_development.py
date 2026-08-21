# -*- coding: utf-8 -*-

"""
==========================================================
04 - MODEL DEVELOPMENT
==========================================================

MSc Data Science Dissertation

Purpose
-------
Train and compare:

1. Classical Machine Learning models
2. Deep Learning models

Selected models
---------------

Classical ML:
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - XGBoost

Deep Learning:
    - CNN
    - LSTM
    - Transformer


The selection is designed to provide methodological
diversity while keeping the experiment computationally
manageable.

Pipeline
-------
03_feature_engineering
        ↓
Processed/feature_engineered_dataset.csv
        ↓
04_model_development
        ├── Classical ML
        └── Deep Learning
        ↓
Training artefacts
        ↓
05_model_evaluation

==========================================================
"""


# ==========================================================
# Imports
# ==========================================================

import warnings

warnings.filterwarnings("ignore")

import sys
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import matplotlib.pyplot as plt


# ==========================================================
# Project Root
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )


# ==========================================================
# Project Modules
# ==========================================================

from Src.project_config import ProjectConfig
from Src.model_factory import ModelFactory
from Src.trainer import Trainer
from Src.deep_model_factory import DeepModelFactory
from Src.deep_trainer import DeepTrainer
from Src.model_repository import ModelRepository


# ==========================================================
# Display Helper
# ==========================================================

def display(obj):

    if hasattr(obj, "to_string"):

        print(
            obj.to_string()
        )

    else:

        print(obj)


# ==========================================================
# Project Configuration
# ==========================================================

print("=" * 70)
print("04 - MODEL DEVELOPMENT")
print("=" * 70)


config = ProjectConfig()

config.select_root_directory()

config.scan_project()

config.generate_metadata()


# ==========================================================
# Project Summary
# ==========================================================

print()
print("=" * 70)
print("PROJECT SUMMARY")
print("=" * 70)

config.summary()


# ==========================================================
# Output Directory
# ==========================================================

PROCESSED_DIR = PROJECT_ROOT / "Processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# Locate Feature Engineered Dataset
# ==========================================================

dataset_path = (

    PROCESSED_DIR /

    "feature_engineered_dataset.csv"

)


print()
print("=" * 70)
print("LOADING FEATURE-ENGINEERED DATASET")
print("=" * 70)

print(
    f"Dataset Path : {dataset_path}"
)


# ==========================================================
# Validate Dataset
# ==========================================================

if not dataset_path.exists():

    raise FileNotFoundError(

        "Feature-engineered dataset was not found.\n\n"

        f"Expected location:\n{dataset_path}\n\n"

        "Run 03_feature_engineering.py first."

    )


# ==========================================================
# Load Dataset
# ==========================================================

dataset = pd.read_csv(
    dataset_path
)


print()
print(
    "Dataset loaded successfully."
)

print(
    f"Rows    : {dataset.shape[0]:,}"
)

print(
    f"Columns : {dataset.shape[1]}"
)

print()

display(
    dataset.head()
)


# ==========================================================
# Detect Target
# ==========================================================

print()
print("=" * 70)
print("TARGET DETECTION")
print("=" * 70)


target_candidates = [

    "Label",
    "label",
    "Target",
    "target",
    "Class",
    "class",
    "Anomaly",
    "anomaly",
    "Status",
    "status"

]

target = None


for candidate in target_candidates:

    if candidate in dataset.columns:

        target = candidate

        break


if target is None:

    raise ValueError(

        "Target column could not be detected.\n\n"

        f"Available columns:\n{list(dataset.columns)}"

    )


print(
    f"Target column : {target}"
)


# ==========================================================
# NORMALISE DATASET-SPECIFIC TARGET
# ==========================================================

if target.lower() == "label":

    unique_labels = dataset[target].dropna().unique()

    # BGL dataset:
    # "-" represents normal records.
    # Any other label represents an anomaly.
    #
    # Convert to the same semantic representation used
    # throughout the pipeline:
    #
    # Fail    = anomaly
    # Success = normal

    if "-" in unique_labels and len(unique_labels) > 2:

        print()
        print("BGL target format detected.")

        dataset[target] = dataset[target].apply(

            lambda value:
                "Success" if value == "-" else "Fail"

        )

        print(
            "BGL labels converted to binary anomaly labels."
        )


print()
print(
    f"Target classes : {dataset[target].unique().tolist()}"
)

print()
print("Target distribution:")

print(
    dataset[target].value_counts()
)
print()
print("Target distribution:")
print(dataset[target].value_counts())

# ==========================================================
# Separate Features and Target
# ==========================================================

X = dataset.drop(
    columns=[target]
).copy()


y = dataset[target].copy()


print()
print("=" * 70)
print("FEATURE / TARGET STRUCTURE")
print("=" * 70)

print(
    f"Features : {X.shape[1]}"
)

print(
    f"Samples  : {X.shape[0]:,}"
)

print(
    f"Target   : {target}"
)

print()

print(
    "Target distribution:"
)


target_distribution = (

    y.value_counts()

    .rename_axis("Class")

    .reset_index(
        name="Count"
    )

)


target_distribution["Percentage"] = (

    target_distribution["Count"]

    / len(y)

    * 100

).round(2)


display(
    target_distribution
)


# ==========================================================
# Validate Feature Data
# ==========================================================

print()
print("=" * 70)
print("FEATURE VALIDATION")
print("=" * 70)


non_numeric_columns = [

    column

    for column in X.columns

    if not pd.api.types.is_numeric_dtype(
        X[column]
    )

]


if len(non_numeric_columns) > 0:

    print(
        "Non-numeric feature columns detected:"
    )

    for column in non_numeric_columns:

        print(
            f" - {column}"
        )

    raise TypeError(

        "The feature-engineered dataset contains "
        "non-numeric columns.\n"

        "The preprocessing stage must convert "
        "all model features to numeric values."

    )


missing_values = int(
    X.isna().sum().sum()
)


print(
    f"Missing feature values : {missing_values:,}"
)


if missing_values > 0:

    raise ValueError(

        "Missing values were detected in the "
        "feature-engineered dataset.\n"

        "Handle missing values in the preprocessing "
        "stage before model development."

    )


# ==========================================================
# Train / Test Split
# ==========================================================

print()
print("=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)


X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)


print(
    f"Training samples : {len(X_train):,}"
)

print(
    f"Testing samples  : {len(X_test):,}"
)

print(
    f"Training ratio   : {len(X_train) / len(X):.2%}"
)

print(
    f"Testing ratio    : {len(X_test) / len(X):.2%}"
)


# ==========================================================
# Save Experimental Split
# ==========================================================

print()
print("=" * 70)
print("SAVING EXPERIMENTAL SPLIT")
print("=" * 70)


train_dataset = X_train.copy()

train_dataset[target] = y_train.values


test_dataset = X_test.copy()

test_dataset[target] = y_test.values


train_path = (

    PROCESSED_DIR /

    "train_dataset.csv"

)


test_path = (

    PROCESSED_DIR /

    "test_dataset.csv"

)


train_dataset.to_csv(

    train_path,

    index=False

)


test_dataset.to_csv(

    test_path,

    index=False

)


print(
    f"Training dataset saved to:\n{train_path}"
)

print(
    f"Testing dataset saved to:\n{test_path}"
)


# ==========================================================
# ==========================================================
# CLASSICAL MACHINE LEARNING
# ==========================================================
# ==========================================================

print()
print("=" * 70)
print("CLASSICAL MACHINE LEARNING")
print("=" * 70)


# ==========================================================
# Selected Classical Models
# ==========================================================
#
# SVM is intentionally excluded because it is too
# computationally expensive for the current dataset size.
#
# The remaining four provide a useful comparison across:
#
# Logistic Regression
# Decision Tree
# Random Forest
# XGBoost
# ==========================================================

CLASSICAL_MODELS = [

    "logistic_regression",

    "decision_tree",

    "random_forest",

    "xgboost"

]


print()
print("Selected Classical Models:")

for model_name in CLASSICAL_MODELS:

    print(
        f" - {model_name}"
    )


# ==========================================================
# Model Factory
# ==========================================================

factory = ModelFactory()


print()
print("Available Classical Models:")

display(
    factory.model_information()
)


# ==========================================================
# Train Classical Models
# ==========================================================

trained_models = {}

classical_training_summaries = []


for model_name in CLASSICAL_MODELS:

    print()
    print("-" * 70)

    print(
        f"Training Classical Model -> {model_name}"
    )

    print("-" * 70)


    # ------------------------------------------------------
    # Create Model
    # ------------------------------------------------------

    model = factory.create(
        model_name
    )


    # ------------------------------------------------------
    # Create Trainer
    # ------------------------------------------------------

    trainer = Trainer(
        model
    )


    # ------------------------------------------------------
    # Prepare target
    # ------------------------------------------------------

    if model_name == "xgboost":

        xgb_encoder = LabelEncoder()

        y_train_model = xgb_encoder.fit_transform(
            y_train
        )

    else:

        y_train_model = y_train

    # ------------------------------------------------------
    # Train
    # ------------------------------------------------------

    trainer.fit(

        X_train,

        y_train_model

    )


    # ------------------------------------------------------
    # Store Trainer
    # ------------------------------------------------------

    trained_models[model_name] = trainer


    # ------------------------------------------------------
    # Training Summary
    # ------------------------------------------------------

    summary = trainer.training_summary()


    if summary is not None:

        summary.insert(

            0,

            "Model Name",

            model_name

        )

        classical_training_summaries.append(
            summary
        )


# ==========================================================
# Classical Training Summary
# ==========================================================

print()
print("=" * 70)
print("CLASSICAL ML TRAINING SUMMARY")
print("=" * 70)


if len(classical_training_summaries) > 0:

    classical_summary = pd.concat(

        classical_training_summaries,

        ignore_index=True

    )

    display(
        classical_summary
    )

else:

    classical_summary = pd.DataFrame()

    print(
        "No classical training summaries available."
    )


# ==========================================================
# ==========================================================
# DEEP LEARNING
# ==========================================================
# ==========================================================

print()
print("=" * 70)
print("DEEP LEARNING")
print("=" * 70)


# ==========================================================
# Encode Target
# ==========================================================

print()
print(
    "Preparing target labels for Deep Learning..."
)


label_encoder = LabelEncoder()


y_train_encoded = label_encoder.fit_transform(
    y_train
)


y_test_encoded = label_encoder.transform(
    y_test
)


num_classes = len(
    label_encoder.classes_
)


print(
    f"Number of classes : {num_classes}"
)

print(
    f"Classes           : {list(label_encoder.classes_)}"
)


# ==========================================================
# Prepare Deep Learning Input
# ==========================================================

"""
The configured deep learning architectures require
3-dimensional input:

    (samples, timesteps, features)

The feature-engineered dataset is tabular.

Therefore the six numerical features are represented as:

    (samples, 6, 1)

This allows the selected CNN, LSTM and Transformer
architectures to process the feature representation.
"""


X_train_dl = np.asarray(

    X_train,

    dtype=np.float32

)


X_test_dl = np.asarray(

    X_test,

    dtype=np.float32

)


# ==========================================================
# Reshape
# ==========================================================

X_train_dl = X_train_dl.reshape(

    X_train_dl.shape[0],

    X_train_dl.shape[1],

    1

)


X_test_dl = X_test_dl.reshape(

    X_test_dl.shape[0],

    X_test_dl.shape[1],

    1

)


input_shape = X_train_dl.shape[1:]


print()
print("=" * 70)
print("DEEP LEARNING INPUT")
print("=" * 70)

print(
    f"Original feature shape : {X_train.shape}"
)

print(
    f"Deep Learning shape    : {X_train_dl.shape}"
)

print(
    f"Input shape            : {input_shape}"
)

print(
    f"Number of classes      : {num_classes}"
)


# ==========================================================
# Deep Model Factory
# ==========================================================

deep_factory = DeepModelFactory()


print()
print("Available Deep Learning Models:")

display(
    deep_factory.model_information()
)


# ==========================================================
# SELECTED DEEP LEARNING MODELS
# ==========================================================
#
# We deliberately select only three architectures.
#
# CNN:
# Efficient convolutional architecture.
#
# LSTM:
# Recurrent architecture for comparison.
#
# Transformer:
# Modern attention-based architecture.
#
# Bi-LSTM is excluded because it is more computationally
# expensive than standard LSTM while providing limited
# additional value for this experiment.
# ==========================================================

DEEP_MODELS = [

    "cnn",

    "lstm",

    "transformer"

]


print()
print("Selected Deep Learning Models:")

for model_name in DEEP_MODELS:

    print(
        f" - {model_name}"
    )


# ==========================================================
# Efficient Training Configuration
# ==========================================================

DEEP_EPOCHS = 10

DEEP_BATCH_SIZE = 256


print()
print(
    "Deep Learning Training Configuration:"
)

print(
    f"Maximum epochs : {DEEP_EPOCHS}"
)

print(
    f"Batch size     : {DEEP_BATCH_SIZE}"
)


# ==========================================================
# Train Deep Learning Models
# ==========================================================

deep_models = {}

deep_training_summaries = []


for model_name in DEEP_MODELS:

    print()
    print("-" * 70)

    print(
        f"Training Deep Learning Model -> {model_name}"
    )

    print("-" * 70)


    # ------------------------------------------------------
    # Create Model
    # ------------------------------------------------------

    model = deep_factory.create(

        model_name=model_name,

        input_shape=input_shape,

        num_classes=num_classes

    )


    # ------------------------------------------------------
    # Create Deep Trainer
    # ------------------------------------------------------

    trainer = DeepTrainer(
        model
    )


    # ------------------------------------------------------
    # Select Loss
    # ------------------------------------------------------

    if num_classes == 2:

        loss = "binary_crossentropy"

    else:

        loss = "sparse_categorical_crossentropy"


    # ------------------------------------------------------
    # Compile
    # ------------------------------------------------------

    trainer.compile(

        optimizer="adam",

        loss=loss,

        metrics=["accuracy"]

    )


    # ------------------------------------------------------
    # Train
    # ------------------------------------------------------
    #
    # A larger batch size is used to reduce the number of
    # iterations required per epoch on the large dataset.
    #
    # The test set remains available separately for the
    # final evaluation stage.
    # ------------------------------------------------------

    trainer.fit(

        X_train_dl,

        y_train_encoded,

        validation_data=(

            X_test_dl,

            y_test_encoded

        ),

        epochs=DEEP_EPOCHS,

        batch_size=DEEP_BATCH_SIZE,

        verbose=1

    )


    # ------------------------------------------------------
    # Store Trainer
    # ------------------------------------------------------

    deep_models[model_name] = trainer


    # ------------------------------------------------------
    # Training Summary
    # ------------------------------------------------------

    summary = trainer.training_summary()


    if summary is not None:

        summary.insert(

            0,

            "Model Name",

            model_name

        )

        deep_training_summaries.append(
            summary
        )


# ==========================================================
# Deep Learning Training Summary
# ==========================================================

print()
print("=" * 70)
print("DEEP LEARNING TRAINING SUMMARY")
print("=" * 70)


if len(deep_training_summaries) > 0:

    deep_summary = pd.concat(

        deep_training_summaries,

        ignore_index=True

    )

    display(
        deep_summary
    )

else:

    deep_summary = pd.DataFrame()

    print(
        "No deep learning training summaries available."
    )


# ==========================================================
# Combined Model Collection
# ==========================================================

all_models = {

    **trained_models,

    **deep_models

}

# ==========================================================
# Save Trained Models
# ==========================================================

print()
print("=" * 70)
print("SAVING TRAINED MODELS")
print("=" * 70)

repository = ModelRepository(config)

# Save Classical ML models
classical_saved = repository.save_all(
    trained_models,
    "classical"
)

# Save Deep Learning models
deep_saved = repository.save_all(
    deep_models,
    "deep_learning"
)

print()
print(
    f"Classical models saved : {len(classical_saved)}"
)

print(
    f"Deep Learning models saved : {len(deep_saved)}"
)

print()
print(
    f"Model directory : {repository.models_dir}"
)

# ==========================================================
# Model Development Summary
# ==========================================================

print()
print("=" * 70)
print("MODEL DEVELOPMENT COMPLETED")
print("=" * 70)


print(
    f"Classical ML models : {len(trained_models)}"
)

print(
    f"Deep Learning models: {len(deep_models)}"
)

print(
    f"Total models        : {len(all_models)}"
)


# ==========================================================
# Combined Model Registry
# ==========================================================

model_registry = []


for model_name in trained_models.keys():

    model_registry.append({

        "Model Name":
            model_name,

        "Model Family":
            "Classical ML",

        "Training Samples":
            len(X_train),

        "Testing Samples":
            len(X_test),

        "Status":
            "Trained"

    })


for model_name in deep_models.keys():

    model_registry.append({

        "Model Name":
            model_name,

        "Model Family":
            "Deep Learning",

        "Training Samples":
            len(X_train),

        "Testing Samples":
            len(X_test),

        "Status":
            "Trained"

    })


model_registry = pd.DataFrame(
    model_registry
)


print()
print("=" * 70)
print("MODEL REGISTRY")
print("=" * 70)

display(
    model_registry
)


# ==========================================================
# Save Model Registry
# ==========================================================

registry_path = (

    PROCESSED_DIR /

    "model_registry.csv"

)


model_registry.to_csv(

    registry_path,

    index=False

)


print()
print(
    f"Model registry saved to:\n{registry_path}"
)


# ==========================================================
# Save Deep Learning Label Mapping
# ==========================================================

label_mapping = pd.DataFrame({

    "Encoded Value":
        range(
            len(
                label_encoder.classes_
            )
        ),

    "Original Label":
        label_encoder.classes_

})


label_mapping_path = (

    PROCESSED_DIR /

    "label_mapping.csv"

)


label_mapping.to_csv(

    label_mapping_path,

    index=False

)


print(
    f"Label mapping saved to:\n{label_mapping_path}"
)


# ==========================================================
# Final Experimental Information
# ==========================================================

print()
print("=" * 70)
print("EXPERIMENT INFORMATION")
print("=" * 70)

print(
    f"Dataset                 : {dataset_path.name}"
)

print(
    f"Target                  : {target}"
)

print(
    f"Total samples           : {len(dataset):,}"
)

print(
    f"Features                : {X.shape[1]}"
)

print(
    f"Training samples        : {len(X_train):,}"
)

print(
    f"Testing samples         : {len(X_test):,}"
)

print(
    "Random state            : 42"
)

print(
    "Test size               : 20%"
)

print(
    f"Classical models        : {len(trained_models)}"
)

print(
    f"Deep Learning models    : {len(deep_models)}"
)

print()
print(
    "Selected Deep Learning models:"
)

for model_name in DEEP_MODELS:

    print(
        f" - {model_name}"
    )


# ==========================================================
# Final Message
# ==========================================================

print()
print("=" * 70)
print("04 - MODEL DEVELOPMENT COMPLETED SUCCESSFULLY")
print("=" * 70)

print()
print("Outputs generated:")

print(
    f"1. {train_path}"
)

print(
    f"2. {test_path}"
)

print(
    f"3. {registry_path}"
)

print(
    f"4. {label_mapping_path}"
)

print()
print(
    "Ready for model evaluation."
)

print("=" * 70)