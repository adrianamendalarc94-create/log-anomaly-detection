# Log Anomaly Detection: Classical Machine Learning vs Deep Learning

## MSc Data Science Dissertation Project

**Author:** Luz Adriana Mendoza Alarcon  
**Programme:** MSc Data Science  
**University:** University of Essex  

---

## 1. Project Overview

This project investigates the suitability of Classical Machine Learning and Deep
Learning approaches for binary log anomaly detection using large-scale public
system log datasets.

The study provides a controlled experimental comparison between two modelling
families using the same datasets, data preparation strategy, held-out test
principle and evaluation framework.

The main datasets used in the study are:

- HDFS (Hadoop Distributed File System)
- BGL (Blue Gene/L)

The project evaluates four Classical Machine Learning models and three Deep
Learning models.

### Classical Machine Learning

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

### Deep Learning

- Convolutional Neural Network (CNN)
- Long Short-Term Memory (LSTM)
- Transformer

The primary evaluation metric is F1-score, supported by Precision, Recall,
Accuracy and ROC-AUC.

---

## 2. Research Question

> **Which machine learning approach provides the best balance between anomaly
> detection performance and computational practicality across heterogeneous
> large-scale system log datasets?**

The project focuses on empirical comparison rather than assuming that a more
complex model will necessarily provide better anomaly detection performance.

---

## 3. Main Objective

The objective is to determine how Classical Machine Learning and Deep Learning
perform under a common experimental framework and to identify which modelling
approaches provide the most suitable balance between predictive performance
and practical computational requirements.

---

## 4. Key Contributions

This project provides three main contributions.

### 4.1 Empirical contribution

A controlled comparison of four Classical Machine Learning models and three
Deep Learning models across two large-scale public log datasets.

### 4.2 Methodological contribution

A modular and reusable Python framework that separates:

- project configuration
- dataset discovery
- data loading
- data profiling
- preprocessing
- feature engineering
- model creation
- model training
- model storage
- model evaluation
- result visualisation

### 4.3 Practical contribution

The experimental results provide evidence that increasing model complexity
does not automatically lead to better anomaly detection performance.
Performance depends on the interaction between the modelling approach,
dataset characteristics, feature representation and computational cost.

---

# 5. Project Architecture

The project follows a modular pipeline based on separation of responsibilities.


                         PROJECT CONFIGURATION
                                  |
                                  v
                           DATA DISCOVERY
                                  |
                                  v
                            DATA LOADER
                                  |
                                  v
                           DATA PROFILER
                                  |
                                  v
                            PREPROCESSOR
                                  |
                                  v
                        FEATURE ENGINEERING
                                  |
                                  v
                     +------------+------------+
                     |                         |
                     v                         v
               CLASSICAL ML              DEEP LEARNING
                     |                         |
                     v                         v
               MODEL FACTORY            DEEP MODEL FACTORY
                     |                         |
                     v                         v
                  TRAINER                DEEP TRAINER
                     |                         |
                     +------------+------------+
                                  |
                                  v
                          MODEL REPOSITORY
                                  |
                                  v
                              EVALUATOR
                                  |
                                  v
                       RESULTS VISUALIZER
                                  |
                                  v
                       EXPERIMENTAL RESULTS



# 6. Project Structure

The recommended project structure is:

Dissertation Project/

│

├── Data/

│   ├── HDFS_v1/

│   │   ├── HDFS.log

│   │   └── README.md

│   │

│   └── BGL/

│       ├── BGL.log

│       └── README.md

│

├── Notebooks/

│   ├── 01_dataset_exploration.py

│   ├── 02_data_profiling.py

│   ├── 03_feature_engineering.py

│   ├── 04_model_development.py

│   └── 05_experimental_evaluation.py

│

├── src/

│   ├── project_config.py

│   ├── data_loader.py

│   ├── data_profiler.py

│   ├── preprocessing.py

│   ├── feature_engineering.py

│   ├── model_factory.py

│   ├── deep_model_factory.py

│   ├── trainer.py

│   ├── deep_trainer.py

│   ├── model_repository.py

│   ├── evaluator.py

│   └── results_visualizer.py

│

├── Processed/

│   ├── feature_engineered_dataset.csv

│   ├── test_dataset.csv

│   └── label_mapping.csv

│

├── models/

│   ├── classical/

│   └── deep_learning/

│

├── figures/

│   ├── model_ranking.png

│   └── category_comparison.png

│

├── requirements.txt

├── README.md

└── dissertation/

> The exact directory names may vary slightly between local configurations.  
> The important principle is that raw data, source modules, processed data,  
> trained models and visual outputs remain separated.


# 7. Components

## 7.1 `project_config.py`

Responsible for project and dataset discovery.

Main responsibilities:

-   Select the dataset folder.
-   Recursively scan files.
-   Build a file inventory.
-   Generate project metadata.
-   Store project configuration.

The module does not load or modify the dataset.

This allows the project to work with different folder structures rather than  
assuming a fixed `data/raw/` directory.

----------

## 7.2 `data_loader.py`

Provides a reusable interface for locating and loading datasets.

Supported formats include:

-   CSV
-   LOG
-   TXT
-   JSON
-   NPZ

The loader identifies the appropriate loading method according to the file  
extension.

It does not perform preprocessing or modelling.

----------

## 7.3 `data_profiler.py`

Analyses the selected dataset before transformation.

The profiler examines:

-   dataset dimensions
-   memory usage
-   feature types
-   missing values
-   duplicate rows
-   constant columns
-   high-cardinality variables
-   potential target variables
-   class distributions
-   overall data quality

The profiler does not modify the original dataset.
## 7.4 `preprocessing.py`

Provides general preprocessing operations, including:

-   duplicate removal
-   constant feature removal
-   missing-value handling
-   data-type conversion
-   categorical encoding
-   numerical scaling

The module is designed to keep data preparation separate from model  
development.

----------

## 7.5 `feature_engineering.py`

Provides feature-level transformations.

Implemented operations include:

-   low-variance filtering
-   correlation filtering
-   Mutual Information feature selection
-   PCA
-   additional feature transformation capabilities

The final dissertation experiments use the feature-engineering configuration  
defined in the experimental notebooks.

----------

## 7.6 `model_factory.py`

Creates Classical Machine Learning models through a common interface.

Available models include:
Logistic Regression
Decision Tree
Random Forest
XGBoost
Support Vector Machine

The dissertation comparison focuses on:
Logistic Regression
Decision Tree
Random Forest
XGBoost

The Factory Design Pattern keeps model creation separate from training and  
evaluation.

## 7.7 `deep_model_factory.py`

Creates Deep Learning architectures using TensorFlow/Keras.

Available architectures include:

LSTM
Bidirectional LSTM
CNN
Transformer

The dissertation comparison focuses on:

LSTM
CNN
Transformer

The module is responsible for model construction only.
It does not load datasets, train models or evaluate results.

----------

## 7.8 `trainer.py`

Provides a common training interface for Classical Machine Learning models.

Responsibilities include:

-   model fitting
-   prediction
-   probability prediction
-   training-time measurement
-   training summaries
-   cross-validation support

The trainer does not load data or perform final model evaluation.

----------

## 7.9 `deep_trainer.py`

Provides a consistent training interface for TensorFlow/Keras models.

Responsibilities include:

-   model compilation
-   model training
-   prediction
-   probability prediction
-   training history
-   training-time measurement
-   training summaries

The default experimental configuration uses:

Optimizer: Adam
Epochs: 20
Batch size: 32

## 7.10 `model_repository.py`

Responsible for model persistence.

Classical Machine Learning models are stored using:

.joblib

Deep Learning models are stored using:

.keras

The repository provides functionality to:

-   save models
-   load models
-   save multiple models
-   load multiple models
-   list available models
-   check model availability

This keeps model storage separate from model training and evaluation.

----------

## 7.11 `evaluator.py`

Provides a unified evaluation framework.

The evaluation metrics include:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   ROC-AUC
-   Confusion Matrix
-   Classification Report

The main ranking criterion is:

> **F1-score**

This is particularly important for anomaly detection because the datasets  
contain substantially more normal observations than anomalous observations.

----------

## 7.12 `results_visualizer.py`

Generates visual representations of experimental results.

Supported visualisations include:

-   model ranking
-   Classical ML vs Deep Learning comparison
-   confusion matrices
-   ROC curves
-   training histories

The module stores generated figures separately from the modelling code.

----------

# 8. Experimental Workflow
The project is executed sequentially.

01 Dataset Exploration
        ↓
02 Data Profiling
        ↓
03 Feature Engineering
        ↓
04 Model Development
        ↓
05 Experimental Evaluation
        ↓
Results and Analysis

Each stage builds on the outputs of the previous stage.

# 9. Notebook 01 — Dataset Exploration

### File

Notebooks/01_dataset_exploration.py

### Purpose

Explores the selected dataset folder before loading and modelling.

The notebook:

1.  Selects the project/data folder.
2.  Scans the directory recursively.
3.  Generates a file inventory.
4.  Generates metadata.
5.  Analyses file extensions.
6.  Analyses file sizes.
7.  Identifies the most relevant dataset.
8.  Loads the selected dataset for initial exploration.

No machine learning model is trained at this stage.

----------

# 10. Notebook 02 — Data Profiling

### File

Notebooks/02_data_profiling.py

### Purpose

Provides a detailed structural and quality assessment of the selected  
dataset.

The notebook analyses:

-   dimensions
-   feature types
-   missing values
-   duplicates
-   constant features
-   high cardinality
-   target candidates
-   class distribution
-   data quality

The dataset is not modified during profiling.

----------

# 11. Notebook 03 — Feature Engineering

### File

Notebooks/03_feature_engineering.py

### Purpose

Applies the selected feature-engineering operations and produces:

Processed/feature_engineered_dataset.csv

The current experimental configuration enables:

Low-variance filtering: ON
Correlation filtering: ON
Mutual Information selection: ON
PCA: OFF

The resulting dataset is used by the model-development stage.

----------

# 12. Notebook 04 — Model Development

### File

Notebooks/04_model_development.py

### Purpose

Trains the selected Classical Machine Learning and Deep Learning models.

The experimental comparison contains:

### Classical ML

Logistic Regression
Decision Tree
Random Forest
XGBoost

### Deep Learning

CNN
LSTM
Transformer

The experimental train/test configuration is:

Test size: 20%
Random state: 42
Stratification: enabled

Deep Learning uses:

Optimizer: Adam
Epochs: 20
Batch size: 32

Trained models are saved to:

models/classical/
models/deep_learning/

----------

# 13. Notebook 05 — Experimental Evaluation

### File

Notebooks/05_experimental_evaluation.py

### Purpose

Evaluates the trained models using the held-out test set.

The evaluation process:

1.  Loads the processed experimental data.
2.  Loads the saved models.
3.  Generates predictions.
4.  Calculates evaluation metrics.
5.  Ranks the models using F1-score.
6.  Compares Classical ML and Deep Learning.
7.  Generates visualisations.
8.  Produces the final experimental comparison.

The main output is a model comparison table containing:

Accuracy
Precision
Recall
F1-Score
ROC-AUC

The evaluation framework uses the same held-out test principle across the  
selected models.

----------

# 14. Installation

## 14.1 Requirements

Recommended environment:

Python 3.11+

The project requires common data science and machine learning libraries,  
including:

numpy
pandas
matplotlib
scikit-learn
xgboost
tensorflow
joblib

----------

## 14.2 Create a Virtual Environment

From the project root:

### Windows

python -m venv .venv

Activate it:

.venv\Scripts\activate

### macOS / Linux

python3 -m venv .venv

source .venv/bin/activate

----------

## 14.3 Install Dependencies

If `requirements.txt` is available:

pip install -r requirements.txt

Alternatively:

pip install numpy pandas matplotlib scikit-learn xgboost tensorflow joblib

----------

# 15. How to Run the Project

Always run the notebooks/scripts in the following order.

## Step 1 — Dataset Exploration

python .\Notebooks\01_dataset_exploration.py

Select the dataset folder when prompted.

For example:

Data/HDFS_v1

or:

Data/BGL

----------

## Step 2 — Data Profiling

python .\Notebooks\02_data_profiling.py

This generates the dataset profile and identifies potential data-quality  
issues before modelling.

## Step 3 — Feature Engineering

python .\Notebooks\03_feature_engineering.py

This generates:

Processed/feature_engineered_dataset.csv

----------

## Step 4 — Model Development

python .\Notebooks\04_model_development.py

This trains the selected models and stores them in:

models/classical/

models/deep_learning/

----------

## Step 5 — Experimental Evaluation

python .\Notebooks\05_experimental_evaluation.py

This evaluates all trained models and generates the comparison results and  
visualisations.

----------

# 16. Running the Project for HDFS

Place the HDFS dataset inside:

Data/HDFS_v1/

Then execute:

python .\Notebooks\01_dataset_exploration.py

python .\Notebooks\02_data_profiling.py

python .\Notebooks\03_feature_engineering.py

python .\Notebooks\04_model_development.py

python .\Notebooks\05_experimental_evaluation.py

The final results can then be used for the HDFS experimental analysis.

----------

# 17. Running the Project for BGL

Place the BGL dataset inside:

Data/BGL/

Then execute:

python .\Notebooks\01_dataset_exploration.py

python .\Notebooks\02_data_profiling.py

python .\Notebooks\03_feature_engineering.py

python .\Notebooks\04_model_development.py

python .\Notebooks\05_experimental_evaluation.py

The same workflow is reused for BGL, allowing the modelling framework to be  
applied consistently across datasets.

----------

# 18. Reproducibility

The experiments use a fixed random state:

random_state = 42

The train/test split uses:

80% training
20% testing

with stratification enabled.

The same evaluation framework is applied across the selected models.

Deep Learning experiments use fixed training settings:

Optimizer: Adam
Epochs: 20
Batch size: 32

These settings are documented to make the experimental process easier to  
reproduce.

----------

# 19. Outputs

The project produces several types of outputs.

## Processed datasets

Processed/

Examples:

feature_engineered_dataset.csv
test_dataset.csv
label_mapping.csv

## Trained Classical ML models

models/classical/

Stored as:
.joblib

## Trained Deep Learning models

models/deep_learning/

Stored as:
.keras

## Visualisations

figures/

Examples:
model_ranking.png
category_comparison.png

----------

# 20. Evaluation Strategy

Because log anomaly detection is generally affected by class imbalance,  
Accuracy is not used as the sole criterion for model selection.

The primary ranking metric is:
F1-score

The evaluation framework also considers:
Precision
Recall
Accuracy
ROC-AUC
Confusion Matrix
Training Time

The final interpretation therefore considers both predictive performance and  
practical computational requirements.

----------

# 21. Experimental Comparison

The project evaluates performance at two levels.

### Individual model comparison

Each model is ranked according to its predictive performance.

### Model-family comparison

The average performance of:

Classical Machine Learning

is compared with:

Deep Learning

This distinction is important because the best individual model is not  
necessarily representative of the overall modelling family.

----------

# 22. Main Findings

The experiments show that Classical Machine Learning provides stronger  
overall performance under the experimental conditions used in this study.

For HDFS:

Best model: XGBoost

F1-score: 0.8972

For BGL:

Best model: Random Forest

F1-score: 0.9411

The results also show that model performance is dataset-dependent.

XGBoost achieved the strongest result on HDFS, while Random Forest achieved the  
strongest result on BGL.

At the model-family level, Classical Machine Learning achieved a higher  
average F1-score than Deep Learning across the evaluated datasets.

The results therefore do not support the assumption that increased model  
complexity automatically produces better anomaly detection performance.

Instead, model selection should consider:

-   dataset characteristics
-   feature representation
-   anomaly distribution
-   predictive performance
-   computational requirements

----------

# 23. Interpretation and Scope

The results should be interpreted within the experimental conditions of this  
study.

The project uses public benchmark log datasets and a controlled offline  
evaluation framework.

It does not claim to reproduce a complete production deployment environment.

The study does not directly evaluate:

-   real-time streaming detection
-   inference latency in production
-   memory consumption during deployment
-   energy consumption
-   concept drift
-   online model adaptation

These areas represent opportunities for future research.

----------

# 24. Reusability

One of the main design goals of the project is reusability.

The pipeline does not require a fixed dataset folder structure.

`ProjectConfig` dynamically discovers the selected folder and creates an  
inventory of its contents.

`DataLoader` supports multiple file formats.

`DataProfiler` analyses datasets before transformation.

The model factories allow additional machine learning architectures to be  
introduced without rewriting the training and evaluation framework.

This makes the project suitable as a foundation for future experiments with  
additional datasets and modelling approaches.

----------

# 25. Design Principles

The implementation follows several software engineering principles.

### Single Responsibility Principle

Each major module has one primary responsibility.

For example:

DataLoader       → data loading

DataProfiler     → profiling

FeatureEngineer  → feature engineering

Trainer          → model training

Evaluator        → evaluation

ModelRepository  → model persistence

### Factory Design Pattern

The model factories centralise model construction and provide a consistent  
interface for creating different algorithms.

### Separation of Concerns

Dataset discovery, preprocessing, feature engineering, modelling, evaluation  
and visualisation are implemented as separate stages.

This reduces coupling and makes individual components easier to modify.

----------

# 26. Academic Context

This software project forms the experimental component of an MSc Data Science  
dissertation at the University of Essex.

The framework was developed to support a controlled empirical comparison of  
Classical Machine Learning and Deep Learning approaches for log anomaly  
detection.

The implementation is therefore not intended only as a software application.  
It acts as the experimental infrastructure supporting the research question,  
methodology, results and conclusions presented in the dissertation.

----------

# 27. Limitations

The current implementation has several limitations.

1.  The experiments rely on public benchmark datasets.
2.  The datasets represent different large-scale computing environments.
3.  The experiments use engineered numerical representations.
4.  Deep Learning models are evaluated under the same engineered feature  
    representation rather than using a dedicated natural-language log  
    representation.
5.  The experiments are performed offline using a held-out test set.
6.  Deployment-level latency and resource consumption are not directly measured.
7.  The selected models and hyperparameters represent a controlled experimental  
    configuration rather than an exhaustive hyperparameter search.

These limitations define the scope of the conclusions and provide clear  
directions for future work.

----------

# 28. Future Work

Potential extensions include:

-   sequence-based log modelling
-   richer semantic representations of log messages
-   transformer-based log-language models
-   online and streaming anomaly detection
-   concept-drift evaluation
-   automated hyperparameter optimisation
-   additional public datasets such as Thunderbird
-   inference latency benchmarking
-   memory and energy profiling
-   deployment in cloud infrastructure

A particularly important extension would be to provide Deep Learning models  
with explicit multi-event log sequences rather than only engineered tabular  
representations.

----------

# 29. Reproducibility Checklist

Before running the project, verify:

-   Python environment is activated.
-   Required packages are installed.
-   Dataset is stored inside `Data/`.
-   `src/` is present.
-   `Notebooks/` is present.
-   The correct dataset folder is selected.
-   The notebooks are executed in order.
-   The processed dataset is generated before model training.
-   Models are successfully saved.
-   Experimental evaluation is executed after training.

----------

# 30. Summary

This project implements a modular experimental framework for comparing  
Classical Machine Learning and Deep Learning approaches to log anomaly  
detection.

The framework combines automatic dataset discovery, data profiling,  
preprocessing, feature engineering, model development, model persistence,  
evaluation and visualisation into a reproducible workflow.

The experimental results indicate that Classical Machine Learning can provide  
stronger predictive performance and lower modelling complexity under the  
selected experimental conditions, while also demonstrating that no single  
algorithm is universally optimal across different log datasets.

The central finding is therefore not simply that Classical Machine Learning  
outperforms Deep Learning, but that **model suitability depends on the  
interaction between dataset characteristics, feature representation,  
predictive performance and computational practicality**.

----------

## Author

**Luz Adriana Mendoza Alarcon**

MSc Data Science  
University of Essex
