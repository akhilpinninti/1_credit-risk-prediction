
# Credit Risk Prediction – Home Credit Default Risk

## 1. Project Overview

The objective of this project is to predict whether a customer applying for a loan is likely to repay it or default.

The project uses machine learning to analyse customer information, previous loans, repayment behaviour, credit history and financial conditions.

The final model is built using **LightGBM**, a gradient boosting algorithm designed to work efficiently with structured tabular data.

---

## 2. Problem Statement

Financial institutions receive thousands of loan applications. Approving loans without understanding a customer's financial behaviour can lead to financial losses.

This project addresses the problem by predicting the probability of loan default.

- **TARGET = 0:** Customer without recorded repayment difficulties under the dataset's target definition.
- **TARGET = 1:** Customer with repayment difficulties.

This is a **binary classification problem**.

---

## 3. Dataset

**Dataset:** Home Credit Default Risk

**Source:** https://www.kaggle.com/competitions/home-credit-default-risk/data

| Description | Value |
|---|---:|
| Training applicants | 307,511 |
| Testing applicants | 48,744 |
| Initial input features | 121 |
| Final input features | 196 |
| Default rate | 8.07% |
| Total relational data | Approximately 58 million rows |

### Dataset Files

| File | Description |
|---|---|
| application_train.csv | Customer information along with target labels. |
| application_test.csv | Customer information without target labels. |
| bureau.csv | Previous loans from other financial institutions. |
| bureau_balance.csv | Monthly status of previous external loans. |
| previous_application.csv | Previous loan applications submitted to Home Credit. |
| POS_CASH_balance.csv | Monthly information about previous consumer and cash loans. |
| installments_payments.csv | Previous loan repayment and installment history. |
| credit_card_balance.csv | Previous credit card balances and usage. |
| sample_submission.csv | Required format for submitting predictions to Kaggle. |
| HomeCredit_columns_description.csv | Description of dataset columns. |

The common customer identifier is `SK_ID_CURR`. Other identifiers connect individual loans with their historical records.

---

## 4. Complete Project Flowchart

```mermaid
flowchart TD
    A[Problem Definition] --> B[Home Credit Dataset]
    B --> C[Data Profiling]
    C --> D[Data Preprocessing]
    D --> E[Baseline LightGBM Model]
    E --> F[Baseline Evaluation]
    F --> G[Feature Engineering]
    G --> H[Merge Customer History]
    H --> I[196 Input Features]
    I --> J[LightGBM Training]
    J --> K[5-Fold Cross Validation]
    K --> L[Hyperparameter Tuning]
    L --> M[Final Model]
    M --> N[Performance Evaluation]
    M --> O[SHAP Explainability]
    M --> P[Risk Decile Analysis]
    M --> Q[Kaggle Predictions]
    Q --> R[Model Export]
    R --> S[Model Verification]
```

---

## 5. Project Folder Structure

```text
project_p1/
|
|-- README.md
|-- .gitignore
|
|-- src/
|   |-- profile_data.py
|   |-- baseline.py
|   |-- features.py
|   |-- train.py
|   |-- tune.py
|   |-- finalize.py
|   |-- export_model.py
|   |-- verify_export.py
|
|-- reports/
    |-- decile_table.csv
    |-- oof_predictions.npy
    |-- shap_beeswarm.png
    |-- shap_importance.png
```

---

## 6. Step-by-Step Project Explanation

### Step 1: Data Profiling

**File:** `src/profile_data.py`

Before training a model, we need to understand the dataset.

This stage examines:

- Number of rows and columns.
- Numerical and categorical features.
- Missing values.
- Unique customer identifiers.
- Unusual numerical values.
- Distribution of target labels.
- Relationships between dataset tables.

For example, the dataset contains an unusual value of `365243` in `DAYS_EMPLOYED`. This represents a special placeholder rather than an actual employment duration.

Identifying such values helps prevent misleading information from entering the model.

**Purpose:** Understand the quality, structure and characteristics of the raw data.

---

### Step 2: Baseline Model

**File:** `src/baseline.py`

A baseline model is the initial model used as a reference for future improvements.

At this stage, only the main application dataset is used.

The model learns from 121 input features without including additional behavioural features from the historical tables.

**Algorithm:** LightGBM

**Baseline ROC-AUC:** 0.75857

The baseline helps determine whether later improvements actually benefit the model.

---

### Step 3: Feature Engineering

**File:** `src/features.py`

Feature engineering means converting existing data into more meaningful information that helps the model make better predictions.

A customer may have multiple previous loans, credit cards and repayment records.

Instead of passing millions of individual historical records directly into the model, the information is summarized at the customer level.

For example, if a customer has five previous loans, useful features could include:

- Average previous loan amount.
- Number of previous loans.
- Maximum outstanding debt.
- Average repayment delay.
- Previous loan rejection history.

#### Behavioural Features

| Dataset | Information extracted |
|---|---|
| Bureau | External loan history and outstanding debt. |
| Bureau Balance | Historical monthly credit status. |
| Previous Application | Previous loan requests and approval behaviour. |
| Installments Payments | Repayment delays and payment behaviour. |
| POS Cash Balance | Previous loan repayment status. |
| Credit Card Balance | Credit card usage and financial behaviour. |

#### Financial Ratio Features

Four additional financial ratios are created.

**Credit-to-Income Ratio**

`Loan Amount / Annual Income`

Measures the size of the loan compared with the customer's income.

**Annuity-to-Income Ratio**

`Annuity Amount / Annual Income`

Measures the repayment burden relative to income.

**Credit Term**

`Loan Amount / Annuity Amount`

Provides an approximate indication of the repayment duration.

**Employment-to-Age Ratio**

`Employment Duration / Customer Age`

Provides information about employment history relative to age.

#### Feature Count

| Feature category | Count |
|---|---:|
| Original features | 121 |
| Historical aggregate features | 71 |
| Financial ratio features | 4 |
| Final features | 196 |

The processed historical tables are cached using Parquet files to avoid repeating expensive preprocessing operations.

**Purpose:** Give the model a better understanding of each customer's financial behaviour.

---

### Step 4: Model Training

**File:** `src/train.py`

After feature engineering, the enhanced dataset is used to train the LightGBM model.

LightGBM is based on gradient boosting, where multiple decision trees work together to produce a prediction.

Each successive tree attempts to improve the predictions made by the existing trees.

#### Why LightGBM?

- Suitable for structured financial datasets.
- Efficient training on large datasets.
- Supports missing values.
- Captures complex relationships between features.
- Provides feature importance and prediction explanations.

#### Training Process

```text
Processed Dataset
       |
Separate Features and Target
       |
5-Fold Cross Validation
       |
Train LightGBM Models
       |
Generate Validation Predictions
       |
Calculate ROC-AUC
```

**ROC-AUC after feature engineering:** 0.78521

The improvement demonstrates that historical financial information helps the model distinguish between risky and less risky customers.

---

### Step 5: Cross Validation

The project uses five-fold cross validation to evaluate model performance.

The training dataset is divided into five parts.

During each iteration, four parts are used for training and the remaining part is used for validation.

| Iteration | Training folds | Validation fold |
|---|---|---|
| 1 | 2, 3, 4, 5 | 1 |
| 2 | 1, 3, 4, 5 | 2 |
| 3 | 1, 2, 4, 5 | 3 |
| 4 | 1, 2, 3, 5 | 4 |
| 5 | 1, 2, 3, 4 | 5 |

Each training customer receives a prediction from a model that did not train on that customer's row.

These are called **Out-of-Fold (OOF) predictions**.

The predictions are combined and evaluated to calculate the overall OOF ROC-AUC.

---

### Step 6: Hyperparameter Tuning

**File:** `src/tune.py`

Hyperparameters are settings that control how a machine learning model learns.

Different configurations are evaluated to identify settings that improve model performance.

| Hyperparameter | Selected value | Purpose |
|---|---:|---|
| num_leaves | 63 | Controls tree complexity. |
| learning_rate | 0.03 | Controls the contribution of each new tree. |
| min_child_samples | 100 | Prevents trees from creating very small leaf groups. |
| L1 regularization | Enabled | Helps control model complexity. |
| L2 regularization | Enabled | Helps reduce overfitting. |

The experiments also examine class weighting because the dataset contains significantly fewer default cases than non-default cases.

**ROC-AUC after tuning:** 0.78894

---

### Step 7: Final Model and Evaluation

**File:** `src/finalize.py`

This stage brings together the engineered features and selected model configuration.

It performs final model training and evaluation, generates prediction outputs and produces reports for understanding the model.

The main outputs include:

- Out-of-fold predictions.
- Kaggle submission predictions.
- SHAP feature importance.
- SHAP beeswarm visualization.
- Customer risk decile analysis.

---

## 7. Evaluation Metric – ROC-AUC

ROC-AUC measures how effectively the model ranks defaulting customers above non-defaulting customers.

Its value generally ranges between 0 and 1.

| ROC-AUC | Interpretation |
|---|---|
| 0.50 | Random ranking |
| 0.70 | Reasonable discrimination |
| 0.80 | Good discrimination |
| 0.90 | Excellent discrimination |
| 1.00 | Perfect discrimination |

### Why Not Accuracy?

Only around 8% of customers belong to the default class.

A model that predicts every customer as a non-defaulting customer could achieve approximately 92% accuracy while failing to identify risky customers.

Therefore, accuracy alone would be misleading.

ROC-AUC is used to evaluate how effectively the model separates the two classes.

---

## 8. Model Explainability – SHAP

SHAP stands for SHapley Additive exPlanations.

It helps explain why a machine learning model produces a particular prediction.

For example, a customer's predicted risk may increase because of high outstanding debt or poor repayment history.

SHAP helps identify the contribution of individual features to the model's output.

### SHAP Feature Importance

**File:** `reports/shap_importance.png`

![SHAP Feature Importance](reports/shap_importance.png)

This graph shows which features have the greatest overall influence on the model.

Important features include external credit scores, historical debt ratios and estimated credit term.

### SHAP Beeswarm Plot

**File:** `reports/shap_beeswarm.png`

![SHAP Beeswarm Plot](reports/shap_beeswarm.png)

This graph shows how different feature values influence predictions across customers.

- Positive SHAP values increase the model's raw default-risk score.
- Negative SHAP values decrease the model's raw default-risk score.
- Colour represents the relative feature value.

---

## 9. Risk Decile Analysis

**File:** `reports/decile_table.csv`

Customers are ranked according to their predicted default probabilities and divided into ten groups.

Each group is called a decile.

```text
Decile 0  --> Lowest predicted risk
Decile 1  --> Low predicted risk
Decile 2
Decile 3
Decile 4
Decile 5
Decile 6
Decile 7
Decile 8  --> High predicted risk
Decile 9  --> Highest predicted risk
```

The reported analysis shows:

- Lowest-risk group default rate: approximately 0.8%.
- Highest-risk group default rate: approximately 30.4%.
- The highest-risk 20% of customers contain approximately 57% of all recorded defaults.

This demonstrates the usefulness of the model for ranking customers according to credit risk.

---

## 10. Project Results

| Model stage | Features | OOF ROC-AUC |
|---|---:|---:|
| Baseline LightGBM | 121 | 0.75857 |
| LightGBM with feature engineering | 196 | 0.78521 |
| Tuned LightGBM | 196 | 0.78894 |

### Kaggle Results

| Evaluation | ROC-AUC |
|---|---:|
| Public leaderboard | 0.79409 |
| Private leaderboard | 0.78520 |

### Performance Improvement

```text
Baseline Model          75.86%
Feature Engineering     78.52%
Hyperparameter Tuning   78.89%
```

The final model improved the baseline ROC-AUC by approximately 3.04 percentage points.

Feature engineering contributed most of the improvement, followed by hyperparameter tuning.

These percentages represent ROC-AUC scores, not classification accuracy.

The results are reported by the original reference repository and have not been independently reproduced in this local copy.

---

## 11. Model Exporting and Verification

### Model Exporting

**File:** `src/export_model.py`

This file reruns the final training pipeline and prepares the model artifacts for future use.

It checks whether the regenerated predictions exactly match the original reference predictions before exporting the model.

### Model Verification

**File:** `src/verify_export.py`

This file checks whether the exported model produces the expected predictions.

The purpose is to ensure that saving and loading the model does not change its prediction behaviour.

These files are retained for understanding the complete model lifecycle, although cloud deployment has been removed from this local copy.

---

## 12. Saved Predictions and Trained Model

**File:** `reports/oof_predictions.npy`

This file contains previously generated out-of-fold prediction probabilities stored in NumPy format.

It does not contain trained model parameters.

The original trained model and related artifacts were stored privately in AWS S3 because they were derived from competition data subject to redistribution restrictions.

The current local repository contains:

- Machine learning source code.
- Previously generated predictions.
- Evaluation results.
- Model explanation graphs.

It does not contain:

- Raw training dataset.
- Exported trained LightGBM model.
- Original Kaggle submission file.
- Cloud deployment infrastructure.
- Docker configuration.

The existing files are sufficient for studying the methodology and understanding the reported results without retraining.

However, generating new predictions requires access to a trained model or retraining the model.

---

## 13. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language. |
| Pandas | Data manipulation and preprocessing. |
| NumPy | Numerical operations and prediction storage. |
| Scikit-learn | Cross validation and evaluation metrics. |
| LightGBM | Machine learning model. |
| PyArrow | Parquet file processing. |
| SHAP | Model explainability. |
| Matplotlib | Data visualization. |
| Kaggle | Dataset source and external evaluation. |
| Git | Version control. |

---

## 14. Environment Setup

Create a Python virtual environment:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required libraries:

```powershell
python -m pip install pandas numpy pyarrow scikit-learn lightgbm shap matplotlib kaggle
```

The exact original dependency versions may be required to reproduce identical results.

---

## 15. Checking the Code Without Training

Check the Python version:

```powershell
python --version
```

Check the project structure:

```powershell
tree /F /A
```

Check Python syntax:

```powershell
python -m compileall src
```

Check library imports:

```powershell
Select-String -Path src\*.py -Pattern "^import ","^from "
```

Search for saved model files:

```powershell
Get-ChildItem -Recurse -File -Include *.pkl,*.joblib,*.txt,*.model,*.bin,*.lgb
```

These commands do not start model training.

Passing the syntax check does not guarantee that all runtime dependencies are available.

---

## 16. Complete Execution Order

The following commands are only required when reproducing the training pipeline.

First, download the Kaggle dataset and extract it into `data/raw/`.

Then execute:

```powershell
python src/profile_data.py
python src/baseline.py
python src/features.py
python src/train.py
python src/tune.py
python src/finalize.py
```

Optional model exporting and verification:

```powershell
python src/export_model.py
python src/verify_export.py
```

**Important:** These commands may initiate model training and overwrite existing reports. Back up the original reports before executing them.

Model exporting also requires the original reference submission and compatible dependency versions. Successful execution has not yet been verified after removing the deployment-related files.

---

## 17. Complete Project Summary

```text
Understand the problem
        |
Understand the dataset
        |
Train an initial baseline model
        |
Create meaningful financial features
        |
Train an improved LightGBM model
        |
Evaluate using 5-fold cross validation
        |
Tune model hyperparameters
        |
Finalize model and predictions
        |
Explain predictions using SHAP
        |
Analyse customer risk groups
        |
Evaluate final performance
        |
Export and verify the model
```

The main learning from this project is that model performance depends not only on the machine learning algorithm but also on the quality and usefulness of the input features.

By converting historical financial records into meaningful customer-level features, the LightGBM model achieves better credit-risk discrimination.

