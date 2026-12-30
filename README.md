# Telecom Customer Churn Prediction

An end-to-end machine learning project that explores customer churn in the IBM Telco Customer Churn dataset. The project compares Logistic Regression, a NumPy implementation of Logistic Regression trained with Gradient Descent, a Multi-Layer Perceptron (MLP), and a Stacking Ensemble combining Logistic Regression and Random Forest.

The main objective is to identify customers who are likely to leave a telecommunications provider, with particular attention to **churn-class precision, recall, and F1-score**.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Definition](#problem-definition)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Preprocessing](#data-preprocessing)
- [Feature Engineering](#feature-engineering)
- [Feature Selection: Chi-Square Test](#feature-selection-chi-square-test)
- [Models](#models)
  - [Logistic Regression](#1-logistic-regression)
  - [Logistic Regression from Scratch](#2-logistic-regression-from-scratch)
  - [Neural Network (MLP)](#3-neural-network-mlp)
  - [Stacking Ensemble](#4-stacking-ensemble)
- [Model Evaluation](#model-evaluation)
- [Results](#results)
- [Visualizations](#visualizations)
- [How to Run](#how-to-run)
- [Technologies Used](#technologies-used)
- [Repository Structure](#repository-structure)
- [Limitations and Next Steps](#limitations-and-next-steps)

---

## Project Overview

Customer churn is a major concern for telecommunications providers. Acquiring new customers can be more expensive than retaining existing ones, so identifying customers who may leave can help a business decide where retention efforts should be focused.

This project approaches churn as a **binary classification problem**:

- `0` — the customer did not churn (`No`)
- `1` — the customer churned (`Yes`)

Several machine learning approaches are explored and evaluated. In addition to using scikit-learn estimators, the project implements Logistic Regression manually with NumPy to examine the underlying optimization process.

## Problem Definition

Given information about a customer's account, subscribed services, contract, and charges, predict whether that customer churns.

The dataset is imbalanced: the number of non-churners is larger than the number of churners. For that reason, accuracy alone is not sufficient to assess model quality. Precision, recall, and F1-score for the churn class are important evaluation metrics.

- **Precision** answers: among customers predicted to churn, how many actually churned?
- **Recall** answers: among all customers who churned, how many did the model identify?
- **F1-score** is the harmonic mean of precision and recall.
- **ROC-AUC** measures how well the model ranks churners above non-churners across classification thresholds.

## Dataset

This project uses the **IBM Telco Customer Churn** dataset, commonly distributed as `WA_Fn-UseC_-Telco-Customer-Churn.csv`.

- Original number of records: **7,043**
- Original number of columns: **21**
- Target: `Churn`
- Customer identifier: `customerID`

Each row represents one customer. The features describe customer demographics, subscribed services, contract and billing information, tenure, and total/monthly charges.

The notebook converts `TotalCharges` to numeric values and removes rows that become missing during that conversion. The resulting modeling dataset contains **7,032 records**.

> The dataset is a public sample dataset. It does not represent the private customer records of a specific telecom operator.

## Project Workflow

1. Load the dataset and inspect its structure.
2. Examine missing and invalid values.
3. Convert charge information to numeric format and prepare the modeling data.
4. Explore relationships between customer attributes and churn.
5. Engineer an average monthly spending feature.
6. Examine selected categorical features using the Chi-Square test of independence.
7. Encode categorical variables and scale the input features.
8. Train and compare multiple classification approaches.
9. Examine the effect of the classification threshold.
10. Evaluate the Stacking Ensemble using a confusion matrix, classification report, ROC curve, and ROC-AUC.

## Exploratory Data Analysis

The notebook includes a scatter plot of **tenure versus monthly charges**, with points distinguished by churn status. This helps visually inspect how customer tenure and monthly charges relate to churn.

The analysis also considers the relationship between selected customer and service attributes and the target variable.

## Data Preprocessing

The notebook performs the following preparation steps:

- Removes the `customerID` identifier from the model inputs.
- Converts `TotalCharges` to numeric values using `pandas.to_numeric`.
- Uses `errors="coerce"` so values that cannot be parsed become missing values.
- Removes rows containing missing values before model training.
- Encodes the target as `No = 0` and `Yes = 1`.
- Applies one-hot encoding to the selected categorical features with `drop_first=True`.
- Standardizes the model inputs using `StandardScaler`.

The scaler is fitted on the training data and then applied to the test data.

### Features used by the current notebook

**Categorical features**

- `Contract`
- `InternetService`
- `OnlineSecurity`
- `TechSupport`
- `PaymentMethod`
- `StreamingMovies`
- `StreamingTV`
- `PhoneService`

**Numerical features**

- `AverageMonthlySpending`
- `SeniorCitizen`

The current notebook uses an 80% training / 20% test split with `random_state=0`.

## Feature Engineering

The notebook creates:

### Average Monthly Spending

```python
df["AverageMonthlySpending"] = df["TotalCharges"] / df["tenure"]
```

This feature estimates the customer's average monthly spending over their recorded tenure.

**Important preprocessing note:** the current notebook increments every `tenure` value by one before calculating this feature. This is not a valid way to handle missing values and changes the original tenure data. It should be removed before treating the results as final. A safer implementation should handle zero tenure explicitly and preserve the original tenure values.

## Feature Selection: Chi-Square Test

The Chi-Square test of independence is applied to selected categorical features to examine whether each feature is statistically associated with `Churn`.

The notebook evaluates:

- `Contract`
- `InternetService`
- `PaymentMethod`
- `OnlineSecurity`
- `TechSupport`

The saved notebook outputs are:

| Feature | Chi-Square statistic | p-value |
|---|---:|---:|
| Contract | 1179.5458 | 7.3262e-257 |
| InternetService | 728.6956 | 5.8312e-159 |
| PaymentMethod | 645.4299 | 1.4263e-139 |
| OnlineSecurity | 846.6774 | 1.4007e-184 |
| TechSupport | 824.9256 | 7.4078e-180 |

These results indicate statistically significant associations between the tested categorical variables and churn in this dataset. A small p-value does **not** establish causation, nor does the Chi-Square statistic alone measure predictive usefulness.

## Models

Four approaches are explored.

### 1. Logistic Regression

A Logistic Regression classifier from scikit-learn is trained on the standardized features. The notebook obtains churn probabilities with `predict_proba` and uses a classification threshold of **0.39** for its reported predictions.

### 2. Logistic Regression from Scratch

Logistic Regression is also implemented manually using NumPy and Gradient Descent.

The implementation includes:

- The sigmoid activation function.
- Binary cross-entropy loss.
- Gradients for the coefficients and intercept.
- Iterative parameter updates.
- Probability predictions and threshold-based classification.

The saved run uses a learning rate of `0.01`, 5,000 iterations, and a classification threshold of `0.40`.

### 3. Neural Network (MLP)

A `MLPClassifier` from scikit-learn is used with:

- Hidden layer sizes: `(32, 16)`
- Activation: logistic
- Solver: Adam
- Initial learning rate: `0.01`
- Regularization parameter (`alpha`): `0.01`
- Maximum iterations: `500`

The saved run produces a convergence warning: the optimizer reaches the maximum number of iterations before convergence. Its results should therefore be treated as an experimental baseline, not a fully converged neural-network result.

### 4. Stacking Ensemble

The Stacking Classifier combines two base estimators:

1. Logistic Regression with `class_weight="balanced"`.
2. Random Forest with 500 trees, `max_features="sqrt"`, `min_samples_leaf=2`, and `class_weight="balanced"`.

A Logistic Regression model is used as the final estimator (meta-model).

The stacking configuration uses:

- `stack_method="predict_proba"`
- `cv=5`
- `n_jobs=-1`

The base-model probabilities are used by the meta-model to learn how to combine their predictions.

## Model Evaluation

The notebook evaluates the classifiers using:

- Confusion matrix
- Accuracy
- Precision
- Recall
- F1-score
- ROC curve
- ROC-AUC

### Classification threshold

A classifier's default probability threshold is commonly `0.50`. This project also examines alternative thresholds for the Stacking Classifier to study the trade-off between precision and recall.

The saved threshold sweep evaluates values from `0.20` to `0.70`. The highest F1-score printed in that sweep is **0.6468 at threshold 0.35**.

The saved classification report and confusion matrix, however, use a threshold of **0.32**. These are distinct operating points and should not be presented as the same result.

> **Evaluation caveat:** the current threshold sweep uses `y_test` to select the threshold. This means the test set has influenced model selection, so the resulting test metrics are not an unbiased final estimate of generalization. For a rigorous final evaluation, select the threshold using a validation set or out-of-fold predictions from the training data, then evaluate the chosen threshold once on an untouched test set.

## Results

The following results are transcribed from the saved outputs in the current notebook. Precision, recall, and F1 below refer to the positive class (`Churn = 1`) unless otherwise stated.

### Classification performance

| Model | Threshold | Precision | Recall | F1-score | Accuracy |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (scikit-learn) | 0.39 | 59.28% | 66.67% | 62.76% | — |
| Logistic Regression (Gradient Descent) | 0.40 | 58.10% | 68.02% | 62.67% | — |
| Neural Network (MLP) | default | 61.98% | 52.57% | 56.89% | 79.10% |
| Stacking Classifier | 0.32 | 56%* | 76%* | 64%* | 78% |

\*The Stacking Classifier values are rounded from the saved classification report. Its exact confusion matrix at threshold 0.32 is:

|  | Predicted: No Churn | Predicted: Churn |
|---|---:|---:|
| Actual: No Churn | 814 | 224 |
| Actual: Churn | 88 | 281 |

The Stacking Classifier's saved ROC-AUC is **83.55%**.

### Stacking Classifier: ROC-AUC

ROC-AUC summarizes ranking performance over all possible classification thresholds. An ROC-AUC of 0.8355 means that, for a randomly selected churner and non-churner, the model has approximately an 83.55% probability of assigning the higher churn score to the churner.

### Interpretation

At the saved threshold of 0.32, the Stacking Classifier identifies a larger share of actual churners than the other saved runs, but it also produces more false positives. This reflects the precision-recall trade-off: a model configured to catch more churners will generally flag more customers who would not have churned.

The results are experimental and should be re-evaluated after the preprocessing and threshold-selection issues described above are corrected.

## Visualizations

The notebook currently includes:

- Tenure versus monthly charges, colored by churn.
- Precision and recall versus classification threshold for Logistic Regression.
- ROC curve for the Stacking Classifier.
- Neural Network training-loss curve.

To display saved plots in this README, export the figures into an `images/` directory and add Markdown image references. For example:

```markdown
![Stacking Classifier ROC Curve](images/stacking_roc_curve.png)
![Stacking Classifier Confusion Matrix](images/stacking_confusion_matrix.png)
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/telecom-customer-churn-prediction.git
cd telecom-customer-churn-prediction
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook in the `notebooks/` directory and run the cells.

The dataset should be placed in the `data/` directory. Update the notebook's CSV path if the repository layout differs from the path used in the original notebook.

## Technologies Used

- **Python** — programming language
- **pandas** — data loading and manipulation
- **NumPy** — numerical operations and the Gradient Descent implementation
- **Matplotlib** — plots and visualizations
- **Seaborn** — exploratory data visualization
- **SciPy** — Chi-Square statistical test
- **scikit-learn** — preprocessing, classification, model evaluation, and stacking
- **Jupyter Notebook** — experimentation and documentation

## Repository Structure

A recommended repository layout is:

```text
telecom-customer-churn-prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── teleco_data.ipynb
│
├── images/
│   ├── churn_tenure_monthly_charges.png
│   ├── logistic_regression_thresholds.png
│   ├── stacking_roc_curve.png
│   ├── stacking_confusion_matrix.png
│   └── neural_network_loss.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Limitations and Next Steps

The current notebook is an experimental workflow. Before using its scores as final benchmark results or presenting them as a definitive comparison, the following improvements are recommended:

1. Remove the artificial `tenure += 1` operation. It changes valid data and does not solve missing values.
2. Convert `TotalCharges` to numeric before checking and removing missing values.
3. Don't use a stratified train/validation/test split so that churn proportions are not messed up (sounds absurd I know, but trust me)
4. Fit preprocessing transformations using training data only, preferably through a scikit-learn `Pipeline` and `ColumnTransformer`.
5. Select the classification threshold on validation data or using training-set out-of-fold predictions, not on the final test set.
6. Re-run all models on the same corrected split and preprocessing workflow before comparing their results.
7. Revisit the MLP convergence warning and assess whether its training configuration is appropriate.
8. Save the final plots and include them in the README.
9. Record package versions in `requirements.txt` to improve reproducibility.

The dataset is historical and represents one telecom customer population. Model performance may differ across companies, regions, and time periods. Predictive associations should not be interpreted as causal relationships.

---

## Acknowledgment

This project uses the publicly available IBM Telco Customer Churn sample dataset for educational and machine learning experimentation.
