# Credit Risk Modelling – Loan Default Prediction

## Project Overview

This project focuses on developing a machine learning model to predict the probability of loan default using customer demographics, financial information, loan details, and credit bureau data.

The objective is to support financial institutions in identifying high-risk customers, improving credit risk assessment, and enabling data-driven lending decisions.

## Business Objectives

- Predict the probability of loan default.
- Identify key factors influencing credit risk.
- Compare different machine learning classification models.
- Develop an interpretable model to support lending decisions.

## Dataset

The project combines three data sources:

- **Customer Data:** Customer demographics and personal information.
- **Loan Data:** Loan amount, tenure, purpose, and loan type.
- **Credit Bureau Data:** Credit utilization, repayment history, delinquency, and credit accounts.

**Target Variable: Default**
- 0 – Non-defaulter
- 1 – Defaulter

## Project Workflow

### 1. Data Cleaning and Exploratory Data Analysis (EDA)

- Merged customer, loan, and credit bureau datasets.
- Handled missing and invalid values.
- Analyzed feature distributions and relationships with loan default.
- Investigated class imbalance.

### 2. Feature Engineering and Selection

Created meaningful financial features, including:

- Loan-to-income ratio
- Credit utilization ratio
- Delinquency ratio
- Average days past due per delinquency

Performed feature selection using:

- Weight of Evidence (WoE)
- Information Value (IV)
- Variance Inflation Factor (VIF)
- Financial domain knowledge

### 3. Data Preprocessing

- Train-test split (75% training and 25% testing).
- Min-Max scaling for numerical features.
- Encoding of categorical variables.
- Handling class imbalance through resampling.

### 4. Model Training

Trained and compared three classification algorithms:

- Logistic Regression
- Random Forest
- XGBoost

### 5. Hyperparameter Optimization

Optimized model performance using:

- RandomizedSearchCV
- Optuna
- Cross-validation

### 6. Model Evaluation

Evaluated model performance using:

- Confusion Matrix
- Precision, Recall and F1-score
- ROC-AUC
- Kolmogorov-Smirnov (KS) Statistic
- Gini Coefficient
- Decile and Rank Order Analysis

## Final Model Selection

Logistic Regression was selected as the final model because of its strong predictive performance, simplicity, and interpretability.

Although tree-based models achieved comparable predictive performance, Logistic Regression provides more straightforward coefficient-based explanations, making it particularly suitable for credit risk assessment.

## Model Performance

| Evaluation Metric | Result |
|---|---:|
| ROC-AUC | 98.37% |
| Gini Coefficient | 96.74% |
| KS Statistic | Approximately 86% |
| Top 3 Decile Capture Rate | 99.53% |
| Final Model | Logistic Regression |

The model demonstrated strong discriminatory power, capturing approximately 99.53% of actual defaulters within the top 30% of customers ranked by predicted default probability.

## Feature Importance

Logistic Regression coefficients were visualized to understand the relationship between individual features and predicted default risk.

The features with the largest positive coefficients included:

- Loan-to-income ratio
- Credit utilization ratio
- Delinquency ratio

## Model Serialization

The final trained model, selected features, scaler, and preprocessing information were saved using Joblib for future inference and application integration.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Optuna
- Joblib
- Jupyter Notebook

## Conclusion

This project demonstrates an end-to-end machine learning workflow for credit risk assessment, covering data preprocessing, feature engineering, statistical feature selection, model training, hyperparameter optimization, evaluation, and model interpretability.

The resulting model provides a foundation for identifying high-risk borrowers and supporting data-driven financial decisions.
