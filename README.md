# Credit Risk Dashboard

🚀 **[Launch the Live Dashboard](https://credit-risk-dashboard-0.streamlit.app)**

An interactive credit risk analysis and machine learning dashboard built with **Python**, **Streamlit**, and **Scikit-learn**.

This project explores customer credit data, investigates statistical relationships, and develops machine learning models to predict credit scores and loan defaults.

## Features

The dashboard is organized into four sections:

### 1. Data Explorer
Explore the credit risk dataset through interactive data visualizations, filters, and statistical summaries.

### 2. Statistical Discoveries
Investigate relationships between financial indicators and credit risk. Explore correlations and patterns in the dataset.

### 3. Credit Score Prediction
Use a trained Elastic Net regression model to estimate customer credit scores based on selected financial characteristics.

### 4. Default Prediction
Explore and compare classification models designed to predict customer loan defaults.

Features include:
- Multiple classification algorithms.
- Automatic hyperparameter tuning using GridSearchCV.
- Manual model configuration.
- Historical experiment results and leaderboards.
- Performance metrics and confusion matrices.
- Classification reports.
- Customer-level default predictions and probabilities.

## Machine Learning Models

The default prediction experiments include:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- XGBoost

Experiments use stratified train/test splitting and ROC-AUC-based model selection.

## Technologies

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-learn
- XGBoost
- Joblib

## Project Structure

```text
Credit-Risk-Dashboard/
├── app.py
├── pages/
│   ├── 1_Data_Explorer.py
│   ├── 2_Statistical_Discoveries.py
│   ├── 3_Credit_Score_Prediction.py
│   └── 4_Default_Prediction.py
├── Dataset/
│   ├── credit_risk.csv
│   └── default_prediction_experiment_results.csv
├── models/
│   └── credit_score_elastic_net.joblib
├── src/
│   ├── data_loader.py
│   ├── experiment_registry.py
│   ├── credit_score_model.py
│   ├── default_model.py
│   └── default_experiment_registry.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Jediael1/credit-risk-dashboard.git
cd credit-risk-dashboard
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

Start the Streamlit application:

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Disclaimer

This project is intended for educational and portfolio purposes. Its models and predictions are experimental and should not be used to make real-world lending or financial decisions.