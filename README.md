# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using imbalanced classification techniques and evaluates multiple classification models.

## Project Overview

Credit card fraud detection is a binary classification problem where the goal is to identify fraudulent transactions from legitimate ones.

The dataset contains 284,807 transactions, with only 492 fraudulent transactions, making it highly imbalanced.

## Dataset

- Source: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Total transactions: 284,807
- Fraudulent transactions: 492
- Legitimate transactions: 284,315

**Note:** The dataset is not included in this repository. Download it from Kaggle and place `creditcard.csv` inside the `data/` directory.

## Techniques Used

- Exploratory Data Analysis (EDA)
- Data preprocessing and feature scaling
- Train-test splitting with stratification
- SMOTE for handling class imbalance
- Logistic Regression
- Random Forest
- XGBoost

## Model Evaluation

Models were evaluated using:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

Random Forest achieved the strongest F1-score among the three evaluated models in the current experiment.

## Project Structure

```text
credit-card-fraud-detection/
├── data/
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
├── models/
├── reports/
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Uzwal-Devarakonda/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

After placing the dataset in the `data/` directory:

```bash
python main.py data/creditcard.csv
```

## Technologies

Python, Pandas, NumPy, Scikit-learn, Imbalanced-learn, XGBoost, Matplotlib, Seaborn, Jupyter Notebook.

## Author

Uzwal Devarakonda
