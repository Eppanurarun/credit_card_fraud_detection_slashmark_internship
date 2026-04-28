# credit_card_fraud_detection_slashmark_internship
This project uses a Kaggle dataset of 284,807 transactions to detect fraud. It handles extreme class imbalance (only 492 frauds) using RandomOverSampler and evaluates performance through classification reports and correlation heatmaps to optimize detection accuracy.
# Credit Card Fraud Detection

This repository contains a machine learning solution for identifying fraudulent credit card transactions using the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud).

## Project Overview
The dataset contains transactions made by European cardholders in September 2013. Out of 284,807 transactions, only 492 are frauds, making the data extremely imbalanced. This project focuses on handling this imbalance to build a reliable detection model.

### Key Steps:
* **Data Exploration:** Analyzing the distribution of "Genuine" vs. "Fraud" transactions.
* **Correlation Analysis:** Using Seaborn heatmaps to identify relationships between the 28 PCA-transformed features (V1-V28).
* **Handling Imbalance:** Utilizing `imbalanced-learn` and `RandomOverSampler` to balance the training data.
* **Evaluation:** Using Classification Reports to measure Success through Precision, Recall, and F1-Score rather than just simple accuracy.

## Dependencies
To run this project, you will need:
- Python 3.x
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
