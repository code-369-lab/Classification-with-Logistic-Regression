# Logistic Regression on Breast Cancer Wisconsin Dataset

## Overview
This project demonstrates how to use **Logistic Regression** for binary classification on the **Breast Cancer Wisconsin dataset**.  
The dataset contains features computed from digitized images of fine needle aspirates of breast tumors, labeled as:
- `0`: Malignant
- `1`: Benign

Logistic Regression is a simple but powerful algorithm that models probabilities via the **sigmoid function**.

---

## Steps Performed
1. **Dataset loading** – Used scikit-learn's built-in breast cancer dataset.
2. **Train/Test Split** – 80% training and 20% test set.
3. **Feature Scaling** – Standardized features with `StandardScaler`.
4. **Model Training** – Fitted a Logistic Regression model.
5. **Evaluation** – Assessed with:
   - Confusion Matrix
   - Precision & Recall
   - ROC Curve and AUC
6. **Threshold Tuning** – Demonstrated how adjusting classification threshold changes precision/recall trade-offs.
7. **Sigmoid Function** – Visualized the sigmoid curve to illustrate how logistic regression maps inputs to probability values.