# -Task-11-SVM-Breast-Cancer-Classification
SVM-based breast cancer classification using sklearn. Includes feature scaling, linear &amp; RBF kernels, hyperparameter tuning via GridSearchCV, ROC-AUC evaluation, confusion matrix, and saved trained model pipeline.

🧠 SVM – Breast Cancer Classification

📌 Overview

This project implements a Support Vector Machine (SVM) classifier to predict whether a breast tumor is malignant or benign using the Sklearn Breast Cancer dataset.
The task focuses on understanding kernel-based classification, feature scaling, hyperparameter tuning, and model evaluation using ROC–AUC.

This project is part of AI & ML Internship – Task 11.

🎯 Objective

Build an SVM-based classification model

Compare Linear and RBF kernels

Optimize model performance using GridSearchCV

Evaluate results using accuracy, confusion matrix, ROC curve, and AUC

Save the trained model for future inference

📊 Dataset

Source: sklearn.datasets.load_breast_cancer()

Samples: 569

Features: 30 numerical features

Target Classes:

0 → Malignant

1 → Benign

This dataset is used as the primary dataset as specified in the task guidelines.

🛠️ Tools & Technologies

Python

Scikit-learn

Pandas

NumPy

Matplotlib

Joblib

🧪 Methodology

Loaded and inspected the dataset

Checked target class distribution

Applied StandardScaler to normalize feature values

Split dataset into training and testing sets

Trained a baseline Linear SVM

Trained RBF Kernel SVM and compared performance

Performed hyperparameter tuning using GridSearchCV

Evaluated the best model using:

Accuracy

Confusion Matrix

Classification Report

Plotted ROC Curve and calculated AUC score

Saved the trained pipeline (Scaler + SVM)

📈 Results

RBF kernel outperformed linear kernel

Optimized SVM achieved high classification accuracy

ROC-AUC score indicated excellent separability between classes

Model generalized well on unseen test data

📉 Evaluation Metrics

Accuracy Score

Confusion Matrix

Precision, Recall, F1-Score

ROC Curve

AUC Score

💾 Model Saving

The best performing SVM model (with scaler) is saved as:

svm_breast_cancer_model.pkl


This allows easy reuse without retraining.


🎓 Key Learnings

Importance of feature scaling in SVM

Difference between linear and non-linear kernels

Role of hyperparameters C and gamma

Model evaluation using ROC-AUC

Saving and reusing trained ML models

🧠 Interview Questions Covered

What is margin in SVM?

Difference between Linear and RBF kernel?

What is C parameter?

What is gamma?

Why is scaling required for SVM?

✅ Final Outcome

Successfully built and evaluated an optimized SVM classifier for breast cancer detection, gaining hands-on experience in kernel methods and model tuning.
