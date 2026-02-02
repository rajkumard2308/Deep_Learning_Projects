📉 Customer Churn Prediction (ANN)
📌 Project Overview

Customer churn refers to the situation where customers discontinue their relationship or subscription with a company. Churn is a critical business metric because it directly affects revenue, growth, and customer retention.

This project focuses on building a Customer Churn Prediction system using Machine Learning and Deep Learning (Artificial Neural Network) to identify customers who are likely to churn. By predicting churn in advance, businesses can take proactive retention actions to reduce customer loss.

The project covers the complete end-to-end pipeline, from data preprocessing and model training to deployment using a Streamlit web application.

📊 Dataset Description

The dataset contains customer demographic, behavioral, and transactional information.

The target variable (Churn) indicates:

1 (Churned) → Customer has discontinued the service

0 (Not Churned) → Customer continues using the service

Understanding churn behavior helps businesses:

Identify patterns leading to customer attrition

Improve customer satisfaction

Design better retention strategies

Reduce customer turnover

🧾 Features Used
Feature Name	Description
Age	Age of the customer
Gender	Customer gender
Tenure	Number of months the customer has stayed
Usage Frequency	How frequently the service is used
Support Calls	Number of customer support interactions
Payment Delay	Number of delayed payments
Subscription Type	Basic / Standard / Premium
Contract Length	Monthly / Quarterly / Annual
Total Spend	Total amount spent by the customer
Last Interaction	Days since last interaction
Churn	Target variable (0 = No, 1 = Yes)
🧠 Model Used

Artificial Neural Network (ANN)

Framework: TensorFlow / Keras

Loss Function: Binary Crossentropy

Optimizer: Adam

Evaluation Focus: High Recall (to catch churners early)

A custom decision threshold is used instead of the default 0.5 to better align with real-world business needs.

🔄 Deep Learning Workflow

Data Cleaning & Preprocessing

Encoding Categorical Features

Feature Scaling (StandardScaler)

Train-Test Split

ANN Model Training

Model Evaluation

Saving Model & Encoders

Streamlit App Deployment

🌐 Streamlit Web Application

The Streamlit app allows users to:

Enter customer details via a sidebar form

Predict churn probability

View a business-friendly churn risk message

Prediction Output

Low Risk → Customer likely to stay

High Risk → Retention action recommended

📂 Project Structure
```
Customer-Churn-Prediction/
│
├── churn_prediction.ipynb        # Model training notebook
├── app.py                        # Streamlit application
├── churn_ann_model.h5            # Trained ANN model
├── scaler.pkl                    # Feature scaler
├── label_encoder.pkl             # Gender encoder
├── subscription_encoder.pkl      # Subscription type encoder
├── contract_encoder.pkl          # Contract length encoder
├── requirements.txt              # Dependencies
└── README.md                     # Project documentation
```
