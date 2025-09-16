# Customer Churn Prediction  

This project focuses on predicting customer churn using machine learning models. The dataset is preprocessed, balanced with **SMOTE**, and used to train multiple models including **Decision Tree**, **Random Forest**, and **XGBoost**. The best-performing model is saved for future inference along with the encoders for categorical variables.  

---

## 📌 Project Workflow  

1. **Data Loading & Exploration**  
   - Imported the dataset (`Dataset.csv`).  
   - Explored data types, unique values, and missing/null entries.  
   - Visualized numerical features (histograms, boxplots) and categorical distributions (countplots).  

2. **Data Preprocessing**  
   - Dropped irrelevant columns (e.g., `customerID`).  
   - Converted `TotalCharges` to numeric and handled missing/blank values.  
   - Encoded categorical variables using **Label Encoding**.  
   - Target variable: **Churn** (mapped `Yes` → 1, `No` → 0).  

3. **Handling Imbalance**  
   - Used **SMOTE (Synthetic Minority Over-sampling Technique)** to balance the training set.  

4. **Model Training & Evaluation**  
   - Models trained:  
     - Decision Tree  
     - Random Forest  
     - XGBoost  
   - Used **cross-validation accuracy** for comparison.  
   - Evaluated the best model (Random Forest) on the test set using:  
     - Accuracy 
     - Classification Report  

5. **Model Saving & Inference**  
   - Saved:  
     - Encoders → `encoders.pkl`  
     - Trained model (Random Forest) → `customer_churn_model.pkl`  
   - Implemented a pipeline for predicting churn on new customer input data.

**📊 Dashboard**

An interactive dashboard is created to visualize churn insights, feature distributions, and prediction outputs.
<img width="1919" height="1079" alt="Screenshot 2025-09-16 193755" src="https://github.com/user-attachments/assets/1d67f2bc-743c-4378-9b85-a95815bb9aa6" />

**📱 App Preview**

A simple web app interface allows users to input customer details and get real-time churn predictions.
<img width="1919" height="1079" alt="Screenshot 2025-09-16 193457" src="https://github.com/user-attachments/assets/0e022fa4-7283-45bd-ab6c-e0efedf40a5d" />



