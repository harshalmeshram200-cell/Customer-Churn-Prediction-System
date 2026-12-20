Customer Churn Prediction System


An end-to-end Machine Learning project that predicts whether a telecom customer is likely to leave a service. The application provides individual and batch customer predictions through an interactive Streamlit dashboard.

Project Overview
Customer churn is an important business problem in the telecommunications industry. Retaining existing customers is often more cost-effective than acquiring new ones.

This project uses machine learning to identify customers who are at a higher risk of leaving a telecom service.

Key Features
Data cleaning and preprocessing
Exploratory Data Analysis (EDA)
Logistic Regression and Random Forest model comparison
Feature importance analysis
Class imbalance handling using class weights
Decision threshold optimization
Individual customer churn prediction
Batch prediction for multiple customers using CSV upload
Churn probability and risk classification
Downloadable prediction results in CSV format
Technologies Used
Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
Imbalanced-learn (if used in the project environment)
Joblib
Streamlit
Dataset
Dataset: IBM Telco Customer Churn Dataset

Original records: 7,043
Original columns: 21
Records after removing rows with missing TotalCharges: 7,032
Target variable: Churn
The target variable indicates whether a customer has left the service.

Machine Learning Approach
Data cleaning and preprocessing
Exploratory Data Analysis
Feature preparation
Training and comparing Logistic Regression and Random Forest
Selecting Logistic Regression based on churn F1-score
Handling class imbalance using class_weight="balanced"
Selecting a decision threshold using validation data
Evaluating the final model on the test dataset
Final Model Performance
The tuned Logistic Regression model achieved the following test results at a decision threshold of 0.54:

Metric	Score
Accuracy	75.55%
Precision	52.62%
Recall	80.48%
F1-score	63.64%
ROC-AUC	84.89%
Confusion Matrix:

[[762, 271],
 [ 73, 301]]
The model achieves approximately 80.48% recall for churn customers, helping identify a substantial proportion of customers who may leave.

Streamlit Application
The application provides two prediction modes:

1. Single Customer Prediction
Enter customer details manually to receive:

Churn probability
Predicted churn status
Customer risk level
2. Multiple Customer Prediction
Upload a CSV file containing customer information to:

Predict churn for multiple customers
View prediction summaries
Identify higher-risk and lower-risk customers
Download prediction results as a CSV file
Installation and Setup
1. Clone the repository
git clone YOUR_GITHUB_REPOSITORY_URL
2. Open the project folder
cd Customer_churn_prediction
3. Install dependencies
pip install -r requirements.txt
4. Run the Streamlit application
python -m streamlit run app.py
The application will open in your browser.

Project Structure
Customer_churn_prediction/
│
├── dataset/
│
├── app.py
├── data_cleaning.py
├── eda.py
├── train_model.py
├── model_improvement.py
├── feature_analysis.py
├── visualization.py
│
├── churn_model.joblib
├── churn_model_tuned.joblib
│
├── feature_importance.csv
├── feature_importance.png
├── threshold_comparison.csv
│
├── requirements.txt
├── .gitignore
└── README.md
Future Improvements
Deploy the application on Streamlit Community Cloud
Experiment with additional machine learning algorithms
Improve precision while maintaining good churn recall
Add model monitoring and prediction tracking
Develop customer retention recommendations
Disclaimer
This model provides machine learning estimates and should be used as a decision-support tool. Predictions are not guarantees of actual customer behavior.

Author
Harshal P. Meshram

B.Tech – Artificial Intelligence and Data Science | PCE Nagpur


An end-to-end Machine Learning project that predicts whether a telecom customer is likely to leave a service. The application provides individual and batch customer predictions through an interactive Streamlit dashboard.

Project Overview
Customer churn is an important business problem in the telecommunications industry. Retaining existing customers is often more cost-effective than acquiring new ones.

This project uses machine learning to identify customers who are at a higher risk of leaving a telecom service.

Key Features
Data cleaning and preprocessing
Exploratory Data Analysis (EDA)
Logistic Regression and Random Forest model comparison
Feature importance analysis
Class imbalance handling using class weights
Decision threshold optimization
Individual customer churn prediction
Batch prediction for multiple customers using CSV upload
Churn probability and risk classification
Downloadable prediction results in CSV format
Technologies Used
Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
Imbalanced-learn (if used in the project environment)
Joblib
Streamlit
Dataset
Dataset: IBM Telco Customer Churn Dataset

Original records: 7,043
Original columns: 21
Records after removing rows with missing TotalCharges: 7,032
Target variable: Churn
The target variable indicates whether a customer has left the service.

Machine Learning Approach
Data cleaning and preprocessing
Exploratory Data Analysis
Feature preparation
Training and comparing Logistic Regression and Random Forest
Selecting Logistic Regression based on churn F1-score
Handling class imbalance using class_weight="balanced"
Selecting a decision threshold using validation data
Evaluating the final model on the test dataset
Final Model Performance
The tuned Logistic Regression model achieved the following test results at a decision threshold of 0.54:

Metric	Score
Accuracy	75.55%
Precision	52.62%
Recall	80.48%
F1-score	63.64%
ROC-AUC	84.89%
Confusion Matrix:

[[762, 271],
 [ 73, 301]]
The model achieves approximately 80.48% recall for churn customers, helping identify a substantial proportion of customers who may leave.

Streamlit Application
The application provides two prediction modes:

1. Single Customer Prediction
Enter customer details manually to receive:

Churn probability
Predicted churn status
Customer risk level
2. Multiple Customer Prediction
Upload a CSV file containing customer information to:

Predict churn for multiple customers
View prediction summaries
Identify higher-risk and lower-risk customers
Download prediction results as a CSV file
Installation and Setup
1. Clone the repository
git clone YOUR_GITHUB_REPOSITORY_URL
2. Open the project folder
cd Customer_churn_prediction
3. Install dependencies
pip install -r requirements.txt
4. Run the Streamlit application
python -m streamlit run app.py
The application will open in your browser.

Project Structure
Customer_churn_prediction/
│
├── dataset/
│
├── app.py
├── data_cleaning.py
├── eda.py
├── train_model.py
├── model_improvement.py
├── feature_analysis.py
├── visualization.py
│
├── churn_model.joblib
├── churn_model_tuned.joblib
│
├── feature_importance.csv
├── feature_importance.png
├── threshold_comparison.csv
│
├── requirements.txt
├── .gitignore
└── README.md
Future Improvements
Deploy the application on Streamlit Community Cloud
Experiment with additional machine learning algorithms
Improve precision while maintaining good churn recall
Add model monitoring and prediction tracking
Develop customer retention recommendations
Disclaimer
This model provides machine learning estimates and should be used as a decision-support tool. Predictions are not guarantees of actual customer behavior.

Author
Harshal P. Meshram

B.Tech – Artificial Intelligence and Data Science | PCE Nagpur

