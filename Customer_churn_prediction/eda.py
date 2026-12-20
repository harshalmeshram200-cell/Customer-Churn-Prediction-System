# # We use the Telco Customer Churn Dataset 
# # Checking the datset 
# import pandas as pd 
# # Load the dataset
# df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
# # Display basic information 
# print("Dataset loaded successfully ! ")
# print("\n First 5 rows")
# print(df.head)

# print("\n Dataset shape :")
# print(df.shape)

# Data analysis (Exploratory data analysis)

import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
 # LOad the dadaset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Clean column names and data
df.columns = df.columns.str.strip()
df["TotalCharges : "] = pd.to_numeric(
    df["TotalCharges"],
errors="coerce"
)
print("Dataset Shape : ",df.shape)

print("\n Dataset Information : ")
df.info()
print("\n Missing values : ")
print(df.isnull().sum())
print("\n Duplicate Rows : ",df.duplicated().sum())
# Remove rows with missing TotalCharges
df.dropna(subset=["TotalCharges"],inplace = True)

# Churn Distribution
print("\n Churn Count : ")
print(df["Churn"].value_counts())

print("\n Column percentage : ")
print((df["Churn"].value_counts(normalize = True)*100).round(2))
sns.set_theme(style = "whitegrid")

# Graph 1 : Churn distribution
plt.figure(figsize = (6,4))
sns.countplot(data=df,x="Churn")
plt.title("Customer Churn distribution")
plt.tight_layout()
plt.show()

# Graph 2 : Churn by contract
plt.figure(figsize=(8,5))
sns.countplot(data=df,x="Contract",
hue = "Churn")
plt.title("Churn by Contract Type")
plt.xticks(rotation =15)
plt.tight_layout()
plt.show()

# Graph 3: Monthly charges vs Churn
plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="Churn",y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.tight_layout()
plt.show()

# Graph 4: Tenure vs Churn
plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="Churn",y="tenure")
plt.title("Customer Tenure vs Churn")
plt.tight_layout()
plt.show()
