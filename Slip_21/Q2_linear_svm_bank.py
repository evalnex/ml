# Q2_linear_svm_bank.py - Machine Learning Practical Solution
import pandas as pd
# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
# Standardize features (mean=0, variance=1)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Load the dataset from CSV file
df = pd.read_csv("UniversalBank.csv").dropna()
df = df.drop(columns=[c for c in ["ID", "ZIP Code"] if c in df.columns])

X = df.drop(columns=["Personal Loan"])
y = df["Personal Loan"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Standardize features (mean=0, variance=1)
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Initialize Support Vector Machine (SVM) classifier
svm = SVC(kernel="linear").fit(X_train, y_train)
print("Linear SVM Accuracy:", svm.score(X_test, y_test))
