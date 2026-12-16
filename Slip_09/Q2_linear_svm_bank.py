import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("UniversalBank.csv").dropna()
df = df.drop(columns=[c for c in ["ID", "ZIP Code"] if c in df.columns])

X = df.drop(columns=["Personal Loan"])
y = df["Personal Loan"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

svm = SVC(kernel="linear").fit(X_train, y_train)
print("Linear SVM Accuracy:", svm.score(X_test, y_test))
