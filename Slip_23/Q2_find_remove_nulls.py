# Q2_find_remove_nulls.py - Machine Learning Practical Solution
import numpy as np
import pandas as pd

# Create sample dataset with null values (or use pd.read_csv('your_file.csv'))
df = pd.DataFrame({
    "Name": ["Amit", "Priya", "Rohan", "Neha"],
    "Age": [22, np.nan, 24, 21],
    "Marks": [85, 90, np.nan, 88]
})

print("Original Dataset:\n", df)
print("\nNull Count:\n", df.isnull().sum())

df_clean = df.dropna()
print("\nAfter Removing Nulls:\n", df_clean)
