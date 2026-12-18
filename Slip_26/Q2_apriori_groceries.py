# Q2_apriori_groceries.py - Machine Learning Practical Solution
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Load groceries.csv provided by college (each row = items in a transaction)
transactions = []
with open("groceries.csv", "r", encoding="utf-8") as f:
    for line in f:
        items = [x.strip() for x in line.strip().split(",") if x.strip()]
        if items:
            transactions.append(items)

te = TransactionEncoder()
df = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)

freq_items = apriori(df, min_support=0.25, use_colnames=True)
print("Frequent Itemsets:\n", freq_items)

rules = association_rules(freq_items, metric="confidence", min_threshold=0.5)
print("\nAssociation Rules:\n", rules[["antecedents", "consequents", "support", "confidence"]])
