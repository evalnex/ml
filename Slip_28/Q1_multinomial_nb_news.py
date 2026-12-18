# Q1_multinomial_nb_news.py - Machine Learning Practical Solution
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

data = fetch_20newsgroups(subset="train", categories=["sci.space", "comp.graphics", "rec.sport.hockey"])
cv = CountVectorizer()
X = cv.fit_transform(data.data)

# Initialize Multinomial Naive Bayes classifier
model = MultinomialNB().fit(X, data.target)
sample = ["NASA launched a new satellite into orbit"]
# Make predictions using the trained model
pred = model.predict(cv.transform(sample))[0]
print("Predicted Category:", data.target_names[pred])
