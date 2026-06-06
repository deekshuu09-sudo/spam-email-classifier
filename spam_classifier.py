import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("data.csv")

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['message'])

# Labels
y = data['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("📊 Model Accuracy:", round(accuracy * 100, 2), "%")
print("-" * 30)

# User input
msg = input("Enter a message: ")
msg_vector = vectorizer.transform([msg])
prediction = model.predict(msg_vector)

if prediction[0] == "spam":
    print("🚫 Prediction: SPAM")
else:
    print("✅ Prediction: NOT SPAM")