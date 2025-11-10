# seed_quality_classification.py
# A simple Machine Learning project to classify seed quality

# Importing libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Step 1: Create sample dataset
# (In a real project, you can replace this with actual seed data)
data = {
    'Weight': [10, 12, 9, 20, 22, 19, 25, 30, 16, 18],
    'Size': [3.2, 3.4, 3.0, 4.5, 4.8, 4.3, 5.0, 5.5, 4.0, 4.2],
    'Moisture': [12, 10, 14, 8, 9, 11, 7, 6, 10, 9],
    'Quality': ['Low', 'Low', 'Low', 'High', 'High', 'High', 'High', 'High', 'Low', 'High']
}

df = pd.DataFrame(data)

# Step 2: Prepare data for training
X = df[['Weight', 'Size', 'Moisture']]
y = df['Quality']

# Step 3: Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 4: Train the model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Step 5: Predict
y_pred = model.predict(X_test)

# Step 6: Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("🌾 Seed Quality Classification using Machine Learning 🌾")
print("---------------------------------------------------")
print(f"Accuracy of the model: {accuracy * 100:.2f}%")

# Step 7: Test with your own values
print("\nTry predicting your own sample:")
w = float(input("Enter Weight of seed: "))
s = float(input("Enter Size of seed: "))
m = float(input("Enter Moisture content: "))

prediction = model.predict([[w, s, m]])
print(f"\nPredicted Seed Quality: {prediction[0]}")