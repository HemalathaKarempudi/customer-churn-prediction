# Customer Churn Prediction Model
# Author: Hema

# import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pickle

# step 1: load dataset
data = pd.read_csv("churn.csv")

# step 2: basic data cleaning

# remove unwanted column
data = data.drop("customerID", axis=1)

# convert TotalCharges column to numeric
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

# remove missing values
data = data.dropna()

# convert categorical values to numbers
data["Churn"] = data["Churn"].map({"Yes":1, "No":0})

# step 3: select features and target
X = data[["tenure","MonthlyCharges","TotalCharges"]]
y = data["Churn"]

# step 4: split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# step 5: create model
model = DecisionTreeClassifier()

# step 6: train model
model.fit(X_train, y_train)

# step 7: test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# step 8: save model
pickle.dump(model, open("churn_model.pkl", "wb"))

print("Model saved successfully!")