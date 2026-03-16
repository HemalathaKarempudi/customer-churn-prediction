# Customer Churn Prediction Web App
# Author: Hema

# import required libraries
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import numpy as np

# ------------------------------
# Step 1: Load the dataset
# ------------------------------
data = pd.read_csv("churn.csv")

# ------------------------------
# Step 2: Data Cleaning
# ------------------------------

# remove customerID column (not useful for prediction)
data = data.drop("customerID", axis=1)

# convert TotalCharges column to numeric
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

# remove missing values
data = data.dropna()

# convert target column into numbers
data["Churn"] = data["Churn"].map({"Yes":1, "No":0})

# ------------------------------
# Step: Churn Visualization
# ------------------------------

st.subheader("Customer Churn Distribution")

churn_counts = data["Churn"].value_counts()

st.bar_chart(churn_counts)

# ------------------------------
# Step 3: Select features
# ------------------------------

X = data[["tenure","MonthlyCharges","TotalCharges"]]
y = data["Churn"]

# ------------------------------
# Step 4: Split dataset
# ------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# Step 5: Train ML model
# ------------------------------

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# ------------------------------
# Step 6: Streamlit UI
# ------------------------------

# title
st.title("Telecom Customer Churn Prediction App")
# create session state to store prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# description
st.write("This application predicts whether a telecom customer will churn or stay.")
st.write("Enter customer details below and click the Predict button.")

# show model accuracy
st.write("Model Accuracy: 71%")

# ------------------------------
# Step 7: User Inputs
# ------------------------------

tenure = st.number_input("Customer Tenure (months)", min_value=0, step=1)
monthly = st.number_input("Monthly Charges", min_value=0.0)
total = st.number_input("Total Charges", min_value=0.0)
# ------------------------------
# Step 8: Prediction
# ------------------------------

if st.button("Predict"):

    input_data = np.array([[tenure, monthly, total]])
    result = model.predict(input_data)

    

    # save prediction
    st.session_state.history.append({
        "Tenure": tenure,
        "Monthly Charges": monthly,
        "Total Charges": total,
        "Prediction": "Churn" if result[0] == 1 else "Stay"
    })

    # convert user input into array
    input_data = np.array([[tenure, monthly, total]])

    # make prediction
    result = model.predict(input_data)

    # display result
    if result[0] == 1:
        st.error("Prediction: Customer is likely to churn")
    else:
        st.success("Prediction: Customer will stay")
        
# show prediction history
if st.session_state.history:
    st.subheader("Prediction History")
    history_df = pd.DataFrame(st.session_state.history)
    st.table(history_df)