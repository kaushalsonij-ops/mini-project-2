import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.set_page_config(page_title="Salary Prediction System", layout="centered")

st.title("Salary Prediction System")
st.write("This app predicts employee salary based on years of experience using Linear Regression.")


df = pd.read_csv("salary.csv")

st.subheader("Dataset")
st.dataframe(df, use_container_width=True)

X = df[["Experience"]]
y = df[["Salary"]]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
score = r2_score(y_test, pred)

with st.container(border=True):
    st.subheader("Predict Salary")
    
    
    experience = st.number_input("Enter years of experience:", min_value=0.0, max_value=50.0, step=0.1, value=5.0)
    
    if st.button("Predict Salary"):
        
        prediction = model.predict([[experience]])
        
        st.success(f"Predicted Salary: ₹{prediction[0][0]:,.2f}")

        st.info(f"Model Accuracy (R² Score): {score:.4f}")

    
        st.subheader("Regression Plot")
        fig, ax = plt.subplots(figsize=(8,5))
    

        ax.scatter(X, y, color='blue', label='Employee Data', s=100)
    
        ax.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Line')
        ax.scatter(experience, prediction, color='green', s=200, label='Predicted Salary', marker='*')
        ax.set_title("Salary vs Experience")
    
        ax.set_xlabel("Years of Experience")
    
        ax.set_ylabel("Salary")
    
        ax.grid(True, linestyle='--', alpha=0.9)

        ax.legend()
    
        st.pyplot(fig)
