import streamlit as st
import pandas as pd
import joblib

# Load the trained Decision Tree model
model = joblib.load("diabetes_model_dt_tuned.joblib")

# Define the expected 15 feature names
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Pregnancies_squared",
    "BMI_Age_interaction",
    "Glucose_BMI_interaction",
    "Insulin_BMI_interaction",
    "BloodPressure_Age_interaction",
    "Glucose_Insulin_interaction"
]

# Streamlit app
st.title("📊 Diabetes Prediction Web App")
st.write("Upload a CSV file with the required 15 features, and the app will predict diabetes.")

# File uploader
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    # Read the uploaded CSV
    data = pd.read_csv(uploaded_file)

    # Validate features
    missing_features = [f for f in FEATURES if f not in data.columns]
    if missing_features:
        st.error(f"❌ Missing required columns in CSV: {missing_features}")
    else:
        st.success("✅ CSV validated successfully!")
        
        # Show uploaded data
        st.subheader("Uploaded Data")
        st.dataframe(data.head())

        # Make predictions
        predictions = model.predict(data[FEATURES])

        # Show results
        st.subheader("Prediction Results")
        results = pd.DataFrame({
            "Patient_ID": data.index + 1,
            "Prediction": ["Diabetic" if p == 1 else "Not Diabetic" for p in predictions]
        })

        st.dataframe(results)

        # Allow download of results
        csv = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Predictions",
            csv,
            "diabetes_predictions.csv",
            "text/csv",
            key="download-csv"
        )
else:
    st.info("⬆️ Please upload a CSV file to proceed.")

