import streamlit as st
import joblib
import pdfplumber
import docx2txt
import pandas as pd


def select_processed_text(X):
    return X["Processed_Text"]

# Load model and label encoder
pipeline = joblib.load("xgb_resume_pipeline.pkl")
label_encoder = joblib.load("label_encoder.pkl")

st.title("🤖 Resume Screener & Job Role Predictor")

# Upload resume
uploaded_file = st.file_uploader("📄 Upload your resume", type=["pdf", "docx"])

def extract_text(file):
    if file.name.endswith('.pdf'):
        with pdfplumber.open(file) as pdf:
            return "\n".join([page.extract_text() for page in pdf.pages if page.extract_text()])
    elif file.name.endswith('.docx'):
        return docx2txt.process(file)
    else:
        return ""

resume_text = ""
if uploaded_file:
    resume_text = extract_text(uploaded_file)
    st.subheader("📝 Extracted Resume Text")
    st.write(resume_text[:1000])  # preview

# Optional: Enter skills manually
skills_input = st.text_area("✍️ Enter skills (optional, overrides resume text):", placeholder="e.g. Python, SQL, ML")

# Experience
experience = st.number_input("💼 Years of Experience:", min_value=0.0, max_value=40.0, step=0.5)

# Prediction
if st.button("🔍 Predict Job Role"):
    final_text = skills_input if skills_input.strip() else resume_text

    if final_text.strip() == "":
        st.error("Please upload a resume or enter skills.")
    else:
        input_df = pd.DataFrame({
            "Experience (Years)": [experience],
            "Processed_Text": [final_text]
        })

        prediction = pipeline.predict(input_df)[0]
        predicted_role = label_encoder.inverse_transform([prediction])[0]

        st.success(f"🎯 Predicted Job Role: **{predicted_role}**")
