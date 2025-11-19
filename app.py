import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -------------------------------
# FAKE JOB POSTING DETECTOR APP
# -------------------------------
st.set_page_config(page_title="Fake Job Posting Detector", layout="centered")
st.title("🕵️‍♂️ Fake Job Posting Detector")

st.write("This app detects whether a job posting is **Fake (1)** or **Real (0)** using Machine Learning.")

# --- Load Dataset ---
try:
    df = pd.read_csv("fake_job_data.csv")  # dataset file in the same folder
    st.write("### 📊 Dataset Preview")
    st.dataframe(df.head())
except FileNotFoundError:
    st.error("⚠️ File 'fake_job_data.csv' not found! Please make sure it is in the same folder as app.py.")
    st.stop()

# --- Check for required columns ---
if 'text' not in df.columns or 'label' not in df.columns:
    st.error("❌ The dataset must contain 'text' and 'label' columns.")
    st.stop()

# --- Split Data ---
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# --- TF-IDF + Logistic Regression ---
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

st.success("✅ Model trained successfully!")

# --- Model Accuracy ---
accuracy = model.score(X_test_tfidf, y_test)
st.write(f"### 🎯 Model Accuracy: **{accuracy:.2f}**")

# --- User Input for Prediction ---
st.write("### 🔍 Test Your Own Job Description")
user_text = st.text_area("Enter a job description here:")

if st.button("Predict"):
    if user_text.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        user_tfidf = vectorizer.transform([user_text])
        pred = model.predict(user_tfidf)[0]
        if pred == 1:
            st.error("⚠ This job posting looks **FAKE!** Be careful.")
        else:
            st.success("✅ This job posting looks **REAL!**")

st.write("---")
st.caption("Developed by Anuj Rawat | B.Tech Digital Forensics & Cybersecurity")
