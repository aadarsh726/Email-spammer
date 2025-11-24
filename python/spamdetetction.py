import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix


# Page configuration
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .main-header {
        color: #2c3e50;
        text-align: center;
        margin-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Main header
st.markdown("<h1 class='main-header'>📧 Email Spam Detection System</h1>", unsafe_allow_html=True)


# Function to load and preprocess data
@st.cache_data
def load_data():
    try:
        data = pd.read_csv('spam1', encoding='latin-1')
        data = data[['v1', 'v2']].dropna()
        data.columns = ['label', 'text']
        return data
    except Exception as e:
        
        try:
            data = pd.read_csv('spam.csv', encoding='latin-1')
            data = data[['v1', 'v2']]  # Keep only relevant columns
            data.columns = ['label', 'text']
            return data
        except Exception as e:
            st.error("Failed to load dataset. Please check your internet connection or provide a local dataset.")
            raise e


# Function to train model
@st.cache_resource
def train_model(data):
    # Convert labels to binary
    data['label'] = data['label'].map({'ham': 0, 'spam': 1})
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        data['text'], 
        data['label'], 
        test_size=0.2, 
        random_state=42
    )
    
    # Create vectorizer
    vectorizer = CountVectorizer()
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    
    # Train model
    model = MultinomialNB()
    model.fit(X_train_vectorized, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_vectorized)
    
    return model, vectorizer, accuracy_score(y_test, y_pred), confusion_matrix(y_test, y_pred)


# Load data and train model
try:
    data = load_data()
    model, vectorizer, accuracy, conf_matrix = train_model(data)

    # Main content
    st.subheader("✉️ Spam Detection")
    user_input = st.text_area("Enter the email text to check:", height=150)
    
    if st.button("Check Spam", type="primary"):
        if user_input:
            # Vectorize input
            input_vectorized = vectorizer.transform([user_input])
            prediction = model.predict(input_vectorized)[0]
            probability = model.predict_proba(input_vectorized)[0]
            
            # Display result with proper formatting
            if prediction == 1:
                st.error("🚨 This email is likely SPAM!")
                st.progress(probability[1])
                st.write(f"Spam Probability: {probability[1]:.2%}")
            else:
                st.success("✅ This email appears to be HAM (legitimate)!")
                st.progress(probability[0])
                st.write(f"Ham Probability: {probability[0]:.2%}")
        else:
            st.warning("Please enter some text to check!")

except Exception as e:
    st.error(f"An error occurred: {str(e)}")
    st.info("Please make sure you have all required libraries installed and proper internet connection.")