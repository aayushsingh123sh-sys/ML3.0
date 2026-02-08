import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --- Page Setup ---
st.set_page_config(page_title="Naive Bayes Sentiment Analysis")
st.title("🎬 IMDB Movie Sentiment Classifier")
st.write("Upload your dataset and predict if a movie review is Positive or Negative.")

# --- Step 1: Data Loading ---
uploaded_file = st.file_uploader("Upload your IMDB CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Dataset Preview:", df.head())

    # Map sentiment to numbers
    df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
    X = df['review']
    y = df['sentiment']

    # --- Step 2: Model Training ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)

    # --- Step 3: Metrics ---
    y_pred = nb_model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)

    st.metric("Model Accuracy", f"{accuracy:.2%}")

    # --- Step 4: Confusion Matrix Plot ---
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"], ax=ax)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    st.pyplot(fig) # Use st.pyplot instead of plt.show()

    # --- Step 5: Interactive Prediction ---
    st.divider()
    st.subheader("Test with your own review!")
    user_review = st.text_area("Enter a movie review here:")

    if st.button("Predict Sentiment"):
        if user_review:
            review_tfidf = tfidf.transform([user_review])
            prediction = nb_model.predict(review_tfidf)
            result = "Positive" if prediction[0] == 1 else "Negative"
            
            if result == "Positive":
                st.success(f"The sentiment is **{result}**! 😃")
            else:
                st.error(f"The sentiment is **{result}**. 😞")
        else:
            st.warning("Please enter a review first.")

else:
    st.info("Awaiting CSV file upload. Please upload the IMDB dataset to begin.")