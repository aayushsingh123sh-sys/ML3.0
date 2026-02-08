# 🎬 IMDB Movie Sentiment Analysis (Naive Bayes)

This project is a **Sentiment Classifier** that predicts whether a movie review is **Positive** or **Negative**. It uses a Multinomial Naive Bayes model trained on the IMDB dataset.

## 🚀 Live Demo
[Insert your Streamlit URL here]

## 🧠 How it Works
1. **Data Preprocessing**: Maps labels (positive/negative) to binary values (1/0).
2. **Feature Extraction**: Uses `TfidfVectorizer` to convert text into numerical features, filtering out English stop words and keeping the top 5,000 features.
3. **Model**: Implements a `MultinomialNB` classifier for fast and effective text categorization.
4. **Evaluation**: Displays model accuracy and a heatmap-based Confusion Matrix for performance visualization.

## 🛠️ Tech Stack
- **Python**: Core logic and modeling.
- **Streamlit**: Web interface for interactive predictions.
- **Scikit-Learn**: Machine Learning pipeline (TF-IDF, Naive Bayes, Metrics).
- **Seaborn & Matplotlib**: Data visualization and heatmaps.

## 📂 Project Structure
- `app.py`: The main Streamlit application script.
- `ML3.0.ipynb`: Original research and development notebook.
- `requirements.txt`: List of necessary Python libraries.