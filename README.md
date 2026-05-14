# NLP--Twitter-Sentiment-Analyzer
An NLP tool that classifies Twitter comments by sentiment to help brands monitor public perception
# Twitter Sentiment Analyzer

**Classifying public sentiment on social media to drive smarter business decisions**

---

## Problem Statement

Brands and businesses receive thousands of tweets and social media comments daily. Reading and categorizing each one manually is impossible. Without understanding public sentiment, businesses make decisions blind — missing complaints before they go viral, or failing to capitalize on positive momentum.

This tool solves that. It automatically classifies any tweet or social media comment as Positive, Negative, or Neutral — instantly and at scale.

---

## Solution

An end-to-end NLP pipeline that:
- Ingests and validates raw Twitter data
- Transforms and vectorizes text using TF-IDF
- Trains a Logistic Regression classifier
- Serves predictions through an interactive web app

---

## Project Structure NLP--Twitter-Sentiment-Analyzer/
│
├── data/                        # Dataset
├── notebook/                    # EDA and experiments
├── src/
│   ├── init.py              # Logger configuration
│   ├── data_ingestion.py        # Data loading and validation
│   ├── data_transformation.py   # Cleaning and TF-IDF vectorization
│   ├── model_trainer.py         # Model training and evaluation
│   └── prediction_pipeline.py  # Real-time prediction
├── app.py                       # Streamlit web application
├── requirements.txt             # Dependencies
└── setup.py                     # Package setup

---

## Dataset

- **Source:** Twitter Entity Sentiment Analysis (Kaggle)
- **Size:** 74,000+ tweets
- **Entities:** Microsoft, Amazon, Apple, Google, FIFA and more
- **Labels:** Positive, Negative, Neutral

---

## Key Findings from EDA

- Most public tweets about brands are Neutral — factual reporting rather than emotional reactions
- Sentiment varies significantly by entity — each brand has a unique public perception profile
- Negative tweets tend to use stronger, more specific language than positive ones

---

## Model Performance

| Metric | Score |
|--------|-------|
| Algorithm | Logistic Regression |
| Vectorization | TF-IDF (5000 features) |
| Train/Test Split | 80/20 |

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/inayanazir6-pixel/NLP--Twitter-Sentiment-Analyzer.git

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

---

## Business Impact

This tool enables:
- **Brand monitoring** — track public perception in real time
- **Crisis detection** — catch negative sentiment spikes before they escalate
- **Competitive analysis** — compare sentiment across competitor brands
- **Customer insights** — understand what customers actually feel, not just what they say

---

## Built By

**Inaya Nazir**  
Data Scientist | NLP Engineer  
[LinkedIn](www.linkedin.com/in/inaya-nazir-in2004) | [GitHub](https://github.com/inayanazir6-pixel)
