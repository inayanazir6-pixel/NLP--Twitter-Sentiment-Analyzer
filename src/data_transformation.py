import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from src import logger

nltk.download('stopwords')

class DataTransformation:
    def __init__(self):
        self.tfidf = TfidfVectorizer(max_features=5000)

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            logger.info("Starting data cleaning")
            df = df.dropna(subset=['final_result', 'Sentiment'])
            df = df[df['Sentiment'] != 'Irrelevant']
            df['final_result'] = df['final_result'].astype(str)
            logger.info(f"Data cleaned. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error cleaning data: {e}")
            raise e

    def split_data(self, df: pd.DataFrame):
        try:
            logger.info("Splitting data into train and test sets")
            X = df['final_result']
            y = df['Sentiment']
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
            return X_train, X_test, y_train, y_test
        except Exception as e:
            logger.error(f"Error splitting data: {e}")
            raise e

    def transform(self, X_train, X_test):
        try:
            logger.info("Applying TF-IDF vectorization")
            X_train_tfidf = self.tfidf.fit_transform(X_train)
            X_test_tfidf = self.tfidf.transform(X_test)
            logger.info("TF-IDF transformation complete")
            return X_train_tfidf, X_test_tfidf
        except Exception as e:
            logger.error(f"Error in transformation: {e}")
            raise e