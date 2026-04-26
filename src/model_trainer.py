import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from src import logger

class ModelTrainer:
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000)
        self.model_path = 'data/model.pkl'

    def train(self, X_train, y_train):
        try:
            logger.info("Training model")
            self.model.fit(X_train, y_train)
            logger.info("Model training complete")
            return self.model
        except Exception as e:
            logger.error(f"Error training model: {e}")
            raise e

    def evaluate(self, X_test, y_test):
        try:
            logger.info("Evaluating model")
            y_pred = self.model.predict(X_test)
            report = classification_report(y_test, y_pred)
            matrix = confusion_matrix(y_test, y_pred)
            logger.info(f"Classification Report:\n{report}")
            return report, matrix
        except Exception as e:
            logger.error(f"Error evaluating model: {e}")
            raise e

    def save_model(self, tfidf):
        try:
            os.makedirs('data', exist_ok=True)
            with open(self.model_path, 'wb') as f:
                pickle.dump((self.model, tfidf), f)
            logger.info(f"Model saved to {self.model_path}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise e