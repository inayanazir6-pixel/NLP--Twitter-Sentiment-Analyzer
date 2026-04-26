import pickle
from src import logger

class PredictionPipeline:
    def __init__(self):
        self.model_path = 'data/model.pkl'
        self.model = None
        self.tfidf = None

    def load_model(self):
        try:
            logger.info("Loading model from disk")
            with open(self.model_path, 'rb') as f:
                self.model, self.tfidf = pickle.load(f)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise e

    def predict(self, text: str) -> dict:
        try:
            if self.model is None:
                self.load_model()
            
            text_tfidf = self.tfidf.transform([text])
            prediction = self.model.predict(text_tfidf)[0]
            confidence = self.model.predict_proba(text_tfidf).max()
            
            logger.info(f"Prediction: {prediction} | Confidence: {confidence:.2%}")
            
            return {
                "sentiment": prediction,
                "confidence": f"{confidence:.2%}"
            }
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            raise e