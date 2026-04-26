import os
import pandas as pd
from src import logger

class DataIngestion:
    def __init__(self, data_path: str):
        self.data_path = data_path

    def load_data(self) -> pd.DataFrame:
        try:
            logger.info(f"Loading data from {self.data_path}")
            df = pd.read_csv(self.data_path)
            logger.info(f"Data loaded successfully with shape {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise e

    def validate_columns(self, df: pd.DataFrame) -> bool:
        try:
            required_columns = ['TweetID', 'Entity', 'Sentiment', 'final_result']
            missing = [col for col in required_columns if col not in df.columns]
            if missing:
                logger.error(f"Missing columns: {missing}")
                return False
            logger.info("All required columns present")
            return True
        except Exception as e:
            logger.error(f"Validation error: {e}")
            raise e