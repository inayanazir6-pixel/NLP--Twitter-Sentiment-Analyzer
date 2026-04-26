import streamlit as st
from src.data_ingestion import DataIngestion
from src.data_transformation import DataTransformation
from src.model_trainer import ModelTrainer
from src.prediction_pipeline import PredictionPipeline

# Page config
st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="🐦",
    layout="wide"
)

# Title
st.title("🐦 Twitter Sentiment Analyzer")
st.markdown("**Classifying public sentiment on social media to drive smarter business decisions**")
st.divider()

# Train model
@st.cache_resource
def train_model():
    data_path = 'data/processed_train_df.csv'
    
    ingestion = DataIngestion(data_path)
    df = ingestion.load_data()
    ingestion.validate_columns(df)
    
    transformation = DataTransformation()
    df = transformation.clean_data(df)
    X_train, X_test, y_train, y_test = transformation.split_data(df)
    X_train_tfidf, X_test_tfidf = transformation.transform(X_train, X_test)
    
    trainer = ModelTrainer()
    trainer.train(X_train_tfidf, y_train)
    report, matrix = trainer.evaluate(X_test_tfidf, y_test)
    trainer.save_model(transformation.tfidf)
    
    return report

# Sidebar
with st.sidebar:
    st.header("About")
    st.write("""
    This tool analyzes Twitter comments and classifies them into:
    - ✅ Positive
    - ❌ Negative
    - 😐 Neutral
             
    Built to help teams monitor brand perception
    at scale without reading every comment manually.
    """)
    st.divider()
    st.write("**Built by Inaya Nazir**")
    st.write("Data Scientist | NLP Engineer")

# Main content
col1, col2 = st.columns(2)

with col1:
    st.subheader("🔍 Analyze a Tweet")
    
    user_input = st.text_area(
        "Enter any tweet or comment:",
        placeholder="e.g. Microsoft just released an amazing new product!",
        height=150
    )
    
    analyze_button = st.button("Analyze Sentiment", type="primary")
    
    if analyze_button and user_input:
        with st.spinner("Analyzing..."):
            pipeline = PredictionPipeline()
            result = pipeline.predict(user_input)
            
            sentiment = result['sentiment']
            confidence = result['confidence']
            
            if sentiment == 'Positive':
                st.success(f"✅ Sentiment: **{sentiment}**")
            elif sentiment == 'Negative':
                st.error(f"❌ Sentiment: **{sentiment}**")
            else:
                st.info(f"😐 Sentiment: **{sentiment}**")
            
            st.metric("Confidence Score", confidence)

with col2:
    st.subheader("📊 Model Performance")
    
    if st.button("Train & Evaluate Model"):
        with st.spinner("Training model on Twitter dataset..."):
            report = train_model()
            st.text("Classification Report:")
            st.code(report)
            st.success("Model trained and saved successfully!")

st.divider()
st.caption("Twitter Sentiment Analyzer — Turning unstructured social data into actionable insights")