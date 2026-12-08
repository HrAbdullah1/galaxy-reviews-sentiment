"""Auto-label comments as positive / negative / neutral with a pretrained Hugging Face sentiment model.
Predictions below 90% confidence are labeled neutral."""
import pandas as pd
from transformers import pipeline

# Load the CSV file
df = pd.read_csv("Android_Galaxy_comments_test.csv")

# Load the sentiment-analysis pipeline
sentiment_pipeline = pipeline("sentiment-analysis")

CONFIDENCE_THRESHOLD = 0.90
# Function to classify sentiment (positive/negative only)
def classify_sentiment(text):
    result = sentiment_pipeline(text[:512])[0]
    label = result['label'].upper()
    score = result['score']
    
    if score < CONFIDENCE_THRESHOLD:
        return 'neutral'
    elif 'POSITIVE' in label:
        return 'positive'
    else:
        return 'negative'

# Apply to the DataFrame
df['label'] = df['comment_text'].apply(classify_sentiment)

# Save the result
df.to_csv("Android_Galaxy_comments.csv", index=False)
print("Sentiment classification completed and saved.")
