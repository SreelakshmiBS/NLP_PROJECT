import pandas as pd
import nltk
import re

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords
nltk.download('stopwords')

# Load dataset
df = pd.read_excel("files\\udemy_courses_5000.xlsx")

print("First 5 Rows:\n")
print(df.head())

print("\nDataset Columns:\n")
print(df.columns)

# Initialize NLP tools
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Rule-based sentiment words
positive_words = [
    'good', 'excellent', 'amazing', 'great',
    'best', 'awesome', 'fantastic', 'helpful',
    'useful', 'clear', 'perfect', 'wonderful',
    'easy', 'love', 'liked', 'informative',
    'valuable', 'outstanding', 'brilliant',
    'super', 'nice', 'enjoyed'
]

negative_words = [
    'bad', 'worst', 'terrible', 'boring',
    'waste', 'poor', 'useless', 'confusing',
    'difficult', 'hate', 'awful', 'slow',
    'disappointing', 'weak', 'annoying',
    'hard', 'problem', 'fake', 'mess',
    'pathetic', 'horrible', 'sad'
]

# Generate sentiment labels
def generate_sentiment(text):

    text = str(text).lower()
    words = text.split()

    positive_count = 0
    negative_count = 0

    for word in positive_words:

        if word in words:
            positive_count += 1

    for word in negative_words:

        if word in words:
            negative_count += 1

    if positive_count > negative_count:
        return 'Positive'

    elif negative_count > positive_count:
        return 'Negative'

    else:
        return 'Neutral'

# Create sentiment column
df['Sentiment'] = df['review'].apply(generate_sentiment)

# Remove neutral reviews
df = df[df['Sentiment'] != 'Neutral']

# Clean review text
def clean_text(text):

    text = str(text)

    # Remove special characters
    text = re.sub('[^a-zA-Z]', ' ', text)

    # Convert to lowercase
    text = text.lower()

    words = text.split()

    cleaned_words = []

    # Remove stopwords and apply stemming
    for word in words:

        if word not in stop_words:

            cleaned_words.append(ps.stem(word))

    return " ".join(cleaned_words)

# Apply text cleaning
df['Cleaned_Review'] = df['review'].apply(clean_text)

print("\nOriginal and Cleaned Reviews:\n")

print(df[['review', 'Cleaned_Review', 'Sentiment']].head())

# Convert text into numerical vectors
tfidf = TfidfVectorizer()

x = tfidf.fit_transform(df['Cleaned_Review']).toarray()

# Target variable
y = df['Sentiment']

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(

    x,
    y,
    test_size=0.2,
    random_state=42
)

# Train Naive Bayes model
model = MultinomialNB()

model.fit(x_train, y_train)

# Predict test data
y_pred = model.predict(x_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# User input prediction loop
while True:

    print("\n===================================")
    print("SENTIMENT ANALYSIS SYSTEM")
    print("===================================")

    sample = input("\nEnter your review (or type exit): ")

    # Exit condition
    if sample.lower() == "exit":

        print("\nProgram Ended.")
        break

    sample_lower = sample.lower()

    sample_words = sample_lower.split()

    positive_count = 0
    negative_count = 0

    # Rule-based positive word count
    for word in positive_words:

        if word in sample_words:
            positive_count += 1

    # Rule-based negative word count
    for word in negative_words:

        if word in sample_words:
            negative_count += 1

    # Hybrid prediction logic
    if positive_count > negative_count:

        final_prediction = "Positive"

    elif negative_count > positive_count:

        final_prediction = "Negative"

    else:

        # Use ML model if rule-based result is unclear
        cleaned_sample = clean_text(sample)

        sample_vector = tfidf.transform([cleaned_sample]).toarray()

        final_prediction = model.predict(sample_vector)[0]

    print("\nReview:", sample)

    print("Predicted Sentiment:", final_prediction)