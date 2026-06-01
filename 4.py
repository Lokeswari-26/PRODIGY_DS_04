import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# Sample Social Media Data
# -----------------------------------
data = {
    "Text": [
        "I love this product, it's amazing!",
        "Worst experience ever, very bad service",
        "It's okay, nothing special",
        "Absolutely fantastic brand!",
        "I hate it, waste of money",
        "Not bad, can be improved",
        "Really happy with the service",
        "Terrible quality, disappointed",
        "Good value for money",
        "Average experience"
    ]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

# -----------------------------------
# Simple Sentiment Analysis
# (Keyword-based, no ML)
# -----------------------------------

positive_words = ["love", "amazing", "fantastic", "good", "happy", "great"]
negative_words = ["worst", "bad", "hate", "terrible", "disappointed", "waste"]

def get_sentiment(text):
    text = text.lower()

    pos_count = sum(word in text for word in positive_words)
    neg_count = sum(word in text for word in negative_words)

    if pos_count > neg_count:
        return "Positive"
    elif neg_count > pos_count:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["Text"].apply(get_sentiment)

print("\nWith Sentiment Labels:")
print(df)

# -----------------------------------
# Sentiment Count
# -----------------------------------
sentiment_counts = df["Sentiment"].value_counts()

# -----------------------------------
# Visualization 1: Bar Chart
# -----------------------------------
plt.figure(figsize=(6,4))
sentiment_counts.plot(kind="bar", color=["green", "red", "gray"])
plt.title("Sentiment Analysis of Social Media Data")
plt.xlabel("Sentiment")
plt.ylabel("Number of Posts")
plt.show()

# -----------------------------------
# Visualization 2: Pie Chart
# -----------------------------------
plt.figure(figsize=(6,6))
plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct="%1.1f%%",
        colors=["green", "red", "gray"])
plt.title("Sentiment Distribution")
plt.show()