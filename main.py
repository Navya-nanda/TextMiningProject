import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset.csv", sep=";")


# Function to get sentiment
def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply function
df['Sentiment'] = df['text'].apply(get_sentiment)

# Save output to new CSV
df.to_csv("output.csv", index=False)

# Plot sentiment distribution
sns.countplot(data=df, x='Sentiment')
plt.title("Sentiment Analysis Result")
plt.savefig("assets/sentiment_plot.png")  # save screenshot
plt.show()
