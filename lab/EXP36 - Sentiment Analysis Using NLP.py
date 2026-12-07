from textblob import TextBlob

text = "Artificial intelligence is very interesting"
sentiment = TextBlob(text).sentiment.polarity

if sentiment > 0:
    print("Positive Sentiment")
elif sentiment < 0:
    print("Negative Sentiment")
else:
    print("Neutral Sentiment")