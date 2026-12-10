# Data

- `seed_sentiment.csv` (included): small hand-written demo set (270 rows) so the chatbot runs out of the box. Not for reporting accuracy.
- **Real dataset:** Twitter US Airline Sentiment, 14,640 tweets labelled positive / neutral / negative.
  **Source:** https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

```bash
pip install kaggle
kaggle datasets download -d crowdflower/twitter-airline-sentiment -p data --unzip
python -m sentiment_bot.cli_train --csv data/Tweets.csv --text-col text --label-col airline_sentiment
```
