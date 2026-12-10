# Sentiment Analysis Chatbot (NLP)

A small chatbot that reads a message, cleans it, classifies it as **positive / neutral / negative** and replies
accordingly. TF-IDF (1-2-grams) + Logistic Regression, with negation handling (`not good` -> `not_good`) and a
low-confidence fallback ("could you say a little more?").

```
message -> clean (lowercase, strip URLs/@mentions, negation tagging) -> TF-IDF -> classifier -> label + confidence -> reply
```

## Run
```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m sentiment_bot.chatbot            # interactive; trains on the bundled seed data on first run
python -m unittest discover -s tests -v
```

## Data - important
`data/seed_sentiment.csv` is a **small synthetic/hand-written demo set** (270 rows, templated), enough to make the
chatbot work out of the box. Its accuracy numbers are not meaningful. For real training use a public dataset, e.g.
Kaggle's *Twitter US Airline Sentiment* (`Tweets.csv`, 3 classes):
```bash
python -m sentiment_bot.cli_train --csv data/Tweets.csv --text-col text --label-col airline_sentiment
```

## Dataset
Source, size and download steps: [`data/README.md`](data/README.md).
