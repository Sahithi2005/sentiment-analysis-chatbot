"""Command-line chatbot:  python -m sentiment_bot.chatbot   (type 'quit' to exit)"""
import sys

from sentiment_bot import model as M

REPLIES = {
    "positive": "That's great to hear! 😊 Anything else I can help with?",
    "negative": "I'm sorry about that experience. Could you tell me more so I can help put it right?",
    "neutral": "Thanks for the information. Is there something specific you'd like to know?",
}


def respond(model, text: str):
    label, conf = M.predict(model, text)
    if conf < 0.40:          # not confident -> don't pretend
        return "neutral", conf, "I'm not sure how you feel about that - could you say a little more?"
    return label, conf, REPLIES[label]


def main():
    import joblib
    model = joblib.load(M.MODEL_PATH) if M.MODEL_PATH.exists() else M.train(M.load_dataset())[0]
    print("Sentiment chatbot ready. Type 'quit' to exit.")
    for line in sys.stdin if not sys.stdin.isatty() else iter(lambda: input("you> "), None):
        line = line.strip()
        if line.lower() in {"quit", "exit"}:
            break
        if line:
            label, conf, reply = respond(model, line)
            print(f"bot> [{label} {conf:.0%}] {reply}")


if __name__ == "__main__":
    main()
