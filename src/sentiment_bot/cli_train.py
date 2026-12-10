"""python -m sentiment_bot.cli_train [--csv path --text-col text --label-col airline_sentiment]"""
import argparse, json
from sentiment_bot import model as M

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=str(M.SEED_CSV)); ap.add_argument("--text-col", default="text")
ap.add_argument("--label-col", default="label")
a = ap.parse_args()
_, rep = M.train(M.load_dataset(a.csv, a.text_col, a.label_col))
print(json.dumps({k: v for k, v in rep.items() if k in M.LABELS + ["accuracy", "macro avg"]}, indent=2))
