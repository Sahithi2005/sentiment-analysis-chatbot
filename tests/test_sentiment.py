import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sentiment_bot import chatbot, model as M  # noqa: E402


class SentimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model, cls.report = M.train(M.load_dataset(), model_path=Path(cls.tmp.name) / "m.joblib")

    def test_cleaning_handles_negation_and_urls(self):
        self.assertEqual(M.clean_text("Not good http://x.co @bob!"), "not_good")

    def test_clear_cases(self):
        self.assertEqual(M.predict(self.model, "I love it, fantastic and wonderful")[0], "positive")
        self.assertEqual(M.predict(self.model, "terrible awful experience, I hate it")[0], "negative")

    def test_reply_matches_label(self):
        label, _, reply = chatbot.respond(self.model, "this is wonderful, thank you")
        self.assertEqual(label, "positive")
        self.assertIn("great", reply.lower())

    def test_holdout_better_than_chance(self):
        self.assertGreater(self.report["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
