# src/preprocess.py
from typing import List
import re
try:
    from nltk.stem import PorterStemmer
    from nltk.corpus import stopwords
except Exception:
    PorterStemmer = None
    stopwords = None


class TextPreprocessor:
    def __init__(self, cfg: dict):
        self.cfg = cfg or {}

        # stemmer
        if self.cfg.get("stemmer") == "porter" and PorterStemmer is not None:
            self.stemmer = PorterStemmer()
        else:
            self.stemmer = None

        # stopwords (safe if NLTK resource is missing)
        self.stop_words = set()
        if self.cfg.get("remove_stopwords") and stopwords is not None:
            try:
                self.stop_words = set(stopwords.words("english"))
            except LookupError:
                # NLTK data not downloaded; skip stopword removal
                self.stop_words = set()

        self.re_digits = re.compile(r"\d+")
        self.re_special = re.compile(r"[^a-zA-Z\s]")

    def process(self, text: str) -> List[str]:
        if self.cfg.get("lowercase", True):
            text = text.lower()
        if self.cfg.get("remove_digits", True):
            text = self.re_digits.sub(" ", text)
        if self.cfg.get("remove_special", True):
            text = self.re_special.sub(" ", text)

        tokens = [t for t in text.split() if len(t) >= self.cfg.get("remove_short", 1)]

        if self.stop_words:
            tokens = [t for t in tokens if t not in self.stop_words]
        if self.stemmer:
            tokens = [self.stemmer.stem(t) for t in tokens]

        return tokens

    # Allow calling the instance like a function: preproc("text")
    __call__ = process
