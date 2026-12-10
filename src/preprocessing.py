"""Text cleaning, tokenization and lemmatization."""
import re
from functools import lru_cache
import nltk
from nltk.stem import WordNetLemmatizer

try:
    nltk.data.find("corpora/wordnet.zip")
except LookupError:
    nltk.download("wordnet", quiet=True)
_lemmatizer = WordNetLemmatizer()

@lru_cache(maxsize=100_000)
def _lemma(word):
    try:
        return _lemmatizer.lemmatize(word)
    except LookupError:  # offline and no WordNet: keep the word
        return word

def clean_text(text):
    """Lowercase, drop URLs/HTML, lemmatize. Stopwords, '!' and '?' are kept as style signals."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"https?://\S+|<[^>]+>", " ", text.lower())
    return " ".join(_lemma(t) for t in re.findall(r"[a-z']+|[!?]", text))
