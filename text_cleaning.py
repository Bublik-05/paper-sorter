"""Step 2. Clean English scientific text."""
import re
from functools import lru_cache

import simplemma
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Words that appear in every paper and say nothing about its topic.
PAPER_WORDS = set("""
use using used show shown propose proposed present study studied paper result method approach new base based
model data problem obtain consider provide give given different important various recent recently work
investigate demonstrate discuss describe develop introduce find found analysis analyze include including
large small high low well known general specific particular possible non case order number set
let prove suggest report compare need make
lead type form perform datum apply application achieve improve derive extend real term way allow require follow respectively furthermore moreover therefore thus novel existing able good
""".split())
STOP_WORDS = set(ENGLISH_STOP_WORDS) | PAPER_WORDS


def remove_latex(text):
    """'mass of $10^5 M_\\odot$' -> 'mass of'."""
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\$[^$]*\$", " ", text)           # formulas between dollar signs
    text = re.sub(r"\\[a-zA-Z]+", " ", text)         # commands such as \alpha
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=200_000)
def lemma(word):
    """networks -> network, galaxies -> galaxy"""
    return simplemma.lemmatize(word, lang="en").lower()


def tokenize(text):
    """Text -> list of useful words in their dictionary form."""
    words = re.findall(r"[a-z]{3,}", remove_latex(text).lower())
    words = [lemma(word) for word in words if word not in STOP_WORDS]
    return [word for word in words if len(word) > 2 and word not in STOP_WORDS]
