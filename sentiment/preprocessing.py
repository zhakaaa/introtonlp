"""Text preprocessing: raw review -> list of normalized tokens.

Pipeline (each step is a separate function so it can be shown and tested):
  1. clean        strip HTML line breaks/tags, lowercase, normalize quotes
  2. tokenize     regex word tokenizer (keeps negation contractions like "didn't")
  3. negation     prefix tokens after a negation with NOT_ until the next punctuation
  4. stopwords    drop function words (negation words are kept)
  5. stem         Porter stemmer
"""

import re
from functools import lru_cache

from .porter import stem as porter_stem

_TAG_RE = re.compile(r"<[^>]+>")
# words (with internal apostrophe) or sentence punctuation that ends a negation scope
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,!?;:]")
PUNCT = set(".,!?;:")

NEGATIONS = {"not", "no", "never", "nor", "none", "nobody", "nothing", "neither",
             "nowhere", "cannot", "without", "hardly", "barely"}

# Small English stop-word list. Negations and intensity words are deliberately NOT here,
# because they carry sentiment ("not good", "very bad").
STOPWORDS = set("""
a an the and or of to in on at by for with from as is are was were be been being am
it its it's this that these those there here i me my we our you your he him his she her
they them their what which who whom whose when where why how all any both each few more
most other some such only own same so than too s t can will just should now do does did
doing have has had having would could also into over under again then once about against
between through during before after above below up down out off further while because until
movie movies film films one ve ll d m re br
""".split())


def clean(text):
    text = _TAG_RE.sub(" ", text)
    text = text.replace("’", "'").replace("`", "'")
    return text.lower()


def tokenize(text):
    return _TOKEN_RE.findall(text)


def _is_negation(tok):
    return tok in NEGATIONS or tok.endswith("n't")


def mark_negation(tokens):
    """'not a good film.' -> ['not', 'NOT_a', 'NOT_good', 'NOT_film', '.']

    Standard negation-scope heuristic (Das & Chen 2001; Pang et al. 2002):
    every token between a negation word and the next punctuation mark is prefixed,
    so "good" and "NOT_good" become different features with opposite weights.
    """
    out, negated = [], False
    for tok in tokens:
        if tok in PUNCT:
            negated = False
            out.append(tok)
        elif _is_negation(tok):
            negated = True
            out.append("not")          # unify not / n't / never ...
        else:
            out.append("NOT_" + tok if negated else tok)
    return out


def remove_stopwords(tokens):
    out = []
    for tok in tokens:
        base = tok[4:] if tok.startswith("NOT_") else tok
        if tok in PUNCT or base in STOPWORDS:
            continue
        out.append(tok)
    return out


@lru_cache(maxsize=200_000)
def _stem_cached(word):
    return porter_stem(word)


def stem(tokens):
    out = []
    for tok in tokens:
        if tok.startswith("NOT_"):
            out.append("NOT_" + _stem_cached(tok[4:]))
        else:
            out.append(_stem_cached(tok))
    return out


def preprocess(text, use_negation=True, use_stopwords=True, use_stemming=True):
    """Full pipeline. The flags exist so ablations can switch steps off."""
    toks = tokenize(clean(text))
    toks = mark_negation(toks) if use_negation else [t for t in toks if t not in PUNCT]
    if use_stopwords:
        toks = remove_stopwords(toks)
    else:
        toks = [t for t in toks if t not in PUNCT]
    return stem(toks) if use_stemming else toks


def pipeline_steps(text):
    """All intermediate outputs, for the demo and the report."""
    c = clean(text)
    t = tokenize(c)
    n = mark_negation(t)
    s = remove_stopwords(n)
    return {"cleaned": c, "tokens": t, "negation": n, "no_stopwords": s, "stems": stem(s)}
