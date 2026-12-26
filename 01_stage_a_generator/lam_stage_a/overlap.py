"""Lexical overlap measurement.

Jaccard index of content word sets. Lowercase, split on non alphanumeric
characters, drop a small explicit stopword list, drop tokens of length 1.
Standard library only.
"""

import re

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "should",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "used",
        "was",
        "we",
        "what",
        "which",
        "who",
        "with",
        "you",
    ]
)

_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def tokenize(text: str) -> frozenset:
    """Lowercase, split on non alphanumeric characters, drop stopwords and
    single character tokens. Returns a frozenset of content words."""
    lowered = text.lower()
    raw = [t for t in _TOKEN_RE.split(lowered) if t]
    return frozenset(t for t in raw if t not in STOPWORDS and len(t) > 1)


def overlap(a: str, b: str) -> float:
    """Jaccard index of the content word sets of a and b. 0.0 when both are
    empty of content words, since there is nothing shared and nothing to
    divide by."""
    ta = tokenize(a)
    tb = tokenize(b)
    union = ta | tb
    if not union:
        return 0.0
    return len(ta & tb) / len(union)


def mean_overlap(query_text: str, texts) -> float:
    """Mean of overlap(query_text, t) for t in texts. 0.0 for an empty
    sequence, the caller is responsible for deciding whether an empty
    sequence is meaningful in context."""
    texts = list(texts)
    if not texts:
        return 0.0
    return sum(overlap(query_text, t) for t in texts) / len(texts)
