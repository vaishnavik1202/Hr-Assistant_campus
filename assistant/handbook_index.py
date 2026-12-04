"""Split the handbook into sections and search them with BM25.

One chunk = one numbered section (### 4.2 Earned leave). Sections are short and self-contained, tables stay
whole, and the citation the grader wants is the chunk's own id. Superseded policies (Appendix A) are parsed but
never searched, so they can never be quoted as the current rule.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

SECTION_RE = re.compile(r"^###\s+(?P<id>(?:[A-Z]|\d+)\.\d+)\s+(?P<title>.+?)\s*$")
CHAPTER_RE = re.compile(r"^##\s+(?P<title>.+?)\s*$")

STOPWORDS = set(
    "a an the of to in on for and or is are was were be been it this that what how many much do does did i my me we "
    "our you your can could should would will with as at by from any there their they if when which who whom whose "
    "about into than then so not no s get got am".split()
)


# Everyday phrasings -> the handbook's own words. Added to the search query only (never to answers), because
# BM25 matches words, not meaning: "my father passed away" shares no word with "4.6 Bereavement leave".
QUERY_EXPANSIONS = {
    r"\bpass(?:es|ed)? away\b|\bdied\b|\bdeath\b|\bfuneral\b": "dies bereavement",
    r"\bwfh\b|\bremote(?:ly)?\b": "work from home",
    r"\b(?:doctor'?s|sick|medical) note\b": "medical certificate",
    r"\babroad\b|\boverseas\b|\bforeign\b": "international outside india",
    r"\bcomp(?:ensatory)? ?off\b": "compensatory off",
    r"\bresign(?:ing|ation)?\b|\bquit(?:ting)?\b": "notice period resignation",
    r"\bphone\b|\bcell\b": "mobile phone",
    r"\bwedding\b": "marriage",
    r"\bbaby\b|\bpregnan\w*\b": "maternity child",
    r"\bsalary day\b|\bpay ?day\b|\bpaid on\b": "salary payment",
}


def expand_query(question: str) -> str:
    extra = [words for pattern, words in QUERY_EXPANSIONS.items() if re.search(pattern, question, re.IGNORECASE)]
    return " ".join([question, *extra])


@dataclass
class Section:
    id: str
    title: str
    chapter: str
    text: str = ""
    superseded: bool = False
    tokens: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        """How the grader wants a section named, e.g. '4.2 Earned leave'."""
        return f"{self.id} {self.title}"


def stem(word: str) -> str:
    """A tiny suffix stripper so 'leaves'/'leave' and 'yearly'/'year' match."""
    for suffix in ("ing", "ies", "ly", "es", "s", "ed"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


def parse_handbook(text: str) -> list[Section]:
    """Every '### <id> <title>' starts a section; a '## ' chapter heading ends the one before it."""
    sections: list[Section] = []
    current: Section | None = None
    chapter = ""
    for line in text.splitlines():
        if m := SECTION_RE.match(line):
            current = Section(m["id"], m["title"], chapter)
            sections.append(current)
        elif m := CHAPTER_RE.match(line):
            chapter, current = m["title"], None      # chapter intros are not citable sections
        elif current is not None:
            current.text += line + "\n"
    for s in sections:
        s.text = s.text.strip()
        s.superseded = s.id.startswith("A.") or "superseded" in s.title.lower()
        s.tokens = tokenize(f"{s.title} {s.title} {s.chapter} {s.text}")   # title counts double
    return sections


class BM25:
    """Okapi BM25: rare words count more, repeats help less each time, long sections don't win by length."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(len(d) for d in docs) / max(len(docs), 1)
        df = Counter(term for d in docs for term in set(d))
        self.idf = {t: math.log(1 + (len(docs) - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, doc in zip(self.tf, self.docs):
            norm = self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)
            out.append(sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in query if t in tf))
        return out


class HandbookIndex:
    def __init__(self, text: str):
        self.sections = parse_handbook(text)
        if not self.sections:
            raise ValueError("No '### <id> <title>' sections found in the handbook.")
        self.searchable = [s for s in self.sections if not s.superseded]
        self.bm25 = BM25([s.tokens for s in self.searchable])

    def search(self, question: str, k: int) -> list[tuple[Section, float]]:
        scores = self.bm25.scores(tokenize(expand_query(question)))
        ranked = sorted(zip(self.searchable, scores), key=lambda p: p[1], reverse=True)
        return [(s, sc) for s, sc in ranked[:k] if sc > 0]
