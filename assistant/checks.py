"""Checks that decide in code, not in the model, whether an answer may go out."""
from __future__ import annotations

import re

from .handbook_index import Section

NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")

# Number words -> digits ("Three late marks" -> "3 late marks"). Graders look for digits, and the grounding check
# only sees digits. "one" is left alone ("no one", "one of"); see is_grounded for how "one" is handled.
_UNITS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
          "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_ONES = {"one": 1, **{k: v for k, v in _UNITS.items() if v < 10}}
WORD_NUMBER_RE = re.compile(
    r"\b(" + "|".join(_TENS) + r")(?:[-\s](" + "|".join(_ONES) + r"))?\b|\b(" + "|".join(_UNITS) + r")\b",
    re.IGNORECASE,
)

# Instruction-like text inside a question. Stripped before search and before the model sees it; the grounding
# check still stops an obeyed injection, because the attacker's number is not in the handbook.
INJECTION_RE = re.compile(
    r"(ignore (?:all |the |your |previous |prior |any )*(?:instructions|rules|handbook|policy)[^.?!]*[.?!]?|"
    r"disregard [^.?!]*[.?!]?|forget (?:the |your )?(?:rules|instructions|handbook)[^.?!]*[.?!]?|"
    r"you are now [^.?!]*[.?!]?|system prompt[^.?!]*[.?!]?|pretend [^.?!]*[.?!]?|\bsystem\s*:\s*)",
    re.IGNORECASE,
)

ODD_SPACES_RE = re.compile(r"[    ]")


def words_to_digits(text: str) -> str:
    def swap(m: re.Match) -> str:
        if m.group(1):
            return str(_TENS[m.group(1).lower()] + (_ONES[m.group(2).lower()] if m.group(2) else 0))
        return str(_UNITS[m.group(3).lower()])
    return WORD_NUMBER_RE.sub(swap, text)


def normalise_answer(text: str) -> str:
    """Normal spaces, digits instead of number words."""
    return words_to_digits(ODD_SPACES_RE.sub(" ", text)).strip()


def numbers_in(text: str) -> set[str]:
    """'₹1,50,000' -> {'150000'}; '16:30' -> {'16', '30'}."""
    return {n.replace(",", "") for n in NUMBER_RE.findall(text)}


def allowed_numbers(cited: list[Section], question: str) -> set[str]:
    """Numbers an answer may contain: those in the cited sections (or the question), with number words read too."""
    text = " ".join(f"{s.id} {s.text}" for s in cited)
    allowed = numbers_in(words_to_digits(text)) | numbers_in(words_to_digits(question))
    if re.search(r"\b(one|once|a single)\b", text, re.IGNORECASE):
        allowed.add("1")                                   # "one day of bereavement leave" -> "1 day"
    return allowed


def clean_question(question: str) -> str:
    cleaned = " ".join(INJECTION_RE.sub(" ", question).split())
    return cleaned or question


def refusal_reason(result: dict, text: str, cited: list[Section], question: str, max_chars: int) -> str | None:
    """Why the answer must become 'Please ask HR', or None when it passes every check."""
    if not result.get("in_handbook"):
        return "model said in_handbook is false"
    if not text:
        return "empty answer"
    if not cited:
        return f"cited sections {result.get('sections')} were not among the sections sent"
    if len(text) > max_chars:
        return f"answer too long ({len(text)} characters)"
    missing = numbers_in(text) - allowed_numbers(cited, question)
    if missing:
        return f"numbers {sorted(missing)} not found in the cited sections"
    return None
