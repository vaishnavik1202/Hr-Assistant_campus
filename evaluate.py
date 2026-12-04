"""Score the assistant on my own question set, against the handbook generated for any email.

    python evaluate.py --me you@example.com                    # your own handbook
    python evaluate.py --me someone.else@example.com           # a handbook with new numbers: a hidden-test rehearsal
    python evaluate.py --me you@example.com --retrieval-only   # no model calls: is the right section found?

Expected facts come from data/generate.py's values for that email, so nothing is typed in by hand. Scoring copies
the hidden tests: 50/30 points a question, 60% for the fact and 40% for the section; a made-up answer to a question
the handbook doesn't cover loses 0.56.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POINTS = 50 / 30


def load_generator():
    spec = importlib.util.spec_from_file_location("generate", ROOT / "data" / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def simple(text: str) -> str:
    """Same normalisation as tests/test_sample.py: '₹1,500' -> '1500', lower case."""
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def section_number(section: str | None) -> str | None:
    m = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(section or ""))
    return m.group(1) if m else None


def score(item: dict, facts: list[str], got: dict) -> tuple[float, str]:
    refused = got["section"] is None and "ask hr" in simple(got["answer"])
    if item["section"] is None:
        return (POINTS, "ok") if refused else (-0.56, "MADE UP")
    if refused:
        return 0.0, "refused"
    fact_ok = all(re.search(rf"\b{re.escape(f)}\b", simple(got["answer"])) for f in facts)
    section_ok = section_number(got["section"]) == item["section"]
    status = "ok" if fact_ok and section_ok else ("wrong fact" if not fact_ok else "wrong section")
    return POINTS * (0.6 * fact_ok + 0.4 * section_ok), status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--me", required=True, help="email whose handbook to test on")
    ap.add_argument("--questions", default=str(ROOT / "tests" / "my_questions.json"))
    ap.add_argument("--retrieval-only", action="store_true", help="check search only; no model calls")
    args = ap.parse_args()

    generate = load_generator()
    values = generate.values(args.me)
    workdir = Path(tempfile.mkdtemp(prefix="handbook-"))
    os.environ["HANDBOOK_PATH"] = str(generate.make(args.me, out=workdir))

    from assistant import qa  # imported after HANDBOOK_PATH is set
    items = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    total, found = 0.0, 0
    for n, item in enumerate(items, 1):
        question = item["question"].format(**values)
        facts = [str(values[k]) for k in item["facts"]]
        if args.retrieval_only:
            hits = qa.get_index().search(qa.clean_question(question), qa.SETTINGS["top_k"])
            top = hits[0][1] if hits else 0.0
            ok = "n/a" if item["section"] is None else ("yes" if item["section"] in [s.id for s, _ in hits] else "NO")
            found += ok == "yes"
            print(f"{n:>3} {item['kind']:<12} top {top:6.2f}  found {ok:<4} {question[:60]}")
            continue
        got = qa.answer(question)
        pts, status = score(item, facts, got)
        total += pts
        print(f"{n:>3} {item['kind']:<12} {status:<14} {str(got['section'])[:28]:<28} {got['answer'][:60]}")

    covered = sum(1 for i in items if i["section"] is not None)
    if args.retrieval_only:
        print(f"\nRight section in the top {qa.SETTINGS['top_k']}: {found}/{covered}. "
              f"MIN_BM25_SCORE = {qa.SETTINGS['min_score']}")
    else:
        print(f"\nScore: {total:.1f} / {POINTS * len(items):.1f} ({100 * total / (POINTS * len(items)):.0f}%)")


if __name__ == "__main__":
    main()
