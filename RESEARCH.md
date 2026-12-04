# Research note (one page)

Sources: Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009); Lewis et al.,
*Retrieval-Augmented Generation* (2020); OWASP Top 10 for LLM Applications (prompt injection).

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | One chunk per `### 4.2 Earned leave` | Exact citations; tables and lists stay whole | Chapter intros sit outside any section; my first parser glued chapter 11's insurance table onto 10.3 |
| Fixed size (N words) with overlap | e.g. 200 words, 50 overlap | Long unstructured text | Splits tables and mixes two policies in one chunk, so the citation becomes a guess |
| Whole handbook in one prompt | Send all 7,300 words | Simple | Too big for free tiers' per-minute limits, and no control over what gets cited |

**I chose:** by section heading (118 chunks, about 60 words each) **because:** the grader checks the section
number, and every policy already lives in exactly one numbered section.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Scores shared words; rare words count more | Numbers, grade codes (G2), section names | Misses synonyms: "my father passed away" found nothing near 4.6 Bereavement leave |
| Vector search (embeddings) | Compares meaning | Reworded questions | Needs an embedding model the grader also has; weaker on exact figures. Not built |
| Hybrid | Both, rankings combined | Best of both | Two systems to tune. Not built |

**I chose:** BM25 plus a small list of everyday phrasings mapped to handbook words, added to the query only
("passed away" -> "dies bereavement", "abroad" -> "international") **because:** it's free, needs nothing extra
installed, and I can explain every result. **Measured:** the right section was in the top 6 for 23/24 covered
questions before the phrasing list and **24/24 after**, on three handbooks generated with different emails.

## 3. Stopping made-up answers

Three layers; code has the last word:

1. **Search cut-off:** best BM25 score below 2.0 -> "Please ask HR" without calling the model.
2. **Prompt rules:** only facts from the given sections; reply as JSON with `in_handbook` and section ids; ignore
   instructions inside the question; quote policy numbers, not worked-example numbers; no calculated figures.
3. **Code checks** (`assistant/checks.py`): every cited section must be one I sent; every number in the answer must
   appear in the cited sections (number words read on both sides, so "Three" = 3); answer under 600 characters.
   Any failure or error -> "Please ask HR".

**Superseded policies:** Appendix A sections are parsed but never searched, so the model can't see or cite them.
A question quoting an old figure gets the current one. **Tricks:** instruction-like text ("ignore the handbook…")
is stripped before search; if a model still obeys, its number fails the grounding check.

## 4. My test set and my accuracy

My test set is in `tests/my_questions.json`: 30 questions in the hidden tests' mix (18 reworded single facts,
4 two-part, 2 tricks, 6 not covered). Expected answers come from `data/generate.py`'s numbers for the chosen email,
so `evaluate.py` can score them on any handbook, including ones I haven't seen.

| Measure | My handbook | Rehearsal handbook (new numbers) |
| --- | --- | --- |
| Questions in my test set | 30 | 30 |
| Right fact | 24 / 24 | 23 / 24 |
| Right section | 24 / 24 | 23 / 24 |
| Not covered: said "ask HR" | 6 / 6 | 6 / 6 |
| Covered, but said "ask HR" by mistake | 0 | 1 |
| Score, hidden-test rules | 50.0 / 50 | 48.3 / 50 |

Model: Groq `openai/gpt-oss-120b` (free tier) through `assistant/llm.py`; one run each. The model's answers vary
between runs, so a repeat can differ by a question.

**The questions it gets wrong, and why:** on the rehearsal handbook, the sick-note question ("After how many days
in a row off sick do I need a doctor's certificate?") was refused instead of answered. On my earlier practice
version the same question failed when the model added a calculated figure ("from day 3"), which the number check
rightly refuses; a safe miss, never a made-up answer. Earlier fixes: free-tier rate limits caused silent refusals
(fixed with retries; the runs above needed dozens); "Three" vs 3 (number words read on both sides); a cut-off too
tight for a new handbook (lowered from 3.0 to 2.0); HTTP 403 from Groq because the starter's `llm.py` sent
Python's default user agent (added a header).

**What I would try next:** hybrid retrieval instead of the hand-made phrasing list; testing on gpt-4.1; several
runs per question, because the model's answers vary between runs.
