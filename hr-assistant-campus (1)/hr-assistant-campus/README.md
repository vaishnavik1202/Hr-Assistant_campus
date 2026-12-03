# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### How to run

Python 3.10+. The assistant uses only the standard library; `pytest` is for tests.

```bash
python data/generate.py --me your.email@example.com
python -m pip install -r requirements.txt
```

Set a model (any OpenAI-compatible endpoint, read by `assistant/llm.py`). I used Groq's free tier
(key from console.groq.com):

```powershell
# Windows PowerShell
$env:LLM_BASE_URL = "https://api.groq.com/openai/v1"
$env:LLM_MODEL = "openai/gpt-oss-120b"
$env:LLM_API_KEY = "gsk_..."
```

```bash
# Mac / Linux
export LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_MODEL=openai/gpt-oss-120b LLM_API_KEY=gsk_...
```

| Command | What it does |
| --- | --- |
| `python -c "from assistant import answer; print(answer('How many casual leaves do I get?'))"` | Ask one question |
| `python -m pytest tests/test_rules.py` | My 20 tests: parsing, search, every refusal rule (fake model, no key needed) |
| `python -m pytest` | My tests plus the sample tests (needs a model) |
| `python evaluate.py --me you@example.com --retrieval-only` | Is the right section found? No model calls |
| `python evaluate.py --me you@example.com` | Scores my 30-question set the way the hidden tests do |
| `python evaluate.py --me someone.else@example.com` | Same questions on a handbook with new numbers (hidden-test rehearsal) |

Optional settings: `TOP_K` (sections sent to the model, default 6), `MIN_BM25_SCORE` (refuse without a model call
below this search score, default 2.0), `LLM_RETRIES` (retries after HTTP 429, default 4), `DEBUG=1` (print search
results, the model's reply and any refusal reason).

### How it works

1. `assistant/handbook_index.py`: one chunk per numbered section; BM25 search with a small list of everyday
   phrasings mapped to handbook words ("passed away" -> "bereavement"). Appendix A (superseded) is never searched.
2. `assistant/checks.py`: strips instruction-like text from the question, and decides whether an answer may go
   out: the cited section must be one that was sent, and every number in the answer must appear in it.
3. `assistant/qa.py`: retrieves, asks the model through `assistant/llm.py` for a short JSON answer, applies the
   checks, and returns the first cited section with its title. Anything doubtful or any error -> "Please ask HR".

### What was hard

- **Free model access.** GitHub Models had been retired in July 2026 and answered every request with a plain "OK";
  I switched to Groq's free tier.
- **Failures that looked like refusals.** Free-tier rate limits (HTTP 429) turned answers into "Please ask HR" with
  no visible error, until I added retries and printed errors.
- **Numbers in words.** The model wrote "Three late marks", and handbooks write "one day"; the number check only saw
  digits. My first fix broke a correct answer, which a test then caught.
- **Calculated figures.** The model sometimes added "(i.e., from day 3)": sensible, but not in the handbook, so the
  check refused it. A prompt rule against calculated figures fixed it.
- **HTTP 403 from Groq.** The starter's `llm.py` sent Python's default user agent, which Groq's gateway rejects;
  I added one header to `llm.py`.
- **The starter structure.** My first version lived outside the starter pack, and the grader couldn't find it.

### What I'd improve with more time

- Hybrid retrieval (BM25 + embeddings), instead of a hand-made list of phrasings.
- Test on gpt-4.1, the grader's model; I developed on gpt-oss-120b.
- Catch a wrong figure that appears elsewhere in the cited section (the number check can't).

### AI use (honest note)

I used Claude, an AI assistant, to write most of the code, tests and docs. My part:
- Set up the project on my laptop and solved the setup blocks (Smart App Control stopping pip, no Git, GitHub
  Models retired, so I switched to a free Groq key).
- Ran every test and evaluation myself, and used debug runs to trace failures.
- Spotted that a fix had broken a correct answer (the "3 late marks" question), which led to converting number
  words on both sides.
- Asked for a hidden-test rehearsal on a new handbook. It exposed a too-tight cut-off and a flaky answer ("from
  day 3") that I caught by re-running the question in a loop.
- After the campus grader could not find my code, had the AI move it into the starter pack's structure.
All scores in RESEARCH.md come from my own runs, failures included.
